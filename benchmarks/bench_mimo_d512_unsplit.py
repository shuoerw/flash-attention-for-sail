"""Measure unsplit D512 prefill/decode and controls on one idle M890P."""
import argparse
import ctypes
import datetime
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import statistics

import torch

from bench_mimo_d512_decode import Variant, emit

HEADS, DIM = 64, 512


class Packed:
    def __init__(self, library, q, k, v, sink, batch, queries, keys):
        self.library = ctypes.CDLL(str(library.resolve()), mode=ctypes.RTLD_LOCAL)
        self.function = self.library.mimo_d512_packed
        self.function.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        self.function.restype = ctypes.c_int
        self.out = torch.empty_like(q)
        self.lse = torch.empty((HEADS, batch * queries), device="cuda", dtype=torch.float32)
        cu_q = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * queries
        cu_k = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * keys
        self.buffers = (q, k, v, self.out, self.lse, sink, cu_q, cu_k)
        self.arguments = (*(x.data_ptr() for x in self.buffers), batch, queries,
                          batch * queries, batch * keys, 512)
        self.batch, self.queries, self.keys = batch, queries, keys
        self.flops = 2 * HEADS * (DIM + DIM) * batch * sum(
            min(513, keys - queries + index + 1) for index in range(queries))
        self.kind = "packed"

    def launch(self):
        status = self.function(*self.arguments, torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError("native packed launch failed: {}".format(status))

    capture = Variant.capture


def check(variant):
    variant.out.fill_(float("nan"))
    variant.lse.fill_(float("nan"))
    variant.launch()
    torch.cuda.synchronize()
    assert torch.isfinite(variant.out).all()
    assert torch.isfinite(variant.lse).all()
    if variant.kind == "packed":
        q, k, v, _, _, sink, _, _ = variant.buffers
        q = q.view(variant.batch, variant.queries, HEADS, DIM)
        mapping = None
    else:
        q, k, v, _, _, sink, mapping, _, _, _, _ = variant.buffers
    ids = sorted(set([0, min(511, variant.batch * variant.queries - 1),
                      variant.batch * variant.queries // 2, variant.batch * variant.queries - 1]))
    expected, normalizers = [], []
    for index in ids:
        batch, query = divmod(index, variant.queries)
        end = variant.keys - variant.queries + query + 1
        begin = max(0, end - 513)
        if mapping is None:
            keys = k[batch * variant.keys + begin:batch * variant.keys + end, 0].float()
            values = v[batch * variant.keys + begin:batch * variant.keys + end, 0].float()
        else:
            positions = torch.arange(begin, end, device="cuda", dtype=torch.int64)
            pages = mapping[batch, positions // 64].long()
            keys = k[pages, positions % 64, 0].float()
            values = v[pages, positions % 64, 0].float()
        scores = q[batch, query].float() @ keys.T / math.sqrt(DIM)
        denominator = torch.logsumexp(torch.cat((scores, sink[:, None]), dim=1), dim=1)
        expected.append((scores - denominator[:, None]).exp() @ values)
        normalizers.append(denominator)
    expected, normalizers = torch.stack(expected), torch.stack(normalizers)
    actual = variant.out.view(-1, HEADS, DIM)[ids].float()
    actual_lse = (variant.lse.T if variant.kind == "packed" else
                  variant.lse.transpose(1, 2).reshape(-1, HEADS))[ids]
    relative = ((actual - expected).norm() / expected.norm()).item()
    assert relative < 0.01, relative
    torch.testing.assert_close(actual_lse, normalizers, rtol=1e-5, atol=5e-4)
    return {"relative_l2": relative, "max_lse_error": (actual_lse - normalizers).abs().max().item(),
            "ids": ids, "snapshot": variant.out.view(-1, HEADS, DIM)[ids].clone()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--iterations", type=int, default=32)
    args = parser.parse_args()
    if args.output.exists() or args.trace.exists():
        parser.error("refusing to overwrite existing results")
    assert torch.cuda.device_count() == 1
    properties = torch.cuda.get_device_properties(0)
    assert "M890" in properties.name
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(4319)
    rand = lambda *shape: torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    sink = torch.randn(HEADS, device="cuda", dtype=torch.float32)
    library = ctypes.CDLL(str(args.library.resolve()), mode=ctypes.RTLD_LOCAL)
    occupancy = library.mimo_d512_occupancy
    occupancy.argtypes = [ctypes.POINTER(ctypes.c_int)] * 3
    occupancy.restype = ctypes.c_int
    counts = [ctypes.c_int() for _ in range(3)]
    assert occupancy(*(ctypes.byref(x) for x in counts)) == 0
    emit({"type": "metadata", "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
          "device": properties.name, "sm_count": properties.multi_processor_count,
          "occupancy_ctas_per_sm": dict(zip(["packed", "direct", "staged"], [x.value for x in counts])),
          "shared_memory_bytes_per_cta": 112 * 1024, "threads_per_cta": 256,
          "num_splits": 1, "torch": torch.__version__, "peak_reference_tflops": 407.0,
          "peak_reference_kind": "measured BF16 MMA ceiling", "iterations": args.iterations,
          "rounds": args.rounds, "seed": 4319,
          "library_sha256": hashlib.sha256(args.library.read_bytes()).hexdigest()}, args.output)
    q = rand(4096, HEADS, DIM)
    k, v = rand(4608, 1, DIM), rand(4608, 1, DIM)
    variants = {
        "prefill_packed_b1q4096": Packed(args.library, q, k[:4096], v[:4096], sink, 1, 4096, 4096),
        "prefill_fullwindow_b1q4096": Packed(args.library, q, k, v, sink, 1, 4096, 4608),
        "prefill_fullwindow_b1q128": Packed(args.library, q[:128], k[:640], v[:640], sink, 1, 128, 640),
    }
    batch, queries, length, page = 32, 4, 16384, 64
    pages = batch * length // page
    table = torch.randperm(pages, device="cuda", dtype=torch.int32).view(batch, -1)
    lengths = torch.full((batch,), length, device="cuda", dtype=torch.int32)
    dq, dk, dv = rand(batch, queries, HEADS, DIM), rand(pages, page, 1, DIM), rand(pages, page, 1, DIM)
    inputs = (dq, dk, dv, sink, table, lengths)
    def decoder(name, inputs, count, staged=False):
        config = SimpleNamespace(batch=count, queries=queries, page_size=page, window_left=512)
        result = Variant(name, args.library, 1, staged, inputs, config)
        result.batch, result.queries, result.keys = count, queries, length
        result.kind = "staged" if staged else "direct"
        result.flops = 2 * HEADS * (DIM + DIM) * count * queries * 513
        return result
    variants["decode_direct_b32q4"] = decoder("decode_direct_b32q4", inputs, batch)
    variants["decode_staged_b32q4"] = decoder("decode_staged_b32q4", inputs, batch, True)
    positions = torch.arange(length - 516, length, device="cuda")
    physical = table[:, positions // page].long()
    ck = dk[physical, positions[None] % page, 0].reshape(-1, 1, DIM).contiguous()
    cv = dv[physical, positions[None] % page, 0].reshape(-1, 1, DIM).contiguous()
    variants["decode_packed_b32q4"] = Packed(args.library, dq.view(-1, HEADS, DIM), ck, cv,
                                             sink, batch, queries, 516)
    repeated = (dq.repeat(32, 1, 1, 1), dk, dv, sink, table.repeat(32, 1), lengths.repeat(32))
    variants["decode_direct_repeated_b1024q4"] = decoder("decode_direct_repeated_b1024q4", repeated, 1024)
    checks = {}
    for name, variant in variants.items():
        result = check(variant)
        checks[name] = result
        emit({"type": "sanity", "variant": name, "relative_l2": result["relative_l2"],
              "max_lse_error": result["max_lse_error"]}, args.output)
    direct, staged, packed = [variants[x] for x in ["decode_direct_b32q4", "decode_staged_b32q4", "decode_packed_b32q4"]]
    assert torch.equal(direct.out, staged.out)
    assert torch.equal(direct.out.reshape_as(packed.out), packed.out)
    assert torch.equal(direct.lse, staged.lse)
    assert torch.equal(direct.lse.transpose(1, 2).reshape(-1, HEADS), packed.lse.T)
    graphs = {name: variant.capture(args.iterations) for name, variant in variants.items()}
    for graph in graphs.values():
        for _ in range(5):
            graph.replay()
    torch.cuda.synchronize()
    names = list(variants)
    samples = {name: [] for name in names}
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for round_index in range(args.rounds + len(names)):
        shift = round_index % len(names)
        for name in names[shift:] + names[:shift]:
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            if round_index >= len(names):
                samples[name].append(start.elapsed_time(end) * 1000 / args.iterations)
    for name, variant in variants.items():
        result = checks[name]
        assert torch.equal(variant.out.view(-1, HEADS, DIM)[result["ids"]], result["snapshot"])
        latency = statistics.median(samples[name])
        tflops = variant.flops / (latency * 1e6)
        emit({"type": "benchmark", "variant": name, "batch": variant.batch,
              "queries": variant.queries, "keys_per_request": variant.keys,
              "ctas": variant.batch * variant.queries, "median_us": latency,
              "useful_flops": variant.flops, "useful_tflops": tflops,
              "mfu_percent": tflops / 407.0 * 100, "samples_us": samples[name],
              "graph_output_bitwise_stable": True}, args.output)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as profile:
        for name in names:
            with torch.profiler.record_function(name):
                graphs[name].replay()
                torch.cuda.synchronize()
    profile.export_chrome_trace(str(args.trace))


if __name__ == "__main__":
    main()
