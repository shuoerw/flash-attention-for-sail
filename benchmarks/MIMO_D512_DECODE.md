# D512 SWA decode split-KV measurements

The split implementation preserves the existing 64-head, D512 QK / online-softmax / PV loop. It partitions the attended window at 32-key block boundaries, writes normalized FP32 partial outputs and FP32 LSE, then merges the partials in one additional kernel. The FP32 attention sink is included once during the merge. Empty splits have zero output and LSE = -infinity.

`num_splits=1` is unchanged and is bitwise equal to the baseline. Explicit `num_splits=2`, `4`, and `8` are supported for paged decode with at most four query positions per request. No automatic split policy is enabled: the measured B16 × Q4 and B32 × Q4 workloads regress. Packed prefill and longer paged queries retain their existing dispatch and computation.

## Method

Measured on one idle M890P GPU with 39 SMs, PPU SDK 2.2.1 and Torch 2.13. Baseline source: `6475ff7979c307af2dfcc1984ec4ea10b66c4a36`. All variants use identical BF16 Q/K/V tensors, 64 Q heads, one KV head, D512/V512, shuffled 64-token pages, KV length 16384, left window 512 (513 attended keys), FP32 sink, seed 4319.

These are native GPU kernel measurements with preallocated buffers, not model end-to-end latency or Python API latency. Each sample replays a CUDA Graph containing 32 calls; report the median of nine samples with rotating variant order after warmup. Split timings include both partial attention and the merge. The staged control includes KV gathering. Correctness checks run outside timing.

Useful FLOPs = `2 × B × Q × 64 × 513 × (512 + 512)`. MFU here uses the same **415 TF/s BF16 reference ceiling** as the PPU report; this is not a vendor rated peak. The H200 report uses its separate 989.5 TF/s rated dense BF16 peak, so those percentages have different denominators.

## Results

Each cell is **latency in µs / MFU**. B is requests; Q is query positions per request. B32 × Q4 therefore contains 128 query positions.

| Workload | Unsplit direct | Split 2 | Split 4 | Split 8 |
| --- | --- | --- | --- | --- |
| B1 × Q1 | 63.19 / 0.26% | 46.54 / 0.35% | 34.63 / 0.47% | 29.20 / 0.55% |
| B1 × Q4 | 63.02 / 1.03% | 46.61 / 1.39% | 34.23 / 1.89% | 29.39 / 2.21% |
| B4 × Q4 | 63.31 / 4.10% | 48.35 / 5.36% | 42.66 / 6.08% | 58.77 / 4.41% |
| B16 × Q4 | 80.69 / 12.85% | 110.12 / 9.42% | 139.69 / 7.42% | 193.32 / 5.36% |
| B32 × Q1 | 66.60 / 7.78% | 62.59 / 8.28% | 79.77 / 6.50% | 110.07 / 4.71% |
| B32 × Q4 | 154.18 / 13.45% | 205.47 / 10.09% | 250.68 / 8.27% | 358.52 / 5.78% |

At B32 × Q4, the staged unsplit control takes **120.98 µs / 17.14% MFU**, including gathering, versus **154.18 µs / 13.45%** for direct paged reads. Its output and LSE are bitwise equal to the direct baseline. At B1 × Q4, the staged control takes 36.07 µs; split 8 takes 29.39 µs.

Split-KV helps small grids but does not fix the utilization gap at B16/B32 × Q4. At B32 × Q4, split 2 adds a 32 MiB FP32 partial-output write and a 32 MiB read for the merge. The trace measures roughly **178.84 µs partial attention + 25.87 µs merge**; the unsplit kernel is about 153.16 µs in that same trace. Splitting does not reduce the attention arithmetic, and its extra output traffic and duplicated setup are not offset at this batch size.

The final split attention kernel uses 248 vector registers with zero stack allocation. Its partial-output epilogue reuses shared memory for vector stores; the merge uses vector FP32 loads and packed BF16 stores.

## Correctness and artifacts

- **134 tests passed** through the installed wheel: 94 short-query/split tests plus 40 existing packed/paged D512 regression cases.
- Covers fixed and ragged queries, zero-length KV, zero-length query sequences, unused query positions, strided operands and caller-provided output, 64/128-token pages, left windows 511/512, FP32 sinks, and CUDA Graph replay after changing Q/page mappings/KV lengths.
- `num_splits=1` is bitwise equal to the old direct path. Splitting changes BF16 rounding/reduction order; tests compare against an independent FP32 attention oracle. The B32 × Q4 sampled relative L2 errors are 0.00220 unsplit, 0.00215 split 2, 0.00211 split 4 and 0.00207 split 8. These are synthetic-input tests, not an EKK replay or model accuracy result.
- Raw timings, all build manifests, native binaries, build logs, the wheel, availability logs and the single-GPU trace are archived on beavor at `/home/admin/dev/t-head/dev/d512-decode-results-20261211`.
- Final timing files: `split-b*q*-v3.jsonl`; final test log: `correctness-v3.log`; trace: `split-b32q4-v3.trace.json`; per-kernel durations: `split-b32q4-v3.trace-summary.json`.

## Reproduce

Use an isolated PPU Torch environment with the repository's Actlize submodule initialized. Build a native baseline from the baseline source tree and a candidate from this branch:

```bash
python benchmarks/build_mimo_d512_decode.py --source /path/to/baseline --output /path/to/baseline.so
python benchmarks/build_mimo_d512_decode.py --source "$PWD" --output /path/to/candidate.so
python benchmarks/bench_mimo_d512_decode.py --baseline /path/to/baseline.so --candidate /path/to/candidate.so --staged-control --batch 32 --queries 4 --splits 1 2 4 8 --output /path/to/new-results.jsonl --trace /path/to/new-trace.json
```

Expose exactly one idle GPU. The benchmark refuses to overwrite results. `benchmarks/run_mimo_d512_if_idle.py` can supervise a named container and stop only that container if an unrelated GPU job appears. Build and public-API tests use `hopper/build_mimo_d512.sh` and the commands in `hopper/MIMO_D512.md`.

MFU uses the corrected **415 TF/s** denominator. Archived original timing logs are preserved; `*.mfu415.jsonl` files contain recalculated MFU with identical measured latencies and useful TF/s.
