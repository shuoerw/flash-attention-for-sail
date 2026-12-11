# Unsplit D512 prefill/decode MFU

All measurements use **num_splits=1** and the unmodified `D512-accurate` source at `6475ff7979c307af2dfcc1984ec4ea10b66c4a36`. No split-KV kernel or merge is present. This measurement changes no production kernel code.

## Measurement

One idle M890P with 39 SMs, PPU SDK 2.2.1, Torch 2.13; 64 Q heads, one KV head, D512/V512, BF16 Q/K/V, FP32 sink, left window 512. Main prefill is B1 × Q4096 with 4096 KV positions. Main decode is B32 × Q4 with KV length 16384 and shuffled 64-token pages. Every decode query attends exactly 513 keys. Prefill FLOPs count the actual causal windows, including the short windows at the sequence start.

Native GPU timing with preallocated buffers, CUDA Graphs containing 32 calls, rotating workload order, and nine samples after warmup. MFU uses the same **415 TF/s BF16 reference ceiling** for every row. Timings exclude Python API overhead; staged decode includes its gather kernel. Compacted-KV decode excludes compaction and serves only as a control. Each CTA handles one query position and all 64 Q heads.

| Workload | CTAs | Latency (µs) | Useful TF/s | MFU |
| --- | ---: | ---: | ---: | ---: |
| Packed prefill, B1 × Q4096 | 4096 | 1899.72 | 135.92 | 32.75% |
| Direct paged decode, B32 × Q4 | 128 | 155.31 | 55.42 | 13.35% |
| Staged decode including gather, B32 × Q4 | 128 | 121.91 | 70.60 | 17.01% |
| Compacted-KV decode control, B32 × Q4 | 128 | 86.85 | 99.10 | 23.88% |
| Full-window packed control, B1 × Q4096 | 4096 | 2014.93 | 136.69 | 32.94% |
| Full-window packed control, B1 × Q128 | 128 | 85.16 | 101.06 | 24.35% |
| Repeated-cache direct control, B1024 × Q4 | 4096 | 3744.23 | 73.56 | 17.72% |

## Why decode loses MFU

There are two measured effects.

1. **The smaller query grid lowers utilization even with contiguous KV.** The full-window packed controls use the same kernel, the same 513-key window per query, and the same data prefix. Reducing Q from 4096 to 128 lowers MFU from **32.94% to 24.35%**. Runtime occupancy queries report two resident CTAs per SM for all three kernel variants: 78 CTA slots over 39 SMs. The 128-CTA grid supplies only about two waves, with 50 CTAs in the last wave; 4096 CTAs supply about 53 waves. This exposes filling/draining and incomplete final-wave costs. The similarly sized contiguous-KV decode control reaches 23.88% MFU.

2. **The direct paged KV loader adds substantial work.** The identical B32 × Q4 decode inputs take **86.85 µs / 23.88% MFU** with compact contiguous KV and **155.31 µs / 13.35%** through direct page-table reads. Outputs and LSE are bitwise identical. In `load_paged_tile`, AIU loads the prefix within the first page, while a per-thread asynchronous-vector loop loads the remainder across the page boundary and zero-fills the final partial block. With this workload, the sliding windows start at offsets 60–63 in a 64-token page. Eight of the 17 key blocks per query therefore need 28–31 valid keys through that tail-copy path. The final one-key block also runs per-thread zero-filling for the other 31 positions. The contiguous path uses AIU for the full block instead. The measured path difference is approximately **68.46 µs**; attributing individual instructions within it would require hardware counters.

For staged decode, the trace shows **35.44 µs gathering + 85.62 µs attention** (median kernel durations), consistent with 121.91 µs total graph timing and 17.01% MFU. Thus gathering explains why its total MFU is lower than the approximately 24.4% contiguous attention-only control. The direct paged path avoids the separate gather but currently takes more time in its own loader.

As a diagnostic, repeating the 32 decode requests and page-table rows 32 times supplies 4096 CTAs without increasing the unique KV allocation. Direct decode then reaches only **17.72% MFU**. This is an artificial cache-sharing control, not a realistic B1024 result. It supports the conclusion that increasing the grid alone does not remove the paged-loader bottleneck.

## Validation and artifacts

All seven workloads passed sampled independent FP32 attention checks (relative L2 < 0.00220; maximum LSE error 1.44e-6) and graph-replay stability checks. The direct, staged and compacted B32 × Q4 outputs and LSE match bit-for-bit. Compiler resources remain 248 vector registers and zero stack allocation. No new production code or split policy was introduced.

Canonical benchmark code is on beavor in `/home/admin/dev/t-head/dev/flash-attention-d512-decode-split-kv/benchmarks/bench_mimo_d512_unsplit.py`; the source being measured is the separate, clean `/home/admin/dev/t-head/dev/flash-attention-d512-accurate` checkout. Raw data, source/build hashes, library, log, GPU availability evidence and single-GPU trace are archived at `/home/admin/dev/t-head/dev/d512-unsplit-mfu-results-20261211`.

```bash
python benchmarks/build_mimo_d512_decode.py --source /path/to/D512-accurate --wrapper benchmarks/csrc/mimo_d512_unsplit_bench.cu --output /path/to/libd512_unsplit.so
python benchmarks/bench_mimo_d512_unsplit.py --library /path/to/libd512_unsplit.so --output /path/to/new-results.jsonl --trace /path/to/new-trace.json
```

Expose exactly one idle M890P. The benchmark refuses to overwrite existing results. Useful attention FLOPs are `2 × 64 × (512 + 512) × sum(attended_key_count_per_query)`.

MFU uses the corrected **415 TF/s** denominator. Archived original timing logs are preserved; `*.mfu415.jsonl` files contain recalculated MFU with identical measured latencies and useful TF/s.
