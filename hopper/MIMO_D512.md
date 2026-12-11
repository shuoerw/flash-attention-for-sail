# MiMo D512 sliding-window attention on M890P

The implementation uses the existing FA3 Python API. For BF16, 64 query heads, one KV head, D512, left window 511 or
512, and 64- or 128-token pages, the dispatcher uses the following paths.

| Input | KV access |
| --- | --- |
| Paged, up to four query positions per request | Direct reads from the page table |
| Paged, more than four positions | Gather the active suffix into a temporary buffer |
| Packed variable-length K/V | Original packed kernel |

For variable-length queries the dispatch uses the supplied maximum query
length. Each 32-row tile copies its first contiguous part with AIU. If the
tile crosses a page boundary, asynchronous vector copies fill the remaining
rows using the same shared-memory layout. Invalid rows are zero-filled. The
forward tile order, final-tile masking and online softmax rescaling follow
`D512-accurate`. Use that revision as the numerical reference.

## Build and verify

Use a clean checkout and a PPU-enabled Torch environment. Initialize the
Actlize submodule recorded by this branch on a fresh clone. The helper builds
**only the M890P D512 BF16 inference subset**. Keep it in an isolated environment
if other applications depend on FA3 for additional head dimensions or dtypes.

```bash
git submodule update --init csrc/actlize
bash hopper/build_mimo_d512.sh
python -m pip install --no-deps --force-reinstall hopper/dist/flash_attn_3-*.whl
python -m pytest -q hopper/test_mimo_d512_swa.py
```

Restart workers without the earlier FA3 override library and recapture
CUDA Graphs. With four query positions the timeline should contain
`d512_swa_fwd` without `gather_active_suffix`. With five positions it should
contain both. Speed depends on page crossings and the live KV lengths.

## Decode split-KV

For paged decode with at most four query positions per request, explicit
values of 2, 4 or 8 for the existing Python API's `num_splits` argument divide
the attended window at 32-key block boundaries. The QK, online-softmax and
PV loop is unchanged. Each split writes a normalized FP32 partial output
and an FP32 log-sum-exp, and a separate kernel merges them while including
the FP32 sink once. Empty splits contribute zero mass.

The default and `num_splits=1` retain the unsplit path. Packed prefill and
longer paged queries retain their existing paths. Split selection remains
explicit: the measured B16/B32 × Q4 workloads regress with splitting.
See [decode measurements](../benchmarks/MIMO_D512_DECODE.md) for timings, MFU
and reproduction commands.
