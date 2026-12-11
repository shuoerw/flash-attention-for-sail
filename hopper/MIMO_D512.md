# MiMo D512 asynchronous-copy loader comparison

This branch records a controlled paged-loader comparison. See
[measurements and limitations](../benchmarks/MIMO_D512_LOADERS.md). The clean
`D512-accurate` implementation remains the production baseline. The FA3 Python API is unchanged. For BF16, 64 query heads, one KV head, D512, left window 511 or
512, and 64- or 128-token pages, the dispatcher uses the following paths.

| Input | KV access |
| --- | --- |
| Paged, up to four query positions per request | Direct reads from the page table |
| Paged, more than four positions | Gather the active suffix into a temporary buffer |
| Packed variable-length K/V | Original packed kernel |

For variable-length queries the dispatch uses the supplied maximum query
length. Each 32-key block uses per-thread 16-byte asynchronous vector copies, with
page translation and the existing shared-memory swizzle. Invalid keys are
zero-filled. Packed and staged input paths retain AIU copying. The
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
