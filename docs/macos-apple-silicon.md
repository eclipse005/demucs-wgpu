# macOS / Apple Silicon performance

Measured on an M4 base (10-core GPU, 16 GB) against the P104-100/Vulkan numbers
the kernels were written for.

## Which command measures which path

This matters: `profile` and `kernels` take no `--device` and run the **host
(CPU) forward**. Only `bench --device ...` and `separate --device ...` touch the
GPU. The first version of this document mixed the two up.

| command | path |
|---|---|
| `demucs profile` | host forward, timed with `DEMUCS_PROFILE` |
| `demucs kernels` | host kernels on the model's shapes |
| `demucs bench --device metal` | one 7.8 s segment, device forward |
| `demucs separate --device metal` | the whole chunked pipeline |

## End to end (15 s @ 44.1 kHz, htdemucs)

| path | separation | per 7.8 s segment |
|---|---:|---:|
| Metal | 3.25-3.30 s (RTFx ~4.6x) | 1050-1085 ms (`bench`) |
| CPU (10 rayon threads) | 4.07-4.10 s | ~1.28 s (`profile`) |

The CPU run spends ~27 s of user time, so it is using every core and still lands
~25% behind the GPU.

## CPU per-stage (`profile`, host)

| stage | per 7.8 s segment |
|---|---:|
| `transformer.attn.qk` | 767-832 ms |
| `transformer.attn.av` | 688-753 ms |
| `transformer.attn.soft` | ~507 ms |
| `transformer.attn` (rest) | ~376 ms |
| `transformer.ffn` | ~196 ms |
| `dec.rewrite.conv` | ~179 ms |
| **one segment** | **1.27-1.34 s** |

## CPU kernels (`kernels`, host)

| kernel | ms | GFLOP/s | GB/s |
|---|---:|---:|---:|
| `matmul 2688x512x2048` | 11.5 | 489 | 2.8 |
| `matmul_bt scores 21504x64x2688` | 15.7 | 471 | 44.6 |
| `matmul AV 21504x2688x64` | 22.8 | 325 | 10.4 |
| `softmax 21504x2688` | 13.7 | — | 16.9 |
| `conv2d 3x3 48->96 @512x336` | 48.8 | 292 | 2.7 |

## What the GPU timestamp tool can and cannot say

`DEMUCS_GPU_TIMINGS=1` records one pass-begin timestamp per dispatch and
differences consecutive ones. On Metal, `wgpu-hal` hardcodes
`timestamp_period = 1.0` ("known for Apple Silicon"), but the counter does not
tick at 1 ns: a one-chunk 5 s clip reports **1.93 s of GPU time against a 1.16 s
wall**, while `bench` measures 1.05 s per segment. The absolute totals therefore
overstate by ~1.8x, and the last ~60 dispatches of each report come out as
0.0 ms. Use the table for relative weight only; use `bench` for real numbers.

Directional shares of one segment (reported / 1.8):

| group | share |
|---|---:|
| bias / batched-row-bias GEMMs | ~35% |
| attention QK + AV | ~15% |
| group-norm family | ~18% |
| STFT + iSTFT | ~6% |
| transposes, GLU, im2col/col2im | rest |

## Where the GPU actually sits

The model's Linear and attention work is ~320 GFLOP per 7.8 s segment (five
layers of `4x(512x512) + 512x2048 + 2048x512` at `m = 2688` and again at
`m = 1344`, plus ten dense `2688x2688x64` attention products). At 1050 ms that
is **~300 GFLOP/s, 22% of this GPU's measured 1.36 TFLOP/s f32 GEMM ceiling**.
The split explains most of the gap:

- the attention products are low-intensity by construction (`k = dim_head = 64`)
  and run at ~320 GFLOP/s;
- the narrow `n = 512` Linears fill only 44-84 workgroups and run at
  0.33-0.8 TFLOP/s;
- the wide `n = 2048` Linears are at 1.25-1.54 TFLOP/s, i.e. at the ceiling.

## Experiments that measured neutral (all reverted)

Every one of these kept the four stems byte-identical, so they are
scheduling-only switches; none is worth carrying.

| experiment | result |
|---|---|
| QK 128x64 tile (`gemm_transb_bn64`) | 768-790 ms vs 767-832 ms (CPU profile) |
| QK 64x64 tile (`gemm_transb_bm64`) | 3% slower |
| `BK = 32` (halves the k stages) | AV 23.1 vs 22.8 ms (host kernel) |
| coalesced B walk | AV 23.4 vs 22.8 ms (host kernel) |
| one compute pass per forward (677 -> 1) | 3.25-3.30 s vs 3.28-3.30 s |
| subgroup probe (Metal reports 4..64, probe finds 32) | 3.26 s vs 3.28 s |
| bias GEMM 64x128 tile for `n <= 512` | 1050-1055 ms vs 1052-1055 ms |

The attention is already fused: `exp(scale*a - max)/sum` is folded into the AV
product's A staging, so the 231 MB score matrix is read once instead of
read-modify-written twice.

## The iSTFT split (landed)

The 4096-point inverse FFT used to run one workgroup per frame on 32 KiB of
shared memory, which admits one workgroup per core, and cost 77 ms of the
7.8 s chunk. The last stage of its decimation-in-time network is the only one
that mixes shared indices below and above 2048: stages 0..10 are exactly two
independent 2048-point transforms, one on the even input samples and one on
the odd. Running them as two workgroups of 16 KiB shared memory each therefore
executes **the same butterflies in the same order**, only with two workgroups
per core instead of one. Their 2048 results are exchanged through a scratch
buffer, and a second dispatch runs the untouched stage 11 (including the
windowed store) on those operands. Every intermediate is the same floating
point value the 32 KiB kernel computed.

Measured on the M4, three interleaved pairs of `demucs bench` on a 7.8 s
chunk:

| | chunk forward |
|---|---:|
| single workgroup (32 KiB) | 863.0-864.4 ms |
| split (2 x 16 KiB + finish) | 818.4-820.8 ms |

**-44 ms (-5.1%)**. The four stems on the 15 s fixture stay byte-identical
(`11b5735e / 4c35544c / f3262962 / 5ca9e50f`), and the `gpu_istft` test checks
the split against the single-workgroup form byte for byte. The split is now
the default; `DEMUCS_ISTFT_SINGLE=1` selects the old path for A/B.

## What is left

The remaining wins need arithmetic changes, not scheduling:

- **flash attention**, fusing QK + softmax + AV into one pass. It would drop the
  231 MB scores round trip, but the reductions happen in a different order, so
  the stems stop being byte-identical.
- **a fused group norm**, one pass instead of `partial`/`combine`/`apply`. The
  split reduction is what makes 4096-element segments affordable to launch; a
  fused version changes the summation order for the same reason.

Both are on the wrong side of the alignment rule ("performance only, never
precision") without an explicit sign-off, so the tree keeps the bit-identical
forms.
