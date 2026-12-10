# macOS / Apple Silicon performance

Measured on an M4 base (10-core GPU, 16 GB) against the P104-100/Vulkan numbers
the kernels were written for.

## Where the time goes (HTDemucs, 15 s @ 44.1 kHz)

`demucs profile` on one 7.8 s segment (two segments make the 15 s clip):

| stage | per segment | note |
|---|---:|---|
| `transformer.attn.qk` | 767-832 ms | 80 calls, ~9.6 ms each |
| `transformer.attn.av` | 688-753 ms | 80 calls, ~9.0 ms each |
| `transformer.attn.soft` | ~507 ms | reads the 231 MB score matrix |
| `transformer.attn` (rest) | ~376 ms | split / merge / stats |
| `transformer.ffn` | ~196 ms | |
| `dec.rewrite.conv` | ~179 ms | |
| **one segment** | **1.27-1.34 s** | |

So attention is ~65% of the forward pass and the two score-matrix products are
the bulk of it.

## What the kernels actually achieve

`demucs kernels` (the engine's own per-shape benchmark, M4):

| kernel | ms | GFLOP/s | GB/s |
|---|---:|---:|---:|
| `matmul 2688x512x2048` | 11.5 | 489 | 2.8 |
| `matmul_bt scores 21504x64x2688` | 15.7 | 471 | 44.6 |
| `matmul AV 21504x2688x64` | 22.8 | 325 | **10.4** |
| `softmax 21504x2688` | 13.7 | — | 16.9 |
| `conv2d 3x3 48->96 @512x336` | 48.8 | 292 | 2.7 |
| `convT2d k8 s4 48->16 @512x336` | 12.1 | 175 | 6.4 |

The linear GEMMs sit at 325-490 GFLOP/s, i.e. 25-36% of this GPU's measured
1.36 TFLOP/s f32 tile ceiling — not the 3-4% the GGUF engines show, but still
3x below what the hardware does on a tuned shape. The AV product is the outlier:
it streams the 231 MB score matrix at **10.4 GB/s** where the same GPU sustains
~90 GB/s, so it is not bandwidth-limited but stalled (large `k`, 128x64 tile,
one barrier pair per 16-deep stage).

## Tile experiments (both bit-identical, both reverted)

The tile choice is shape-based in `gemm_into_job`. Two variants were measured
on the QK product (`k = dim_head = 64`, so only four k-stages per tile):

| QK tile | `attn.qk` per segment | verdict |
|---|---:|---|
| 128x128 (shipped) | 767-832 ms | baseline |
| 128x64 (`gemm_transb_bn64`) | 768-790 ms | no change |
| 64x64 (`gemm_transb_bm64`) | 846-847 ms | 3% slower |

Changing the tile only changes which workgroup computes which output, so the
results are bit-identical — verified by separating the same clip before and
after and comparing all four stems byte for byte (`bass`, `drums`, `other`,
`vocals`: identical).

## Next

The AV product (10.4 GB/s) is the one kernel whose gap is large enough to be
worth a port: its `A` operand is the score matrix read once, row-major, so a
staging that issues wider loads (or double-buffers the stage) should recover a
large part of the 9x. That is a kernel change in `gemm_wgsl_bk`'s A path, and it
is bit-identical as long as the k traversal stays in the same order.
