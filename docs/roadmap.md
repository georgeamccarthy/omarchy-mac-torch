# Roadmap

Ordered by payoff. The conformance sweep (`results/conformance.json`) and acceptance table say where the time goes;
re-rank from them.

## 1. Transformers on the GPU
Done: attention's masking ops (`isneginf`, `all`/`any`, `where(out=)`, `tril`/`triu`, `arange`), embedding backward
(scatter-add by compare-and-swap) and batched `bmm` (one dispatch per batch instead of one per matrix) moved ViT from
0.17x to 1.2x the CPU and GPT from 0.19x to ~1.0-1.3x, with no fallbacks. Next: fewer elementwise dispatches (graph
replay, #4), and a fused attention kernel (softmax(QK^T)V in one pass, flash-attention style).

## 2. The fallback long tail
Done: mixed-dtype arithmetic and comparisons (float32 with int/bool, int/int true division) via a GPU cast kernel,
which also moved `.to(dtype)` between float32/int32/int64/bool/uint8 onto the GPU (int64 -> float32 beyond 2^31 can
differ from the CPU by one rounding step); depthwise convs at any stride / padding / kernel size (MobileNet).
Still to do, from the sweep's ranking: `gather`/`scatter`/`scatter_add` along any dim, `sum` over bool/int with dims,
`amax`/`amin`/`max.dim`, `linalg_vector_norm` (clip_grad_norm), bool ops (`logical_not`, `&`, `|`), `sort`, `flip`,
grouped (non-depthwise) and transposed convolutions.

## 3. Faster GEMMs
Matmul done for aligned operands (`gemm.mm_vec_source`, 1.27 TFLOP/s on GPT-2's shapes, up from 0.82). Convolutions next.
Convolutions run at a few hundred GFLOP/s on a GPU that can do several thousand. Options, cheapest first: hoist the
im2col index math out of the k loop; vec4 loads; larger register tiles; cooperative matrix (Apple's simdgroup
matrices, `VK_KHR_cooperative_matrix`, patches in Joshua Warren's Mesa fork). ggml-vulkan's matmul shaders are already
tuned on Honeykrisp and CubeCL has an autotuned WGSL matmul: borrow from them.

## 4. General fusion instead of fused stacks
Done: a `torch.compile` backend (`compile.py`) that works on any model structure: BN+ReLU fused forward and backward,
bias/ReLU in the conv GEMM epilogue, eval BN folded into conv weights, generated kernels for elementwise chains. It is
as accurate as eager mode but only about as fast (ResNet-18 108 vs 109 ms; SeparableCNN 22 ms vs 17 ms with the fused
stacks). What the stacks still have: a prebuilt plan owns its memory and replays a fixed list of dispatches (1 ms of CPU
per step vs 5 ms running the graph op by op), and no copy-back of BatchNorm buffers after each step.
Next: graph capture and replay for compiled graphs (static memory planned at compile time, the dispatch list recorded
once, like CUDA graphs), and keeping BatchNorm buffer updates inside the graph. Then retire `plans.cpp` and `stacks.py`.

## 5. fp16 / bf16
Tried on matmul (M1 Pro): f16 shared tiles with f32 accumulation give nothing, f16 accumulation is 1.5x faster but
has 1e-2 relative error, and folding f16 partial sums into f32 once per K-tile spills registers and is slower than
f32. The M1's f16 ALU rate equals its f32 rate, so the only gain would be from smaller tensors (memory traffic), not
from arithmetic.
`shader-f16` storage and math as a code-generation option in `gemm.py` and `ew.wgsl` (ONNX Runtime and ggml-vulkan
have fp16 kernels to borrow). Halves memory traffic, which is most of the elementwise cost.

## 6. Project
- Prebuilt wheels per torch version (the hatch hook already tags them per platform), a release workflow.
- `tools/check.py --full` as a pre-push hook, so every push has run the sweep and benchmarks on real hardware.
- Reports from M1/M2 Max/Ultra and M2 machines.

See also `docs/driver-roadmap.md` for driver-side work (Honeykrisp, the Asahi kernel driver).
