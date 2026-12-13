# Changelog

## Unreleased

nanoGPT (`model.py`, `train.py`'s loop and `sample.py`) now runs with no CPU fallbacks: training with the default
`bias=False` LayerNorm, gradient clipping and `compile = True`, and `generate()` with top-k sampling.

Fixed:
- a convolution over a large batch (e.g. `Conv2d(1, 16, 3)` on 2500 x 28 x 28: 1.96M output pixels) aborted the
  whole process with a wgpu panic, "Each current dispatch group size dimension ([1, 122500, 1]) must be less or
  equal to 65535": the implicit-GEMM kernels put one workgroup per row tile of batch x pixels on the dispatch's y
  dimension. Row tiles past 65535 now go over a (y, z) grid, in the forward, grad input (also per stride phase),
  fused-stack plans and the split-K reduce of grad weight. Dispatches that fit are unchanged (z = 1).
- the same limit in other ops: a matmul / `Linear` over more than ~1M rows runs as row blocks, layer norm over more
  than 65535 rows stays on the GPU (it used to fall back to the CPU), and column sums over more than ~1M columns,
  transposes of more than ~2M rows and depthwise grad weight with channels x taps > 65535 take another path instead
  of crashing. `launch()` now raises a `RuntimeError` naming the kernel and grid for any dispatch over the limit,
  instead of letting wgpu abort the process. `notes/scripts/big_dispatch_check.py` checks all of these vs the CPU.
- `backward()` on the device failed PyTorch's internal assert `device_ready_queues_.size()` when autograd had
  already run in the process before `import omarchy_mac_torch` (a long-lived notebook kernel). The import now
  detects this, warns, and runs backward on the calling thread instead.

Faster:
- printing a device tensor (`repr`, `print`, debuggers' variable views) formats a CPU copy when every value is shown
  (at most `PRINT_OPTS.threshold` values) instead of ~6 GPU round trips per value: 605 -> 4 ms for 512 values, same
  output. Large tensors are summarized by PyTorch and keep the normal path.
- embedding backward onto a small table (a character vocabulary over a long sequence) sums per workgroup in
  workgroup memory before touching global memory, instead of every row doing a global compare-and-swap on the same
  few addresses: 275 -> 4.6 ms for 1M tokens into a 65 x 65 table (a full bigram step 301 -> 24 ms). Used when the
  table has at most 4096 rows and at least 64 tokens per row on average; GPT-2's embeddings keep the existing kernel.
- matmul (`mm`, `addmm`, `bmm`) uses a vectorised kernel when every operand is 16-byte aligned: vec4 loads and
  stores, operands with k as the fast dimension transposed in registers, 128x128 tiles with a 32-deep K-tile. 1.27 vs
  0.82 TFLOP/s on GPT-2's shapes; a GPT-2 124M training step goes from 641 to 487 ms (3.1x the CPU).

Added:
- layer norm with only a weight or only a bias, forward and backward (nanoGPT's `bias=False` LayerNorm).
- `linalg_vector_norm` (orders 1, 2, inf, -inf and any p > 0) and `amax` / `amin`, so `clip_grad_norm_` stays on the
  GPU; `max` / `min` (full, and along a dim with indices).
- advanced indexing with 1 to 4 integer index tensors on any dims, with broadcasting and PyTorch's result layout
  (`x[:, [-1], :]` in nanoGPT's inference forward, `x[torch.arange(n), targets]`).
- `topk` (radix select + bitonic sort, k up to 1024; ties resolve to the lower index) and `multinomial` (with or
  without replacement, up to 64 samples without).
- GradScaler: `_amp_foreach_non_finite_check_and_unscale_`, `_amp_update_scale_`, grad scaling in fused SGD / Adam /
  AdamW (read from the device, so a step never waits), AMSGrad in fused Adam / AdamW, float32 <-> float64 casts and
  an exact float64 reciprocal.
- `pin_memory()` / `is_pinned()`.
- plain `torch.compile(model)` (Inductor) on this device uses the `omarchy_mac_torch` backend instead of failing.

## 0.2.0

A restructure for reliability. Measured on an M1 Pro: AlexNet training 167 -> 160 ms/step (3.1x the CPU), ResNet-18
3.6x, PyTorch's OpInfo sweep (~640 ops, forward and gradients) with no wrong answers.

Fixed (wrong results before):
- `avg_pool2d` ignored its kernel size, stride and padding (always 2x2).
- comparisons (`<`, `>`, `==`, ...) ignored broadcasting.
- `max_pool2d(..., return_indices=True)` returned the wrong indices for 2x2 windows.
- NaN handling in comparisons, `isnan`, `argmax` and max pool (the shader compiler may assume NaN never occurs).
- layer norm with only a bias, or only a weight, computed wrong gradients.
- `num_batches_tracked` wasn't updated by fused stacks; batch-norm statistics are now computed the stable way
  everywhere.
- strided bool tensors were allocated a quarter of the memory they need.
- bind groups leaked on `empty_cache()`; the download staging buffer leaked when it grew.

Changed:
- Unsupported cases fall back to the CPU instead of raising (softmax on 3-D tensors, argmax over other dims, addmm
  with alpha/beta, reductions over non-adjacent dims, ...). One wrapper does this for every op.
- Tensors store exactly PyTorch's bytes for every dtype (int64 as 8 bytes, bool as 1). `torch.save`, `deepcopy`,
  `.view(dtype)` and storage copies work through PyTorch's own storage path; the patches to `Tensor.__deepcopy__`,
  `__reduce_ex__`, `F.cross_entropy` and `nn.Module.to` are gone.
- Fused conv/BN/ReLU/pool stacks are applied automatically on first use (PyTorch's global forward hook) instead of by
  patching `Module.to`; `accelerate(model)` still does it explicitly.
- Device generator, `torch.manual_seed` seeding, RNG state, events and stream queries now work.
- Uploads no longer wait for the GPU; waits block on the exact submission instead of polling.
- Memory pool size classes are finer above 1 MiB (at most 12.5% waste instead of up to 50%).
- GPU errors are raised as Python exceptions; `OMARCHY_MAC_TORCH_DEBUG=1` names the op; out-of-memory frees the cache
  and retries, then raises `torch.OutOfMemoryError`.
- The backend refuses to load against a different torch than it was built for.

Added: strided convolution input gradients on the GPU, conv bias in the GEMM epilogue, in-place elementwise ops,
general strided elementwise kernel (any rank, any strides), softmax over any dim, workgroup-tree and split
reductions (a 16M-element sum: 36 ms -> 0.6 ms), general average pooling, `nll_loss`, GELU, AdamW, cat/stack along
any dim, `masked_fill`, integer add, `tools/conformance.py`, `tools/acceptance.py`, `tools/bench.py`, shadow mode,
strict mode, `tools/check.py` (all checks locally, on the GPU).

Added after the first 0.2.0 draft: faster GEMMs (vec4 shared tiles, unrolled loaders; AlexNet 160 -> 128 ms/step,
ResNet-18 131 -> 103), stride-phase grad input (17x on AlexNet's stride-4 layer), and a `torch.compile` backend with
BN+ReLU, conv-epilogue and pointwise fusion.

Removed: the original Python/wgpu-py backend (`OMARCHY_MAC_TORCH_BACKEND=python`).
