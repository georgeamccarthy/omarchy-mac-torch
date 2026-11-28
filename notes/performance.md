# performance notes

measured on a macbook pro 16" (m1 pro), omarchy, honeykrisp, pytorch 2.15, cpu on the 4 fastest cores.

## alexnet (61M params, 224x224)
| | cpu | gpu | speedup |
|---|---|---|---|
| training, batch 16 | 441 ms/step | 148 ms/step | 3.0x |
| inference, batch 16 | 61.7 ms | 49.2 ms | 1.25x |
| inference, batch 64 | 216.8 ms | 166.8 ms | 1.3x |

how it got there (training, batch 16): 456 ms on the cpu. first gpu run 3.8 s/step, because the 11x11 stride-4 first conv and the three 3x3 stride-2 max pools ran on the host. strided conv + general max pool kernels: 191 ms. fused sgd (the momentum update was a quarter of the step) and the matmul through the gemm template with split-k: 147 ms.

## where the time goes (native_kernel_times.py / alexnet_profile.py, each kernel run alone)
- convolution gemms are about half of a training step and run at 400-500 gflops. the gpu has several thousand. most of the gap is the loaders doing im2col index math for every element (integer divisions in the k loop) and the small tiles.
- the cpu side is not a factor: issuing a whole step costs 1-2 ms (about 1.6 us per op), the step is entirely gpu bound.
- a dependent dispatch costs 12-19 us on the gpu (dispatch_latency.py). dispatch count matters less than kernel efficiency.

## things that were tried
- batchnorm statistics/backward reductions split over 8 workgroups per channel + a finalize kernel: ~9% on a small convnet.
- gemm tile and split-k autotuning per shape: ~5%.
- folding batchnorm into the next conv's input loader in eval: no measurable win for 3x3 (the loader redoes the transform 9x per element), kept only for 1x1.
- a plain register-blocked matmul with a 64x64 tile was slower than a 16x16 one for tall-skinny classifier shapes (too few workgroups). fixed by using split-k.
- idle-gap throttling to keep the desktop smooth cost ~30% for a nominal 10%. replaced by a bounded queue whose chunk size adapts to measured gpu time.

## desktop smoothness
the gpu is shared with the compositor. the queue limiter keeps at most ~8 ms of queued gpu work (3 chunks, chunk size adapts), so a frame never waits long behind a training step. if you see lag, call `omarchy_mac_torch.set_queue_depth(depth, chunk)` with a smaller target.

## gemm template, round 2 (0.2.x)
measured with `tools/gemm_bench.py` (alexnet's convs at batch 16, plus matmul):
- shared-memory tiles as `vec4` arrays and unrolled loaders: conv 540 -> ~730 gflops, matmul 600 -> 880. the inner
  loop had been doing 12 scalar shared loads per 32 fmas; now 3 vec4 loads.
- strided grad-input split into stride phases (one dense gemm per (py, px), no skipped taps): alexnet's stride-4 first
  layer 844 -> 50 ms; resnet's stride-2 layers stop paying 4x.
- alexnet training 160 -> 128 ms/step (4.3x the cpu), resnet-18 131 -> 103 (4.9x).

tried and reverted (both slower because live registers cost more than integer divisions here; kernels start spilling):
- prefetching the next k-tile into registers (software pipelining): -50%.
- hoisting each loader slot's row decomposition out of the k loop + a k-side index table instead of divisions: -15-20%.

## torch.compile backend (0.2.x)
correct (as accurate as eager) on separablecnn, plaincnn, resnet-18, mobilenetv3, vit. speed ~ eager: the fused ops
remove kernels, but each step pays ~5 ms of python graph execution (vs ~1 ms for a prebuilt plan) and aotautograd
copies batchnorm's running stats back after every step (~40 tiny dispatches on separablecnn). graph replay with static
memory is the fix (roadmap #4).

next levers: subgroup operations (share operands across a simd instead of through shared memory) and cooperative
matrix (`docs/roadmap.md` #3). the template is at ~15% of fp32 peak.

## gpt-2 124m, round 2 (batch 4 x 128, adamw): 477 -> 465 ms/step
- column reductions (bias grads, `sum(dim=0)`) had one workgroup per column, so lanes read `inner` floats apart. new
  `reduce_cols` (16 columns x 16 row lanes, coalesced): 13.6 -> 8.1 ms/step.
- layernorm weight/bias grads were three elementwise passes plus two reductions; now one coalesced `ln_bwd_w` pass:
  19 -> 5 ms/step.

tried, no effect:
- adamw is at memory bandwidth already (3.5 GB/step at ~91 GB/s, the same as a plain copy); a vec4 adam kernel changed nothing.
- matmul: interleaving each thread's columns so simd lanes read consecutive shared vec4s (bank conflicts), and a runtime
  k-loop trip count to stop unrolling (instruction cache): both within noise. a tile sweep (9 configs) confirmed
  128x128 / 8x8 / bk 32 as the best. matmuls are ~330 of the 465 ms at ~1.3 TFLOP/s (~25% of fp32 peak); next is
  sharing operands through subgroup shuffles (needs wgpu's subgroup feature enabled) instead of threadgroup memory.
- elementwise kernel: 1-D (coalesced) views skip the per-element integer division (emulated on this GPU), and the
  outermost dim never divides: big tensors 54 -> 75 GB/s, gelu (6 MB) 365 -> 276 us; GPT-2 465 -> 451 ms/step.
  small (~1.6 MB) elementwise ops are dominated by a ~30-50 us fixed cost per launch: fewer launches is the lever.
- fused attention (branch `wip-fused-attention`, PrivateUse1 "overrideable" SDPA + REGISTER_PRIVATEUSE1_DISPATCH of
  _fused_sdp_choice_stub): correct to 1e-6 but 1.1 + 2.3 + 3.3 ms/layer vs 4.8 for the decomposed math path. Per-key
  subgroup-shuffle version was worse; 32x32 shared tiles + padding + interleaved accumulators got the forward from
  1.8 to 1.1 ms. Expected cost is well under 1 ms/layer, so something pathological remains (occupancy at 20-32 KB of
  shared per workgroup? scratch arrays?). Not on main.
- subgroups: naga wants no `enable subgroups;` and 1-D workgroups for subgroup_invocation_id (cubecl does the same);
  subgroupShuffle in a matmul inner loop is 2x slower than shared memory here, constant-lane broadcast +8%.
