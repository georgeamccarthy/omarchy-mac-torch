# Matrix-unit GEMM (cooperative matrices)

Apple GPUs have a matrix instruction (`simd_matrix_fmadd32`: an 8x8x8 multiply-add across a 32-lane SIMD group),
the hardware Metal's `simdgroup_matrix` and MLX use. Plain fp32 FMAs on M1 are capped at about 2.2 TFLOP/s by
register-file bandwidth (measured; see metal-benchmarks), the matrix instruction reaches about 4.6 TFLOP/s on an M1 Pro
(register-resident microbenchmark). `csrc/kernels/mm_coop.comp` uses it for `mm` / `addmm` / `bmm`.

Measured on an M1 Pro (16-core GPU), fp32:

| | GEMM 2048^3 | GPT-2 124M training step |
|---|---|---|
| WGSL GEMM (stock driver) | ~1.3 TFLOP/s | 451 ms |
| mm_coop (+ tuned tiles, transposes, per-op elementwise pipelines) | ~3.4 TFLOP/s | 215 ms |

## What it needs

Stock Mesa (26.3) does not expose cooperative matrices on Apple GPUs, and stock wgpu-native cannot enable them.
`linalg.cpp` uses the kernel only when the device offers both features, so without them everything runs as before.

1. **A Vulkan driver with `VK_KHR_cooperative_matrix` on AGX.** Joshua Warren's Honeykrisp patches
   (github.com/joshuaswarren/mesa-1, branch `jw16/omacom-pr`, on Mesa 26.3; also merged into aurora-silicon/mesa
   `aurora-wip`, which Omarchy packages as `mesa-aurora`). We build only the Vulkan driver and point our process at it,
   leaving the system driver alone. Revert the branch's four precise-math commits (`edf760cb4b1`, `89b12dd84aa`,
   `9994e65d952`, `caf7649e9ce`): correctly rounded division and exact transcendentals cost ~65 ms per GPT-2 step in
   softmax / GELU / LayerNorm and are unrelated to the matrix unit.

       git clone -b jw16/omacom-pr https://github.com/joshuaswarren/mesa-1 mesa-coopmat && cd mesa-coopmat
       git revert --no-edit edf760cb4b1 89b12dd84aa 9994e65d952 caf7649e9ce
       meson setup build --buildtype release -Dplatforms= -Dgallium-drivers= -Dvulkan-drivers=asahi -Dllvm=enabled \
         -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dgles1=disabled -Dgles2=disabled -Dopengl=false \
         -Dvideo-codecs= -Dvulkan-layers= -Dbuild-tests=false
       ninja -C build src/asahi/vulkan/libvulkan_asahi.so
       export VK_ICD_FILENAMES=$PWD/build/src/asahi/vulkan/asahi_devenv_icd.aarch64.json

2. **wgpu-native v29.0.1.1 (the version wgpu-py ships) with `notes/patches/`:**
   - `wgpu-native-v29.0.1.1.patch`: enable wgpu's experimental features (cooperative matrices are one; upstream
     hardcodes them off) and expose the SPIR-V passthrough feature (the kernel is GLSL, compiled at build time).
   - `wgpu-hal-29.0.3-robustness.patch` (vendored as `vendor/wgpu-hal`, wired up by the first patch):
     `WGPU_DISABLE_ROBUSTNESS=1` skips Vulkan robust buffer access, whose bounds clamping is about half the
     instructions of the GEMM's inner loop.

       git clone -b v29.0.1.1 --recurse-submodules https://github.com/gfx-rs/wgpu-native && cd wgpu-native
       mkdir vendor && cp -r ~/.cargo/registry/src/*/wgpu-hal-29.0.3 vendor/wgpu-hal   # after one cargo fetch
       git apply .../notes/patches/wgpu-native-v29.0.1.1.patch
       (cd vendor/wgpu-hal && patch -p1 < .../notes/patches/wgpu-hal-29.0.3-robustness.patch)
       cargo build --release

3. **Build the backend against it** (needs `glslangValidator`, package `glslang`):

       OMT_WGPU_NATIVE=/path/to/wgpu-native/target/release/libwgpu_native.so uv run tools/build_native.py

4. **Run** with `VK_ICD_FILENAMES` as above and `WGPU_DISABLE_ROBUSTNESS=1`. With robustness off, our WGSL kernels are
   also compiled without naga's bounds checks (they guard their own indices, as CUDA and Metal kernels do); with it
   on, the GPT-2 step is 309 ms instead of 273. `OMARCHY_MAC_TORCH_COOP=0` turns the matrix kernel off.

## How the kernel gets its speed

Starting point: omarchy-mlx's `matmul_coopmat.comp` (github.com/joshuaswarren/omarchy-mlx, MIT), ~0.7 TFLOP/s here.

- **Fragment loads by hand.** `coopMatLoad` from shared memory compiles to two scalar loads plus two address adds per
  lane. Lane `l` of an 8x8 fragment holds row `((l>>1)&3) + 4*(l>>4)`, columns `c, c+1` with
  `c = 2*(l&1) + 4*((l>>3)&1)` (the same for A, B and C; measured by loading a known matrix and reading the elements),
  so one 64-bit shared load per lane fills a fragment.
- **A fragments live, B streamed**: per 8-wide k step the TM A fragments stay in registers and each B fragment is used
  for TM multiply-adds, which keeps the register count (and so occupancy) down.
- **Occupancy over prefetch**: register prefetch of the next k tile cost more occupancy than it hid latency.
- **No bounds checks on interior tiles**, addresses computed once per item; vec4 global loads; 8 SIMD groups per
  workgroup (128x64 tiles), 4 for small outputs; split-K for few output tiles.
- What limits it now (~3.4 of 4.6 TFLOP/s): the shared-memory fragment loads ahead of each multiply-add. Mesa's
  AGX backend never uses the shared-memory instructions' immediate index (`agx_emit_local_load`, "TODO: optimize
  address arithmetic"), so every access costs an address add; a first attempt at folding constants into it gave wrong
  results for 64-bit loads, so its scaling is not what applegpu's documentation suggests.

References used: dougallj/applegpu (`simd_matrix_fmadd32` encoding), philipturner/metal-benchmarks (FMA limits,
occupancy), omarchy-mlx (kernel structure), Joshua Warren's Mesa patches (the driver support).
