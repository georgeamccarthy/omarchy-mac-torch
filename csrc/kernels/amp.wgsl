// GradScaler support. mode 0 (_amp_foreach_non_finite_check_and_unscale_, per gradient): g *= inv_scale, and
// found_inf = 1 if any scaled value is inf/NaN. mode 1 (_amp_update_scale_, one thread): grow the scale after
// `interval` clean steps, back off (and reset the tracker) after an overflow, exactly as PyTorch's CUDA kernel.
struct S { n: u32, go: u32, io: u32, fo: u32, mode: u32, so: u32, to: u32, interval: u32, growth: f32, backoff: f32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read_write> g: array<f32>;       // mode 0: gradient; mode 1: scale
@group(0) @binding(1) var<storage, read> inv: array<f32>;           // mode 0: inv_scale
@group(0) @binding(2) var<storage, read_write> found: array<f32>;   // found_inf (float32, 1 element)
@group(0) @binding(3) var<storage, read_write> tracker: array<i32>; // mode 1: growth tracker (int32)
@group(0) @binding(4) var<uniform> s: S;
fn finite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u; }
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.x + gid.y * nwg.x * 256u;
  if (s.mode == 1u) {
    if (i != 0u) { return; }
    if (found[s.fo] != 0.0) {
      g[s.so] = g[s.so] * s.backoff;
      tracker[s.to] = 0;
    } else {
      let ok = tracker[s.to] + 1;
      if (ok == i32(s.interval)) {
        let ns = g[s.so] * s.growth;
        if (finite(ns)) { g[s.so] = ns; }
        tracker[s.to] = 0;
      } else {
        tracker[s.to] = ok;
      }
    }
    return;
  }
  if (i >= s.n) { return; }
  let v = g[s.go + i] * inv[s.io];
  if (!finite(v)) { found[s.fo] = 1.0; }
  g[s.go + i] = v;
}
