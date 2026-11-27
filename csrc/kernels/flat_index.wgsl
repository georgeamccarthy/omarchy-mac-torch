// Advanced indexing helper: flat[i] = sum_j wrap(idx_j[i], size_j) * mult_j for up to 4 broadcast (contiguous, same
// shape) integer index tensors; int64 indices are read through their low word. The result indexes rows of the
// tensor viewed with the indexed dims flattened first, and feeds gather0.
struct S { n: u32, k: u32, p0: u32, p1: u32,
           size: vec4<u32>, mult: vec4<u32>, iw: vec4<u32>, off: vec4<u32> };
@group(0) @binding(0) var<storage, read> i0: array<i32>;
@group(0) @binding(1) var<storage, read> i1: array<i32>;
@group(0) @binding(2) var<storage, read> i2: array<i32>;
@group(0) @binding(3) var<storage, read> i3: array<i32>;
@group(0) @binding(4) var<storage, read_write> o: array<i32>;
@group(0) @binding(5) var<uniform> s: S;
fn wrap(v: i32, n: u32) -> u32 { return u32(select(v, v + i32(n), v < 0)); }
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.x + gid.y * nwg.x * 256u;
  if (i >= s.n) { return; }
  var f = wrap(i0[(s.off.x + i) * s.iw.x], s.size.x) * s.mult.x;
  if (s.k > 1u) { f += wrap(i1[(s.off.y + i) * s.iw.y], s.size.y) * s.mult.y; }
  if (s.k > 2u) { f += wrap(i2[(s.off.z + i) * s.iw.z], s.size.z) * s.mult.z; }
  if (s.k > 3u) { f += wrap(i3[(s.off.w + i) * s.iw.w], s.size.w) * s.mult.w; }
  o[i] = i32(f);
}
