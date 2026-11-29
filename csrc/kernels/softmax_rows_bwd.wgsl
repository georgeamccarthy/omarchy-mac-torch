// Backward of softmax_rows.wgsl (mode 0: gx = y * (g - sum(g * y)); mode 1, log_softmax: gx = g - exp(y) * sum(g))
// over a last dim of at most 256: 8 rows per workgroup, 32 lanes per row, values kept in registers.
struct S { rows: u32, dim: u32, mode: u32, p0: u32, p1: u32, p2: u32, p3: u32, p4: u32 };
@group(0) @binding(0) var<storage, read> g: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;
@group(0) @binding(3) var<uniform> s: S;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let row = (wg.x + wg.y * nwg.x) * 8u + t / 32u; let lane = t % 32u; let first = t - lane;
  let ok = row < s.rows; let base = row * s.dim;
  var gv: array<f32, 8>; var yv: array<f32, 8>;
  var acc = 0.0;
  for (var j = 0u; j < 8u; j++) {
    let k = lane + 32u * j;
    gv[j] = 0.0; yv[j] = 0.0;
    if (ok && k < s.dim) { gv[j] = g[base + k]; yv[j] = y[base + k]; acc += select(gv[j] * yv[j], gv[j], s.mode == 1u); }
  }
  red[t] = acc;
  workgroupBarrier();
  for (var h = 16u; h > 0u; h = h / 2u) {
    if (lane < h) { red[t] += red[t + h]; }
    workgroupBarrier();
  }
  let tot = red[first];
  for (var j = 0u; j < 8u; j++) {
    let k = lane + 32u * j;
    if (ok && k < s.dim) { o[base + k] = select(yv[j] * (gv[j] - tot), gv[j] - exp(yv[j]) * tot, s.mode == 1u); }
  }
}
