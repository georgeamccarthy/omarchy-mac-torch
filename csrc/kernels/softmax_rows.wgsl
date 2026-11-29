// softmax (mode 0) / log_softmax (mode 1) over the last dim when it is at most 256 long (attention scores): 8 rows per
// 256-thread workgroup, 32 lanes per row, each lane keeping its <= 8 values in registers (x is read once), and 5-step
// reductions within the 32 lanes. softmax.wgsl spends a whole workgroup and two 8-step trees on such a row.
struct S { rows: u32, dim: u32, mode: u32, xo: u32, p0: u32, p1: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> o: array<f32>;
@group(0) @binding(2) var<uniform> s: S;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let row = (wg.x + wg.y * nwg.x) * 8u + t / 32u; let lane = t % 32u; let first = t - lane;
  let ok = row < s.rows; let base = row * s.dim;
  var v: array<f32, 8>;
  var m = -3.402823e+38;
  for (var j = 0u; j < 8u; j++) {
    let k = lane + 32u * j;
    v[j] = -3.402823e+38;
    if (ok && k < s.dim) { v[j] = x[s.xo + base + k]; m = max(m, v[j]); }
  }
  red[t] = m;
  workgroupBarrier();
  for (var h = 16u; h > 0u; h = h / 2u) {
    if (lane < h) { red[t] = max(red[t], red[t + h]); }
    workgroupBarrier();
  }
  let mx = red[first];
  workgroupBarrier();
  var sum = 0.0;
  for (var j = 0u; j < 8u; j++) { if (ok && lane + 32u * j < s.dim) { sum += exp(v[j] - mx); } }
  red[t] = sum;
  workgroupBarrier();
  for (var h = 16u; h > 0u; h = h / 2u) {
    if (lane < h) { red[t] += red[t + h]; }
    workgroupBarrier();
  }
  let lse = log(red[first]) + mx;
  for (var j = 0u; j < 8u; j++) {
    let k = lane + 32u * j;
    if (ok && k < s.dim) { let lp = v[j] - lse; o[base + k] = select(exp(lp), lp, s.mode == 1u); }
  }
}
