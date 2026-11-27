// torch.multinomial over the rows of a contiguous float32 (R, N) tensor of non-negative weights, one workgroup per
// row. Each of the S samples turns a uniform draw u (from the device generator) into tgt = u * total and finds
// the category whose cumulative-weight interval contains it: per-thread chunk sums, a prefix sum over chunks, then a
// scan inside the one chunk that holds the tgt. Zero-weight categories are never picked (rounding at an edge
// picks the chunk's last non-zero category). Without replacement (rep = 0), picked categories count as weight 0 for
// the following samples.
struct S { R: u32, N: u32, S: u32, rep: u32, xo: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read> rnd: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<u32>;
@group(0) @binding(3) var<uniform> s: S;
var<workgroup> part: array<f32, 256>;
var<workgroup> excl: array<f32, 256>;
var<workgroup> total: f32;
var<workgroup> chosen: array<u32, 64>;
fn weight(row_base: u32, j: u32, taken: u32) -> f32 {
  var p = w[row_base + j];
  for (var q = 0u; q < taken; q++) { if (chosen[q] == j) { p = 0.0; } }
  return p;
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let row = wg.x + wg.y * nwg.x;
  if (row >= s.R) { return; }
  let base = s.xo + row * s.N;
  let chunk = (s.N + 255u) / 256u;
  let lo = t * chunk; let hi = min(s.N, lo + chunk);
  for (var smp = 0u; smp < s.S; smp++) {
    let taken = select(0u, smp, s.rep == 0u);
    if (smp == 0u || s.rep == 0u) {  // chunk sums (recomputed when picks change the weights)
      var c = 0.0;
      for (var j = lo; j < hi; j++) { c += weight(base, j, taken); }
      part[t] = c;
      workgroupBarrier();
      if (t == 0u) {
        var run = 0.0;
        for (var i = 0u; i < 256u; i++) { excl[i] = run; run += part[i]; }
        total = run;
      }
      workgroupBarrier();
    }
    let tgt = rnd[row * s.S + smp] * total;
    // chunk intervals [excl[t], excl[t] + part[t]) tile [0, total) exactly: the bounds are recomputed with the same
    // float additions as the prefix sum. If rounding puts the tgt at or past the total, the last thread with a
    // non-zero chunk takes it.
    let start = excl[t];
    let next = select(start + part[t], total, t == 255u);
    var owner = part[t] > 0.0 && tgt >= start && tgt < next;
    if (part[t] > 0.0 && tgt >= total) {
      owner = true;
      for (var q = t + 1u; q < 256u; q++) { if (part[q] > 0.0) { owner = false; } }
    }
    if (owner) {
      var c = start; var pick = 0xffffffffu; var last = 0u;
      for (var j = lo; j < hi; j++) {
        let p = weight(base, j, taken);
        if (p > 0.0) {
          last = j;
          c += p;
          if (tgt < c) { pick = j; break; }
        }
      }
      if (pick == 0xffffffffu) { pick = last; }
      o[2u * (row * s.S + smp)] = pick;
      o[2u * (row * s.S + smp) + 1u] = 0u;
      if (smp < 64u) { chosen[smp] = pick; }
    }
    workgroupBarrier();
  }
}
