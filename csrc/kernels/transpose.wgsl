// Batched 2-D transpose into a contiguous output: dst[b][r][c] = src[so + b*sb + r + c*sc] (the source's r axis is
// contiguous, the destination's c axis is). The generic strided copy reads or writes uncoalesced here (17-44 GB/s);
// a 32x32 tile goes through padded workgroup memory so both sides coalesce. Workgroup 32 x 8, grid (C/32, R/32, B).
struct P { R: u32, C: u32, so: u32, sb: u32, sc: u32, dof: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
var<workgroup> tile: array<f32, 1056>;  // 32 x 33
@compute @workgroup_size(32, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let r0 = wg.y * 32u; let c0 = wg.x * 32u; let b = wg.z;
  let sbase = p.so + b * p.sb;
  for (var j = 0u; j < 32u; j += 8u) {  // read: lanes walk the contiguous r axis
    let r = r0 + lid.x; let c = c0 + lid.y + j;
    if (r < p.R && c < p.C) { tile[(lid.y + j) * 33u + lid.x] = src[sbase + r + c * p.sc]; }
  }
  workgroupBarrier();
  let dbase = p.dof + b * p.R * p.C;
  for (var j = 0u; j < 32u; j += 8u) {  // write: lanes walk the contiguous c axis
    let r = r0 + lid.y + j; let c = c0 + lid.x;
    if (r < p.R && c < p.C) { dst[dbase + r * p.C + c] = tile[lid.x * 33u + lid.y + j]; }
  }
}
