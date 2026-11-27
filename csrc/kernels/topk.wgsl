// topk over the last dim of a contiguous float32 (R, N) tensor, k <= 1024, one workgroup per row:
//  1. radix select (4 passes of 8 bits) finds T, the k-th largest sortable key, and how many keys equal to T to take;
//  2. every key > T is kept, plus the lowest-indexed keys == T (chunked prefix sum, so ties are deterministic);
//  3. bitonic sort of the k winners by (key descending, index ascending), so equal values keep index order.
// Keys order floats as torch.topk does: NaN above +inf; largest = 0 negates the order (smallest first, NaN last).
struct S { R: u32, N: u32, k: u32, kp: u32, xo: u32, largest: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read> x: array<u32>;
@group(0) @binding(1) var<storage, read_write> vals: array<u32>;
@group(0) @binding(2) var<storage, read_write> inds: array<u32>;
@group(0) @binding(3) var<uniform> s: S;
var<workgroup> hist: array<atomic<u32>, 256>;
var<workgroup> skey: array<u32, 1024>;
var<workgroup> sidx: array<u32, 1024>;
var<workgroup> cnt: array<u32, 256>;
var<workgroup> prefix: u32;
var<workgroup> pmask: u32;
var<workgroup> need: u32;
var<workgroup> ngt: atomic<u32>;
fn keyof(b_in: u32) -> u32 {
  let b = select(b_in, 0u, b_in == 0x80000000u);                      // -0.0 ties with +0.0, as on the CPU
  var k: u32;
  if ((b & 0x7fffffffu) > 0x7f800000u) { k = 0xffffffffu; }          // NaN: largest
  else if ((b & 0x80000000u) != 0u) { k = ~b; }                       // negative: flip all bits
  else { k = b | 0x80000000u; }                                        // positive: set the sign bit
  return select(~k, k, s.largest == 1u);
}
fn before(ka: u32, ia: u32, kb: u32, ib: u32) -> bool { return ka > kb || (ka == kb && ia < ib); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let row = wg.x + wg.y * nwg.x;
  if (row >= s.R) { return; }
  let base = s.xo + row * s.N;
  if (t == 0u) { prefix = 0u; pmask = 0u; need = s.k; atomicStore(&ngt, 0u); }
  workgroupBarrier();
  // 1. radix select, most significant byte first
  for (var rp = 0u; rp < 4u; rp++) {
    let shift = 24u - 8u * rp;
    atomicStore(&hist[t], 0u);
    workgroupBarrier();
    let pf = prefix; let pm = pmask;
    for (var j = t; j < s.N; j += 256u) {
      let key = keyof(x[base + j]);
      if ((key & pm) == pf) { atomicAdd(&hist[(key >> shift) & 255u], 1u); }
    }
    workgroupBarrier();
    if (t == 0u) {
      var above = 0u;
      var b = 255i;
      loop {
        let h = atomicLoad(&hist[u32(b)]);
        if (above + h >= need || b == 0) { break; }
        above += h;
        b -= 1;
      }
      need -= above;
      prefix = prefix | (u32(b) << shift);
      pmask = pmask | (255u << shift);
    }
    workgroupBarrier();
  }
  let T = prefix; let take_eq = need; let ngt_total = s.k - need;
  // 2. collect: keys > T in any order; keys == T in index order (chunk counts, then a prefix sum)
  let chunk = (s.N + 255u) / 256u;
  let lo = t * chunk; let hi = min(s.N, lo + chunk);
  var eq = 0u;
  for (var j = lo; j < hi; j++) {
    let key = keyof(x[base + j]);
    if (key > T) { let slot = atomicAdd(&ngt, 1u); skey[slot] = key; sidx[slot] = j; }
    else if (key == T) { eq += 1u; }
  }
  cnt[t] = eq;
  workgroupBarrier();
  if (t == 0u) {
    var run = 0u;
    for (var i = 0u; i < 256u; i++) { let c = cnt[i]; cnt[i] = run; run += c; }
  }
  workgroupBarrier();
  var pos = cnt[t];
  for (var j = lo; j < hi && pos < take_eq; j++) {
    if (keyof(x[base + j]) == T) { skey[ngt_total + pos] = T; sidx[ngt_total + pos] = j; pos += 1u; }
  }
  for (var i = s.k + t; i < s.kp; i += 256u) { skey[i] = 0u; sidx[i] = 0xffffffffu; }  // padding sorts last
  workgroupBarrier();
  // 3. bitonic sort of kp (a power of two) entries
  for (var size = 2u; size <= s.kp; size = size * 2u) {
    for (var stride = size / 2u; stride > 0u; stride = stride / 2u) {
      for (var p = t; p < s.kp / 2u; p += 256u) {
        let i = 2u * stride * (p / stride) + (p % stride);
        let j = i + stride;
        let up = (i & size) == 0u;
        let a_first = before(skey[i], sidx[i], skey[j], sidx[j]);
        if (a_first != up) {
          let tk = skey[i]; skey[i] = skey[j]; skey[j] = tk;
          let ti = sidx[i]; sidx[i] = sidx[j]; sidx[j] = ti;
        }
      }
      workgroupBarrier();
    }
  }
  for (var i = t; i < s.k; i += 256u) {
    let j = sidx[i];
    vals[row * s.k + i] = x[base + j];
    inds[2u * (row * s.k + i)] = j;
    inds[2u * (row * s.k + i) + 1u] = 0u;
  }
}
