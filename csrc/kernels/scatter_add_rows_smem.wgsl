// embedding backward when many rows land on a small table (a character vocabulary over a long sequence):
// out[idx[r], :] += g[r, :]. scatter_add_rows does every add with a compare-and-swap on global memory, and with a
// few dozen table rows thousands of threads retry on the same addresses. Here each workgroup sums a chunk of `rows`
// gradient rows, for a tile of `tc` columns, into a private copy of the table in workgroup memory, then adds that
// copy to `o` once. Grid: x = row chunk, y = column tile. Requires nw * tc <= 4096. Summation order is not
// deterministic (float adds by compare-and-swap on the bit pattern; WGSL has no float atomics).
struct S { n: u32, d: u32, pad: i32, go: u32, io: u32, nw: u32, tc: u32, rows: u32 };
@group(0) @binding(0) var<storage, read> g: array<f32>;
@group(0) @binding(1) var<storage, read> idx: array<i32>;
@group(0) @binding(2) var<storage, read_write> o: array<atomic<u32>>;
@group(0) @binding(3) var<uniform> s: S;
var<workgroup> acc: array<atomic<u32>, 4096>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c0 = wid.y * s.tc;
  let tcw = min(s.tc, s.d - c0);
  let r0 = wid.x * s.rows;
  let r1 = min(r0 + s.rows, s.n);
  let cells = s.nw * tcw;
  for (var j = lid; j < cells; j += 256u) { atomicStore(&acc[j], 0u); }
  workgroupBarrier();

  let total = select(0u, (r1 - r0) * tcw, r1 > r0);
  for (var e = lid; e < total; e += 256u) {
    let r = r0 + e / tcw;
    let c = e % tcw;
    let k = idx[2u * (s.io + r)];
    if (k == s.pad || k < 0 || u32(k) >= s.nw) { continue; }
    let v = g[s.go + r * s.d + c0 + c];
    let a = u32(k) * tcw + c;
    var old = atomicLoad(&acc[a]);
    loop {
      let x = atomicCompareExchangeWeak(&acc[a], old, bitcast<u32>(bitcast<f32>(old) + v));
      if (x.exchanged) { break; }
      old = x.old_value;
    }
  }
  workgroupBarrier();

  for (var j = lid; j < cells; j += 256u) {
    let v = bitcast<f32>(atomicLoad(&acc[j]));
    if (v == 0.0) { continue; }
    let a = (j / tcw) * s.d + c0 + j % tcw;
    var old = atomicLoad(&o[a]);
    loop {
      let x = atomicCompareExchangeWeak(&o[a], old, bitcast<u32>(bitcast<f32>(old) + v));
      if (x.exchanged) { break; }
      old = x.old_value;
    }
  }
}
