// cat / stack (any dim, any dtype: strided copies into slices of the output), row gathers along dim 0.
#include "omt.h"

#include <ATen/WrapDimUtils.h>

namespace omt {

static Tensor cat_(const at::ITensorListRef& list, int64_t dim) {
  std::vector<Tensor> ts;
  for (const Tensor& t : list) ts.push_back(t);
  NEED(!ts.empty(), "empty cat");
  // legacy behaviour: 1-D empty tensors are skipped
  std::vector<Tensor> parts;
  for (auto& t : ts) if (!(t.dim() == 1 && t.numel() == 0)) parts.push_back(t);
  if (parts.empty()) return empty_dev({0}, ts[0].scalar_type());
  const Tensor& ref = parts[0];
  for (auto& t : parts) NEED(is_dev(t) && t.scalar_type() == ref.scalar_type() && t.dim() == ref.dim(), "cat of mixed dtypes or devices");
  dim = at::maybe_wrap_dim(dim, ref.dim());
  std::vector<int64_t> shape = ref.sizes().vec();
  shape[dim] = 0;
  for (auto& t : parts) shape[dim] += t.size(dim);
  Tensor out = empty_dev(shape, ref.scalar_type());
  int64_t off = 0;
  for (auto& t : parts) {
    copy_dev(t, out.narrow(dim, off, t.size(dim)));
    off += t.size(dim);
  }
  return out;
}

static Tensor stack_(at::TensorList list, int64_t dim) {
  NEED(!list.empty(), "empty stack");
  dim = at::maybe_wrap_dim(dim, list[0].dim() + 1);
  std::vector<Tensor> ts;
  for (auto& t : list) ts.push_back(t.unsqueeze(dim));
  return cat_(ts, dim);
}

static Tensor gather0(const Tensor& x_, const Tensor& idx_) {
  NEED(is_dev(x_) && (x_.element_size() == 4 || x_.element_size() == 8) && x_.dim() >= 1, "row gather of a 4/8-byte dtype");
  NEED(idx_.scalar_type() == at::kLong || idx_.scalar_type() == at::kInt, "integer index");
  Tensor x = contig(x_);
  Tensor idx = is_dev(idx_) ? contig(idx_) : to_dev(idx_.contiguous());
  int64_t n = idx.numel(), wpe = x.element_size() / 4;
  int64_t row = (x.size(0) ? x.numel() / x.size(0) : 0) * wpe;
  std::vector<int64_t> shape = idx.sizes().vec();
  for (int i = 1; i < x.dim(); i++) shape.push_back(x.size(i));
  Tensor out = empty_dev(shape, x.scalar_type());
  if (!n || !row) return out;
  uint32_t iw = idx.scalar_type() == at::kLong ? 2 : 1;
  Buf* ub = uniform({u(n), u(row), u(off_bytes(x) / 4), u(idx.storage_offset()), iw, u(x.size(0)), 0, 0});
  uint32_t gx, gy;
  grid(n * row, 256, gx, gy);
  launch("gather0", {bind(x), bind(idx), bind(out), bind_buf(ub)}, gx, gy);
  return out;
}

// Advanced indexing with integer index tensors on any dims (x[:, [-1], :], x[rows, cols], ...). The indexed dims are
// moved to the front and flattened, a flat row index is computed on the GPU (flat_index), and gather0 copies the rows.
// Result layout follows PyTorch: the broadcast index shape replaces the indexed dims in place when they are adjacent,
// and goes first otherwise.
static Tensor index_(const Tensor& x, const c10::List<std::optional<Tensor>>& indices) {
  NEED(is_dev(x) && (x.element_size() == 4 || x.element_size() == 8), "indexing a 4/8-byte dtype");
  std::vector<int64_t> dims;
  std::vector<Tensor> idx;
  for (size_t d = 0; d < indices.size(); d++) {
    std::optional<Tensor> t = indices[d];
    if (!t || !t->defined()) continue;
    NEED(t->scalar_type() == at::kLong || t->scalar_type() == at::kInt, "integer index tensors (bool masks go to the CPU)");
    dims.push_back((int64_t)d);
    idx.push_back(*t);
  }
  NEED(!idx.empty() && idx.size() <= 4 && (int64_t)indices.size() <= x.dim(), "1 to 4 index tensors");
  if (idx.size() == 1 && dims[0] == 0) return gather0(x, idx[0]);
  bool adjacent = true;
  for (size_t j = 1; j < dims.size(); j++) adjacent = adjacent && dims[j] == dims[j - 1] + 1;
  // broadcast the index tensors to one shape
  std::vector<int64_t> bshape = idx[0].sizes().vec();
  for (size_t j = 1; j < idx.size(); j++) bshape = at::infer_size(bshape, idx[j].sizes());
  int64_t n = 1;
  for (auto v : bshape) n *= v;
  // x with the indexed dims first, flattened into one
  std::vector<int64_t> perm(dims.begin(), dims.end()), rest;
  for (int64_t d = 0; d < x.dim(); d++) if (std::find(dims.begin(), dims.end(), d) == dims.end()) { perm.push_back(d); rest.push_back(x.size(d)); }
  Tensor xp = contig(x.permute(perm));
  int64_t rows = 1;
  for (auto d : dims) { NEED(x.size(d) > 0, "indexing an empty dim"); rows *= x.size(d); }
  NEED(rows < (int64_t)1 << 31, "index range");
  std::vector<int64_t> flat_shape{rows};
  flat_shape.insert(flat_shape.end(), rest.begin(), rest.end());
  Tensor flat;
  if (idx.size() == 1) {
    flat = idx[0].reshape(bshape);
  } else {
    flat = empty_dev(bshape, at::kInt);
    std::vector<uint32_t> w{u(n), u(idx.size()), 0, 0};
    uint32_t size[4] = {1, 1, 1, 1}, mult[4] = {0, 0, 0, 0}, iw[4] = {1, 1, 1, 1}, off[4] = {0, 0, 0, 0};
    std::vector<Tensor> keep;
    std::vector<Binding> bnd;
    int64_t m = 1;
    for (int j = (int)idx.size() - 1; j >= 0; j--) { mult[j] = u(m); m *= x.size(dims[j]); }
    for (size_t j = 0; j < 4; j++) {
      if (j < idx.size()) {
        Tensor t = is_dev(idx[j]) ? idx[j] : to_dev(idx[j].contiguous());
        t = contig(t.expand(bshape));
        keep.push_back(t);
        size[j] = u(x.size(dims[j]));
        iw[j] = t.scalar_type() == at::kLong ? 2 : 1;
        off[j] = u(t.storage_offset());
        bnd.push_back(bind(t));
      } else {
        bnd.push_back(bind_buf(dummy_buf()));
      }
    }
    for (auto* a : {size, mult, iw, off}) for (int j = 0; j < 4; j++) w.push_back(a[j]);
    bnd.push_back(bind(flat));
    bnd.push_back(bind_buf(uniform(w)));
    uint32_t gx, gy;
    grid(n, 256, gx, gy);
    if (n) launch("flat_index", bnd, gx, gy);
  }
  Tensor out = gather0(xp.view(flat_shape), flat);  // bshape + rest
  if (!adjacent || dims[0] == 0) return out;
  // move the index dims to where the first indexed dim was
  int64_t nb = (int64_t)bshape.size(), first = dims[0];
  std::vector<int64_t> op;
  for (int64_t i = 0; i < first; i++) op.push_back(nb + i);
  for (int64_t i = 0; i < nb; i++) op.push_back(i);
  for (int64_t i = first; i < (int64_t)rest.size(); i++) op.push_back(nb + i);
  return contig(out.permute(op));
}
static Tensor index_select_(const Tensor& x, int64_t dim, const Tensor& idx) {
  NEED(at::maybe_wrap_dim(dim, std::max<int64_t>(x.dim(), 1)) == 0 && idx.dim() <= 1, "index_select along dim 0");
  return gather0(x, idx);
}


// embedding backward: scatter-add of the gradient rows into a zeroed (num_weights, d) table
static Tensor embedding_backward_(const Tensor& g_, const Tensor& idx_, int64_t num_weights, int64_t padding_idx, bool scale) {
  NEED(!scale && f32(g_) && is_dev(idx_) && idx_.scalar_type() == at::kLong, "float32 grads, int64 indices, no scale_grad_by_freq");
  Tensor g = contig(g_), idx = contig(idx_);
  int64_t d = g.size(-1), n = idx.numel();
  NEED(g.numel() == n * d, "gradient shape");
  Tensor out = empty_dev({num_weights, d}, at::kFloat);
  fill_dev(out, 0.f);
  if (!n || !d) return out;
  // Many rows onto a small table (a character vocabulary over a long sequence): scatter_add_rows' global atomics
  // would all contend on a few addresses, so sum per workgroup in workgroup memory first and add each partial table
  // once. Tiles of `tc` columns keep num_weights * tc within the kernel's 4096-float table.
  constexpr int64_t kTable = 4096;
  if (num_weights <= kTable && n >= 64 * num_weights) {
    int64_t max_tc = std::min<int64_t>(d, kTable / num_weights);
    int64_t tiles = (d + max_tc - 1) / max_tc, tc = (d + tiles - 1) / tiles;
    int64_t chunks = std::min<int64_t>(std::max<int64_t>((n * tc + 256 * 512 - 1) / (256 * 512), 1), 65535);
    int64_t rows = (n + chunks - 1) / chunks;
    chunks = (n + rows - 1) / rows;
    Buf* ub = uniform({u(n), u(d), (uint32_t)(int32_t)padding_idx, u(g.storage_offset()), u(idx.storage_offset()),
                       u(num_weights), u(tc), u(rows)});
    launch("scatter_add_rows_smem", {bind(g), bind(idx), bind(out), bind_buf(ub)}, u(chunks), u(tiles));
    return out;
  }
  Buf* ub = uniform({u(n), u(d), (uint32_t)(int32_t)padding_idx, u(g.storage_offset()), u(idx.storage_offset()), u(num_weights), 0, 0});
  uint32_t gx, gy;
  grid(n * d, 256, gx, gy);
  launch("scatter_add_rows", {bind(g), bind(idx), bind(out), bind_buf(ub)}, gx, gy);
  return out;
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  OMT_IMPL(m, cat, cat_);
  OMT_IMPL(m, stack, stack_);
  OMT_IMPL(m, index_Tensor, index_);
  OMT_IMPL(m, index_select, index_select_);
  OMT_IMPL(m, embedding_dense_backward, embedding_backward_);
}

}  // namespace omt
