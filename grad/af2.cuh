// AlphaFold 2's Evoformer block for training: forward with saves, backward to the inputs and to every parameter.
// af3-any-model's EvoformerIteration (alphafold3/af2/model/modules.py) - the multimer graph every AF2 checkpoint
// runs on - with the main stack's column attention or the extra-MSA stack's global column attention, and the outer
// product mean before the MSA track (multimer) or after it (a converted monomer). Fused triangle multiplication
// projections, as both regimes use.
//
// Held to grad/oracle_af2_block.py (jax.vjp in float64) by grad/test_af2_block.cu.
#pragma once
#include <functional>
#include <type_traits>
#include <map>
#include "pair.cuh"

namespace grad {
namespace af2 {

// ---------------------------------------------------------------- global column attention (the extra stack)
// per batch b (a residue column) over S rows: qa = masked mean of x; q = qa Wq D^-1/2 [H, D]; k = x Wk, v = x Wv
// [S, D] (one head's worth, shared); w = softmax_s(q k^T + mask); wa = w v [H, D]; out = (wa * sigmoid(x Wg + bg))
// Wo + bo.
struct GlobalAttention {
  Param wq, wk, wv, wg, bg, wo, bo;
  int C = 64, H = 8, D = 8;
};
struct GaSave { const real* x; real *k, *v, *g, *w, *wa, *q; int B, S; };
// one block a column b; S rows, H heads of D (D <= 32, H D <= 256)
__global__ void gaFwdK(const real* __restrict__ x, const real* __restrict__ mask, const real* __restrict__ wq,
                       const real* __restrict__ k, const real* __restrict__ v, real* __restrict__ q,
                       real* __restrict__ w, real* __restrict__ wa, int B, int S, int C, int H, int D) {
  int b = blockIdx.x;
  extern __shared__ real sh[];
  real* qa = sh;               // [C]
  real* qs = sh + C;           // [H D]
  const real* xb = x + (size_t)b * S * C;
  const real* mb = mask + (size_t)b * S;
  real msum = 0;
  for (int s = 0; s < S; ++s) msum += mb[s];
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    real a = 0;
    for (int s = 0; s < S; ++s) a += mb[s] * xb[(size_t)s * C + c];
    qa[c] = a / (msum + 1e-10f);
  }
  __syncthreads();
  real scale = rsqrt((real)D);
  for (int t = threadIdx.x; t < H * D; t += blockDim.x) {
    real a = 0;
    for (int c = 0; c < C; ++c) a += qa[c] * wq[(size_t)c * H * D + t];
    qs[t] = a * scale;
    q[(size_t)b * H * D + t] = a * scale;
  }
  __syncthreads();
  // logits and softmax: one warp a head
  int warp = threadIdx.x / 32, lane = threadIdx.x & 31, warps = blockDim.x / 32;
  for (int h = warp; h < H; h += warps) {
    real* wr = w + ((size_t)b * H + h) * S;
    real mx = -INFINITY;
    for (int s = lane; s < S; s += 32) {
      real a = 0;
      for (int d = 0; d < D; ++d) a += qs[h * D + d] * k[((size_t)b * S + s) * D + d];
      a += 1e9f * (mb[s] - 1.f);
      wr[s] = a; mx = fmax(mx, a);
    }
    for (int o = 16; o; o >>= 1) mx = fmax(mx, __shfl_xor_sync(~0u, mx, o));
    real sum = 0;
    for (int s = lane; s < S; s += 32) { real e = exp(wr[s] - mx); wr[s] = e; sum += e; }
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    for (int s = lane; s < S; s += 32) wr[s] /= sum;
    __syncwarp();
    for (int d = 0; d < D; ++d) {
      real a = 0;
      for (int s = lane; s < S; s += 32) a += wr[s] * v[((size_t)b * S + s) * D + d];
      for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(~0u, a, o);
      if (lane == 0) wa[((size_t)b * H + h) * D + d] = a;
    }
  }
}
// y[b, s, (h d)] = wa[b, (h d)] * g[b, s, (h d)]
__global__ void gaMixK(const real* wa, const real* g, real* y, int B, int S, int HD) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)B * S * HD) return;
  int hd = t % HD; size_t bs = t / HD; int b = (int)(bs / S);
  y[t] = wa[(size_t)b * HD + hd] * g[t];
}
// dwa[b, hd] = sum_s dy[b, s, hd] g[b, s, hd] ; dgp = dy wa g (1 - g)
__global__ void gaMixBwdK(const real* dy, const real* wa, const real* g, real* dwa, real* dgp, int B, int S,
                          int HD) {
  int b = blockIdx.x;
  for (int hd = threadIdx.x; hd < HD; hd += blockDim.x) {
    real a = 0, w = wa[(size_t)b * HD + hd];
    for (int s = 0; s < S; ++s) {
      size_t t = ((size_t)b * S + s) * HD + hd;
      real gv = g[t];
      a += dy[t] * gv;
      dgp[t] = dy[t] * w * gv * (1.f - gv);
    }
    dwa[(size_t)b * HD + hd] = a;
  }
}
// the softmax/attention backward for one column: dwa [H, D] -> dq [H D] (scaled q), dk, dv [S, D]
__global__ void gaBwdK(const real* __restrict__ mask, const real* __restrict__ q, const real* __restrict__ k,
                       const real* __restrict__ v, const real* __restrict__ w, const real* __restrict__ dwa,
                       real* __restrict__ dq, real* __restrict__ dk, real* __restrict__ dv, int B, int S, int H,
                       int D, real* __restrict__ dsAll) {
  int b = blockIdx.x;
  // ds [H][S] a column, in global memory: in shared it was H S reals, past a launch's 48 KB at AF2's 5,120 extra rows
  // (float32) and at 1,000 (float64) - the launch then failed and the gradient was whatever the buffers held
  real* ds = dsAll + (size_t)b * H * S;
  for (int t = threadIdx.x; t < H * S; t += blockDim.x) {
    int h = t / S, s = t % S;
    real dp = 0;
    for (int d = 0; d < D; ++d) dp += dwa[((size_t)b * H + h) * D + d] * v[((size_t)b * S + s) * D + d];
    ds[t] = dp;                       // dP
  }
  __syncthreads();
  int warp = threadIdx.x / 32, lane = threadIdx.x & 31, warps = blockDim.x / 32;
  for (int h = warp; h < H; h += warps) {
    const real* wr = w + ((size_t)b * H + h) * S;
    real a = 0;
    for (int s = lane; s < S; s += 32) a += ds[h * S + s] * wr[s];
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(~0u, a, o);
    for (int s = lane; s < S; s += 32) ds[h * S + s] = wr[s] * (ds[h * S + s] - a);
  }
  __syncthreads();
  for (int t = threadIdx.x; t < H * D; t += blockDim.x) {
    int h = t / D, d = t % D;
    real a = 0;
    for (int s = 0; s < S; ++s) a += ds[h * S + s] * k[((size_t)b * S + s) * D + d];
    dq[(size_t)b * H * D + t] = a;
  }
  for (int t = threadIdx.x; t < S * D; t += blockDim.x) {
    int s = t / D, d = t % D;
    real ak = 0, av = 0;
    for (int h = 0; h < H; ++h) {
      ak += ds[h * S + s] * q[((size_t)b * H + h) * D + d];
      av += w[((size_t)b * H + h) * S + s] * dwa[((size_t)b * H + h) * D + d];
    }
    dk[((size_t)b * S + s) * D + d] = ak;
    dv[((size_t)b * S + s) * D + d] = av;
  }
}
// dx[b, s, c] += mask[b, s] / (msum + eps) * dqa[b, c]
// msum[b] = sum_s mask[b, s] (a warp a row)
__global__ void maskSumK(const real* mask, real* msum, int B, int S) {
  int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (b >= B) return;
  real m = 0;
  for (int s = lane; s < S; s += 32) m += mask[(size_t)b * S + s];
  for (int o = 16; o; o >>= 1) m += __shfl_xor_sync(~0u, m, o);
  if (!lane) msum[b] = m;
}
// (the mask sum once a column: summed per element it was an S-long loop for every one of B S C elements, 4.4 ms
// of an extra-MSA block's 34)
__global__ void gaMeanBwdK(const real* mask, const real* msum, const real* dqa, real* dx, int B, int S, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)B * S * C) return;
  int c = t % C; size_t bs = t / C; int b = (int)(bs / S);
  dx[t] += mask[bs] / (msum[b] + 1e-10f) * dqa[(size_t)b * C + c];
}
__global__ void gaMeanK(const real* x, const real* mask, real* qa, int B, int S, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)B * C) return;
  int c = t % C, b = (int)(t / C);
  real a = 0, m = 0;
  for (int s = 0; s < S; ++s) { real mv = mask[(size_t)b * S + s]; a += mv * x[((size_t)b * S + s) * C + c]; m += mv; }
  qa[t] = a / (m + 1e-10f);
}

inline GaSave gaForward(const GlobalAttention& a, const real* x, const real* mask, real* out, int B, int S) {
  size_t rows = (size_t)B * S;
  const int HD = a.H * a.D;
  GaSave s{x, ARENA.get(rows * a.D), ARENA.get(rows * a.D), ARENA.get(rows * HD), ARENA.get((size_t)B * a.H * S),
           ARENA.get((size_t)B * HD), ARENA.get((size_t)B * HD), B, S};
  mm(x, a.wk.w, s.k, (int)rows, a.C, a.D);
  mm(x, a.wv.w, s.v, (int)rows, a.C, a.D);
  mm(x, a.wg.w, s.g, (int)rows, a.C, HD);
  biasK<<<blocks(rows * HD), 256, 0, STREAM>>>(s.g, a.bg.w, rows, HD);
  sigmoidK<<<blocks(rows * HD), 256, 0, STREAM>>>(s.g, rows * HD);
  gaFwdK<<<B, 256, (a.C + HD) * sizeof(real), STREAM>>>(x, mask, a.wq.w, s.k, s.v, s.q, s.w, s.wa, B, S, a.C, a.H, a.D);
  Scratch scratch;
  real* y = ARENA.get(rows * HD);
  gaMixK<<<blocks(rows * HD), 256, 0, STREAM>>>(s.wa, s.g, y, B, S, HD);
  mm(y, a.wo.w, out, (int)rows, HD, a.C);
  biasK<<<blocks(rows * a.C), 256, 0, STREAM>>>(out, a.bo.w, rows, a.C);
  return s;
}
inline void gaBackward(GlobalAttention& a, const GaSave& s, const real* mask, const real* dout, real* dx,
                       bool accumulate) {
  Scratch scratch;
  const int B = s.B, S = s.S, HD = a.H * a.D;
  size_t rows = (size_t)B * S;
  colSum(a.bo.g, dout, rows, a.C);
  real* y = ARENA.get(rows * HD);
  gaMixK<<<blocks(rows * HD), 256, 0, STREAM>>>(s.wa, s.g, y, B, S, HD);
  mmAT(y, dout, a.wo.g, (int)rows, HD, a.C);
  real* dy = y;
  mmBT(dout, a.wo.w, dy, (int)rows, HD, a.C);
  real *dwa = ARENA.get((size_t)B * HD), *dgp = ARENA.get(rows * HD);
  gaMixBwdK<<<B, 128, 0, STREAM>>>(dy, s.wa, s.g, dwa, dgp, B, S, HD);
  real *dq = ARENA.get((size_t)B * HD), *dk = ARENA.get(rows * a.D), *dv = ARENA.get(rows * a.D);
  real* dsAll = ARENA.get((size_t)B * a.H * S);
  gaBwdK<<<B, 256, 0, STREAM>>>(mask, s.q, s.k, s.v, s.w, dwa, dq, dk, dv, B, S, a.H, a.D, dsAll);
  GK(cudaGetLastError());
  // q = qa Wq * scale: dWq += qa^T dq scale, dqa = dq Wq^T scale
  real* qa = ARENA.get((size_t)B * a.C);
  gaMeanK<<<blocks((size_t)B * a.C), 256, 0, STREAM>>>(s.x, mask, qa, B, S, a.C);
  const real scale = 1.f / sqrt((real)a.D);
  mmAT(qa, dq, a.wq.g, B, a.C, HD, 1.f, scale);
  real* dqa = ARENA.get((size_t)B * a.C);
  mmBT(dq, a.wq.w, dqa, B, a.C, HD, 0.f, scale);
  mmAT(s.x, dk, a.wk.g, (int)rows, a.C, a.D);
  mmAT(s.x, dv, a.wv.g, (int)rows, a.C, a.D);
  mmAT(s.x, dgp, a.wg.g, (int)rows, a.C, HD);
  colSum(a.bg.g, dgp, rows, HD);
  mmBT(dk, a.wk.w, dx, (int)rows, a.C, a.D, accumulate ? 1.f : 0.f);
  mmBT(dv, a.wv.w, dx, (int)rows, a.C, a.D, 1.f);
  mmBT(dgp, a.wg.w, dx, (int)rows, a.C, HD, 1.f);
  real* msum = ARENA.get(B);
  maskSumK<<<blocks((size_t)B * 32), 256, 0, STREAM>>>(mask, msum, B, S);
  gaMeanBwdK<<<blocks(rows * a.C), 256, 0, STREAM>>>(mask, msum, dqa, dx, B, S, a.C);
}

// ---------------------------------------------------------------- attention modules with their norms
struct RowAttn {           // MSA row attention with pair bias
  LayerNorm qn, pn;
  Param feat2d;            // [Cz, H]
  Attention at;
};
struct TriAttn {           // triangle attention (starting node: per_row; ending node: per_column)
  LayerNorm qn;
  Param feat2d;            // [Cz, H]
  Attention at;
  bool perColumn = false;
};
struct ColAttn {           // the main stack's MSA column attention
  LayerNorm qn;
  Attention at;
};
struct ColGlobal {
  LayerNorm qn;
  GlobalAttention at;
};

// nb[bat, h, q, k] = sum_c pn[bat, q, k, c] w[c, h] (+ 1e9 (pairMask - 1) for row attention)
inline void pairBias(const real* pn, const real* w, real* nb, int L, int Cz, int H, int batch = 1) {
  Scratch scratch;
  const size_t pr1 = (size_t)L * L;
  const size_t pr = (size_t)batch * pr1;
  real* t = ARENA.get(pr * H);
  mm(pn, w, t, (int)pr, Cz, H);
  transposeBatch(t, nb, batch, (int)pr1, H);
}
__global__ void addMaskBiasK(real* nb, const real* pairMask, int H, size_t LL, int batch = 1) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t perH = (size_t)H * LL;
  if (t < (size_t)batch * perH) {
    const size_t bat = t / perH;
    nb[t] += 1e9f * (pairMask[bat * LL + (t % LL)] - 1.f);
  }
}

// ---------------------------------------------------------------- the block
struct Block {
  bool extra = false, opmFirst = true;
  // BF16, the main stack: the residual states inside the block in bf16 rather than float (each link added in float
  // and rounded once; the block's input and output stay float) - a pure-bf16 PyTorch block's residual, opt-in: it
  // halves the forward's state traffic and doubles the block's error against float32
  bool bf16Res = false;
  // training's shared dropout (AF2's dropout_wrapper): off unless set; the masks come from a counter hash of
  // (dropSeed, module, position), so the remat replay and the backward regenerate them and none is stored
  bool dropout = false;
  unsigned long long dropSeed = 0;
  const unsigned long long* dropSeedPtr = nullptr;
  unsigned long long dropSalt = 0;
  int Cm = 256, Cz = 128;
  Opm opm;
  RowAttn row;
  ColAttn col;
  ColGlobal colg;
  Transition msaTrans, pairTrans;
  TriMul triOut, triIn;
  TriAttn triStart, triEnd;
  Params params;
};

// every parameter, by haiku's name under the block
inline void forEachParam(Block& b, const std::function<void(const std::string&, Param&, size_t)>& f) {
  auto ln = [&](const std::string& n, LayerNorm& l, int C) { l.C = C; f(n + "/scale", l.g, C); f(n + "/offset", l.b, C); };
  auto lin = [&](const std::string& n, Linear& l, int K, int N) { l.K = K; l.N = N; f(n + "/weights", l.w, (size_t)K * N); f(n + "/bias", l.b, N); };
  auto att = [&](const std::string& n, Attention& a, int C, int H, int D, int O) {
    a.C = C; a.H = H; a.D = D; a.O = O; a.gating = true;
    size_t HD = (size_t)H * D;
    f(n + "/query_w", a.wq, C * HD); f(n + "/key_w", a.wk, C * HD); f(n + "/value_w", a.wv, C * HD);
    f(n + "/gating_w", a.wg, C * HD); f(n + "/gating_b", a.bg, HD);
    f(n + "/output_w", a.wo, HD * O); f(n + "/output_b", a.bo, O);
  };
  const int Cm = b.Cm, Cz = b.Cz;
  ln("outer_product_mean/layer_norm_input", b.opm.ln, Cm);
  b.opm.C = Cm;
  lin("outer_product_mean/left_projection", b.opm.left, Cm, 32);
  lin("outer_product_mean/right_projection", b.opm.right, Cm, 32);
  f("outer_product_mean/output_w", b.opm.wo, (size_t)32 * 32 * Cz); f("outer_product_mean/output_b", b.opm.bo, Cz);
  ln("msa_row_attention_with_pair_bias/query_norm", b.row.qn, Cm);
  ln("msa_row_attention_with_pair_bias/feat_2d_norm", b.row.pn, Cz);
  f("msa_row_attention_with_pair_bias/feat_2d_weights", b.row.feat2d, (size_t)Cz * 8);
  att("msa_row_attention_with_pair_bias/attention", b.row.at, Cm, 8, Cm / 8, Cm);
  if (!b.extra) {
    ln("msa_column_attention/query_norm", b.col.qn, Cm);
    att("msa_column_attention/attention", b.col.at, Cm, 8, Cm / 8, Cm);
  } else {
    auto& g = b.colg.at;
    ln("msa_column_global_attention/query_norm", b.colg.qn, Cm);
    g.C = Cm; g.H = 8; g.D = Cm / 8;
    const std::string n = "msa_column_global_attention/attention";
    size_t HD = (size_t)g.H * g.D;
    f(n + "/query_w", g.wq, Cm * HD); f(n + "/key_w", g.wk, (size_t)Cm * g.D); f(n + "/value_w", g.wv, (size_t)Cm * g.D);
    f(n + "/gating_w", g.wg, Cm * HD); f(n + "/gating_b", g.bg, HD);
    f(n + "/output_w", g.wo, HD * Cm); f(n + "/output_b", g.bo, Cm);
  }
  ln("msa_transition/input_layer_norm", b.msaTrans.ln, Cm);
  lin("msa_transition/transition1", b.msaTrans.l1, Cm, 4 * Cm);
  lin("msa_transition/transition2", b.msaTrans.l2, 4 * Cm, Cm);
  for (auto* t : {&b.triOut, &b.triIn}) {
    std::string n = t == &b.triOut ? "triangle_multiplication_outgoing" : "triangle_multiplication_incoming";
    t->C = Cz; t->I = Cz; t->outgoing = t == &b.triOut;
    ln(n + "/left_norm_input", t->lnIn, Cz);
    ln(n + "/center_norm", t->lnCenter, Cz);
    lin(n + "/projection", t->proj, Cz, 2 * Cz);
    lin(n + "/gate", t->gate, Cz, 2 * Cz);
    lin(n + "/output_projection", t->out, Cz, Cz);
    lin(n + "/gating_linear", t->gating, Cz, Cz);
  }
  for (auto* t : {&b.triStart, &b.triEnd}) {
    std::string n = t == &b.triStart ? "triangle_attention_starting_node" : "triangle_attention_ending_node";
    t->perColumn = t == &b.triEnd;
    ln(n + "/query_norm", t->qn, Cz);
    f(n + "/feat_2d_weights", t->feat2d, (size_t)Cz * 4);
    att(n + "/attention", t->at, Cz, 4, Cz / 4, Cz);
  }
  ln("pair_transition/input_layer_norm", b.pairTrans.ln, Cz);
  lin("pair_transition/transition1", b.pairTrans.l1, Cz, 4 * Cz);
  lin("pair_transition/transition2", b.pairTrans.l2, 4 * Cz, Cz);
}

#ifndef GRAD_F64
__global__ void packRolesBfK(bf* __restrict__ W, const float* __restrict__ w0, const float* __restrict__ w1,
                             const float* __restrict__ w2, const float* __restrict__ w3, int C, int HD, int roles) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * roles * HD) return;
  const int j = (int)(t % HD);
  const size_t r = t / HD;
  const int role = (int)(r % roles);
  const int c = (int)(r / roles);
  const float* src[4] = {w0, w1, w2, w3};
  W[t] = __float2bfloat16(src[role][(size_t)c * HD + j]);
}

// Pre-cast & pre-pack all frozen Evoformer BF16 weights once at checkpoint load.
// Eliminates ~6,000+ per-step toBfK/packRolesK/packLinK/packBiasK/opmTransposeWoBfK launches
// with zero accuracy change (bit-identical BF16 representations).
inline void cacheFrozenBf16Block(Block& b, std::vector<void*>& allocs) {
  auto allocBf = [&](size_t n) -> bf* {
    bf* p = nullptr;
    GK(cudaMalloc(&p, n * sizeof(bf)));
    allocs.push_back(p);
    return p;
  };
  auto cacheLin = [&](Linear& l) {
    if (!l.w.w || l.w.g != nullptr || l.K <= 0 || l.N <= 0) return;
    bf* wb = allocBf((size_t)l.K * l.N);
    toBf(l.w.w, wb, (size_t)l.K * l.N);
    l.wbf = wb;
    if (l.hasBias && l.b.w) {
      bf* bb = allocBf((size_t)l.N);
      toBf(l.b.w, bb, (size_t)l.N);
      l.bbf = bb;
    }
  };
  auto cacheAttn = [&](Attention& a) {
    if (!a.wq.w || a.wq.g != nullptr || a.C <= 0 || a.H <= 0 || a.D <= 0) return;
    const int HD = a.H * a.D, roles = a.gating ? 4 : 3, P = roles * HD;
    bf* wp = allocBf((size_t)a.C * P);
    packRolesBfK<<<blocks((size_t)a.C * P), 256, 0, STREAM>>>(
        wp, a.wq.w, a.wk.w, a.wv.w, a.gating ? a.wg.w : nullptr, a.C, HD, roles);
    a.WpackBf = wp;
    if (a.wo.w && a.O > 0) {
      bf* wo = allocBf((size_t)HD * a.O);
      toBf(a.wo.w, wo, (size_t)HD * a.O);
      a.woBf = wo;
    }
  };
  auto cacheTriMul = [&](TriMul& m) {
    if (!m.proj.w.w || m.proj.w.g != nullptr) return;
    const Linear* roles[3] = {&m.proj, &m.gate, &m.gating};
    const Pack4 p = pack4(roles, 3);
    const int K = m.proj.K, Nt = p.off[3];
    bf* W = allocBf((size_t)K * Nt);
    packLinK<<<blocks((size_t)K * Nt), 256, 0, STREAM>>>(p, W, nullptr, K, false);
    m.WpackBf = W;
    bool any = false;
    for (int r = 0; r < 3; ++r) any |= roles[r]->hasBias;
    if (any) {
      bf* B = allocBf((size_t)Nt);
      const float* bs[4] = {nullptr, nullptr, nullptr, nullptr};
      for (int r = 0; r < 3; ++r) if (roles[r]->hasBias) bs[r] = roles[r]->b.w;
      packBiasK<<<blocks((size_t)Nt), 256, 0, STREAM>>>(p, bs[0], bs[1], bs[2], bs[3], B);
      m.biasPackBf = B;
    }
    cacheLin(m.out);
  };
  auto cacheOpm = [&](Opm& m) {
    if (m.fused) cacheLin(m.proj);
    else { cacheLin(m.left); cacheLin(m.right); }
    if (!m.grouped && m.wo.w && m.wo.g == nullptr && m.O > 0 && m.Cz > 0) {
      const size_t n = (size_t)m.O * m.O * m.Cz;
      bf* wt = allocBf(n);
      opmTransposeWoBfK<<<blocks(n), 256, 0, STREAM>>>(m.wo.w, wt, m.O, m.Cz);
      m.wtBf = wt;
      bf* wo = allocBf(n);
      toBf(m.wo.w, wo, n);
      m.woBf = wo;
    }
  };
  cacheOpm(b.opm);
  cacheAttn(b.row.at);
  if (!b.extra) cacheAttn(b.col.at);
  cacheLin(b.msaTrans.l1);
  cacheLin(b.msaTrans.l2);
  cacheTriMul(b.triOut);
  cacheTriMul(b.triIn);
  cacheAttn(b.triStart.at);
  cacheAttn(b.triEnd.at);
  cacheLin(b.pairTrans.l1);
  cacheLin(b.pairTrans.l2);
}
#endif

// AF2's apply_dropout on an update [A, B, C] in place: keep / (1 - rate), one draw per position with the broadcast
// axis (per_row: A, per_column: B) dropped. trans: the update is held [B, A, C] (an ending-node or column
// update before it is swapped back), its draws still those of [A, B, C]. The forward scales the update, the backward
// the update's gradient, with the same draws.
__host__ __device__ __forceinline__ unsigned long long mix64(unsigned long long x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}
template <class T>
__global__ void dropoutK(T* x, int A, int B, int C, bool perRow, bool trans, float rate, unsigned long long seed,
                         int batch = 1, const unsigned long long* seedPtr = nullptr,
                         unsigned long long salt = 0, unsigned long long modId = 0) {
  const size_t per = (size_t)A * B;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)batch * per * C) return;
  const unsigned long long effSeed =
      seedPtr ? mix64(mix64((*seedPtr) ^ salt) * 8ull + modId) : seed;
  const int c = (int)(t % C);
  const size_t r = t / C;
  const size_t bat = r / per, rem = r % per;
  int a, b;
  if (trans) { a = (int)(rem % A); b = (int)(rem / A); } else { a = (int)(rem / B); b = (int)(rem % B); }
  const unsigned long long key = perRow ? (unsigned long long)b * C + c : ((unsigned long long)a * C + c) | (1ull << 62);
  const unsigned long long seedB = bat ? mix64(effSeed ^ (unsigned long long)bat * 0x517cc1b727220a95ull) : effSeed;
  const float u = (float)(mix64(seedB ^ mix64(key)) >> 40) * (1.f / 16777216.f);
  if (u < rate) str(x + t, 0); else str(x + t, ldr(x + t) / (1 - (real)rate));
}
#ifndef GRAD_F64
__global__ void dropoutBf8K(uint4* __restrict__ x, int A, int B, int C8, bool perRow, bool trans, float rate,
                            unsigned long long seed, int batch, const unsigned long long* seedPtr,
                            unsigned long long salt, unsigned long long modId) {
  const size_t per = (size_t)A * B;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)batch * per * C8) return;
  const unsigned long long effSeed =
      seedPtr ? mix64(mix64((*seedPtr) ^ salt) * 8ull + modId) : seed;
  const int C = C8 * 8;
  const int c0 = (int)(t % C8) * 8;
  const size_t r = t / C8;
  const size_t bat = r / per, rem = r % per;
  int a, b;
  if (trans) { a = (int)(rem % A); b = (int)(rem / A); } else { a = (int)(rem / B); b = (int)(rem % B); }
  const unsigned long long baseKey = perRow ? (unsigned long long)b * C + c0 : (unsigned long long)a * C + c0;
  const unsigned long long flag = perRow ? 0ull : (1ull << 62);
  const unsigned long long seedB = bat ? mix64(effSeed ^ (unsigned long long)bat * 0x517cc1b727220a95ull) : effSeed;
  const float inv = 1.f / (1.f - rate);
  uint4 v = x[t];
  uint32_t* w = &v.x;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 fv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(w + k));
    const float u0 = (float)(mix64(seedB ^ mix64((baseKey + 2 * k) | flag)) >> 40) * (1.f / 16777216.f);
    const float u1 = (float)(mix64(seedB ^ mix64((baseKey + 2 * k + 1) | flag)) >> 40) * (1.f / 16777216.f);
    const __nv_bfloat162 out = __floats2bfloat162_rn(u0 < rate ? 0.f : fv.x * inv, u1 < rate ? 0.f : fv.y * inv);
    w[k] = *reinterpret_cast<const uint32_t*>(&out);
  }
  x[t] = v;
}
__global__ void dropoutF4K(float4* __restrict__ x, int A, int B, int C4, bool perRow, bool trans, float rate,
                           unsigned long long seed, int batch, const unsigned long long* seedPtr,
                           unsigned long long salt, unsigned long long modId) {
  const size_t per = (size_t)A * B;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)batch * per * C4) return;
  const unsigned long long effSeed =
      seedPtr ? mix64(mix64((*seedPtr) ^ salt) * 8ull + modId) : seed;
  const int C = C4 * 4;
  const int c0 = (int)(t % C4) * 4;
  const size_t r = t / C4;
  const size_t bat = r / per, rem = r % per;
  int a, b;
  if (trans) { a = (int)(rem % A); b = (int)(rem / A); } else { a = (int)(rem / B); b = (int)(rem % B); }
  const unsigned long long baseKey = perRow ? (unsigned long long)b * C + c0 : (unsigned long long)a * C + c0;
  const unsigned long long flag = perRow ? 0ull : (1ull << 62);
  const unsigned long long seedB = bat ? mix64(effSeed ^ (unsigned long long)bat * 0x517cc1b727220a95ull) : effSeed;
  const float inv = 1.f / (1.f - rate);
  float4 v = x[t];
  float* f = &v.x;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float u = (float)(mix64(seedB ^ mix64((baseKey + k) | flag)) >> 40) * (1.f / 16777216.f);
    f[k] = u < rate ? 0.f : f[k] * inv;
  }
  x[t] = v;
}
#endif
// rates by module (AF2's config): row attention 0.15 per row, the four pair modules 0.25 (the ending node per
// column), every other 0
enum DropMod { DROP_ROW = 1, DROP_TRI_OUT, DROP_TRI_IN, DROP_TRI_START, DROP_TRI_END };
inline HashDrop makeHashDrop(const Block& b, DropMod m) {
  HashDrop hd{};
  if (!b.dropout) return hd;
  hd.active = true;
  hd.perRow = (m != DROP_TRI_END);
  hd.rate = (m == DROP_ROW) ? 0.15f : 0.25f;
  hd.seed = mix64(b.dropSeed * 8 + m);
  hd.seedPtr = b.dropSeedPtr;
  hd.salt = b.dropSalt;
  hd.modId = (unsigned long long)m;
  return hd;
}
template <class T>
inline void dropout(const Block& b, DropMod m, T* x, int A, int Bd, int C, bool trans, int batch = 1) {
  if (!b.dropout) return;
  const float rate = m == DROP_ROW ? 0.15f : 0.25f;
  const bool perRow = (m != DROP_TRI_END);
  const unsigned long long seed = mix64(b.dropSeed * 8 + m);
#ifndef GRAD_F64
  if constexpr (sizeof(T) == 2) {
    if (C % 8 == 0 && !(((uintptr_t)x) & 15)) {
      const int C8 = C / 8;
      dropoutBf8K<<<blocks((size_t)batch * A * Bd * C8), 256, 0, STREAM>>>(
          reinterpret_cast<uint4*>(x), A, Bd, C8, perRow, trans, rate, seed, batch,
          b.dropSeedPtr, b.dropSalt, (unsigned long long)m);
      return;
    }
  } else if constexpr (sizeof(T) == 4) {
    if (C % 4 == 0 && !(((uintptr_t)x) & 15)) {
      const int C4 = C / 4;
      dropoutF4K<<<blocks((size_t)batch * A * Bd * C4), 256, 0, STREAM>>>(
          reinterpret_cast<float4*>(x), A, Bd, C4, perRow, trans, rate, seed, batch,
          b.dropSeedPtr, b.dropSalt, (unsigned long long)m);
      return;
    }
  }
#endif
  dropoutK<<<blocks((size_t)batch * A * Bd * C), 256, 0, STREAM>>>(
      x, A, Bd, C, perRow, trans, rate, seed, batch, b.dropSeedPtr, b.dropSalt, (unsigned long long)m);
}

// What the backward needs from the forward, per module.
struct BlockSave {
  int S, L;
  int batch = 1;
  const real *msa0, *pair0;      // the block's inputs (owned by the caller)
  real *msa1, *msa2, *msa3;      // the MSA track after row attention, column attention (transposed back), transition
  real *pair1, *pair2, *pair3, *pair4, *pair5;   // after OPM (or the input), triOut, triIn, triStart, triEnd
  OpmSave opm;
  LnSave rowQ, rowP; real *rowXn, *rowPn, *rowNb; AttnSave rowA;
  LnSave colQ; real *colX, *colXn, *colMask; AttnSave colA; GaSave colG;
  TransSave msaT, pairT;
  TriMulSave tOut, tIn;
  LnSave stQ, enQ; real *stXn, *enX, *enXn, *stNb, *enNb, *pairMaskT; AttnSave stA, enA;
  real *pairOpm;                 // the pair after OPM when opm runs last
};

inline real* clone(const real* x, size_t n) {
  real* y = ARENA.get(n);
  GK(cudaMemcpyAsync(y, x, n * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  return y;
}

// the residual chain's links on either type of state (T real: the float chain, the kernels above; T bf: a block's
// bf16 residual chain, Block::bf16Res - each link computed in float and the state rounded once)
inline void resAdd(real* y, const real* a, const real* b, size_t n) { add3(y, a, b, n); }
inline void resSwapAdd(const real* in, real* out, int A, int B, int C, const real* base, int batch = 1) {
  swap01Batch(in, out, batch, A, B, C, false, base);
}
inline void resWiden(real* y, const real* x, size_t n) { GK(cudaMemcpyAsync(y, x, n * sizeof(real), cudaMemcpyDeviceToDevice, STREAM)); }
#ifndef GRAD_F64
template <class Y, class A>
__global__ void resAddK(Y* __restrict__ y, const A* __restrict__ a, const real* __restrict__ b, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) str(y + t, ldr(a + t) + b[t]);
}
__global__ void resSwapAddBfK(const real* __restrict__ in, bf* __restrict__ out, const bf* __restrict__ base, int A,
                              int B, int C, int batch = 1) {   // out[bat, b, a] = base[bat, b, a] + in[bat, a, b]
  const size_t per = (size_t)A * B;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)batch * per * C) return;
  const int c = (int)(t % C); const size_t row = t / C;
  const size_t bat = row / per, rem = row % per;
  const int b = (int)(rem % B), a = (int)(rem / B);
  const size_t o = (bat * per + (size_t)b * A + a) * C + c;
  out[o] = __float2bfloat16(__bfloat162float(base[o]) + in[t]);
}
inline void resAdd(bf* y, const real* a, const real* b, size_t n) { resAddK<<<blocks(n), 256, 0, STREAM>>>(y, a, b, n); }
inline void resAdd(bf* y, const bf* a, const real* b, size_t n) { resAddK<<<blocks(n), 256, 0, STREAM>>>(y, a, b, n); }
inline void resAdd(real* y, const bf* a, const real* b, size_t n) { resAddK<<<blocks(n), 256, 0, STREAM>>>(y, a, b, n); }
inline void resSwapAdd(const real* in, bf* out, int A, int B, int C, const bf* base, int batch = 1) {
  resSwapAddBfK<<<blocks((size_t)batch * A * B * C), 256, 0, STREAM>>>(in, out, base, A, B, C, batch);
}
inline void resWiden(real* y, const bf* x, size_t n) { bfToFK<<<blocks(n), 256, 0, STREAM>>>(x, y, n); }
// the three modules a residual state feeds, from a bf16 state (BF16 only)
inline TransSave transForward(const Transition& t, const bf* x, real* out, size_t rows) { return transForwardBf(t, x, out, rows); }
inline TriMulSave triMulForward(const TriMul& m, const bf* x, const real* mask, real* out, int L,
                                const Resid& rs = Resid{}, int batch = 1) {
  return triMulForwardBf(m, x, mask, out, L, rs, batch);
}
inline OpmSave opmForward(const Opm& m, const bf* msa, const real* msaMask, real* pair, int S, int L, int batch = 1) {
  return opmForwardBf(m, msa, msaMask, pair, S, L, batch);
}
#endif

// msa [S, L, Cm], pair [L, L, Cz] -> msaOut, pairOut (may alias nothing). msaMask [S, L], pairMask [L, L].
// T: the residual states' type inside the block (real; bf with Block::bf16Res).
template <class T>
inline BlockSave blockForwardT(Block& b, const real* msa, const real* pair, const real* msaMask, const real* pairMask,
                               real* msaOut, real* pairOut, int S, int L, int batch = 1) {
  BlockSave s{};
  s.S = S; s.L = L; s.batch = batch; s.msa0 = msa; s.pair0 = pair;
  const int Cm = b.Cm, Cz = b.Cz;
  const size_t mr1 = (size_t)S * L, pr1 = (size_t)L * L;
  const size_t mr = (size_t)batch * mr1, pr = (size_t)batch * pr1;
  const int rowBdiv = batch > 1 ? S : 0;
  const int triBdiv = batch > 1 ? L : 0;
  // (BF16: the LayerNorms' float outputs that only the forward reads - every attention keeps its own bf16 copy of its
  // input, and the pair biases' backward recomputes theirs - from the stream-ordered pool, freed at the end: 168 MB a
  // block at L 256 that a kept block no longer holds)
  std::vector<void*> tmps;
  auto tmpOf = [&](auto* tag, size_t n) {
    using E = std::remove_pointer_t<decltype(tag)>;
#ifndef GRAD_F64
    if (BF16) { E* p; GK(cudaMallocAsync(&p, n * sizeof(E), STREAM)); tmps.push_back(p); return p; }
#endif
    return reinterpret_cast<E*>(ARENA.get((n * sizeof(E) + sizeof(real) - 1) / sizeof(real)));
  };
  auto tmp = [&](size_t n) { return tmpOf((real*)nullptr, n); };   // a float temporary
  auto st = [&](size_t n) { return tmpOf((T*)nullptr, n); };       // a residual state
  auto keep = [](T* p) { return reinterpret_cast<real*>(p); };     // (BlockSave's fields, nulled below either way)
  // (each residual link out of place, y = a + b - a copy then an add was five passes where this is three; and without
  // an OPM first the block's input is pair1 itself, not a copy of it)
  // (BF16: every residual state the block makes is a temporary - its LayerNorm saves x - mean in bf16, saveBf - so
  // only the block's own input stays float; ~10% of a block's saves)
  {
    const bool f = BF16;
    b.col.qn.saveBf = b.colg.qn.saveBf = b.triStart.qn.saveBf = b.triEnd.qn.saveBf = f;
    b.msaTrans.ln.saveBf = b.pairTrans.ln.saveBf = b.triOut.lnIn.saveBf = b.triIn.lnIn.saveBf = f;
    b.row.pn.saveBf = f && b.opmFirst;   // (otherwise its input is the block's own)
    b.opm.ln.saveBf = f && !b.opmFirst;
  }
  real* pcur = const_cast<real*>(pair);
  if (b.opmFirst) {   // (the OPM adds into its pair, which therefore stays float)
    pcur = tmp(pr * Cz);
    GK(cudaMemcpyAsync(pcur, pair, pr * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    s.opm = opmForward(b.opm, msa, msaMask, pcur, S, L, batch);
  }
  s.pair1 = pcur;
  // MSA row attention with pair bias
  s.rowXn = tmp(mr * Cm);
  s.rowQ = lnForward(b.row.qn, msa, s.rowXn, mr);
  s.rowNb = ARENA.get(pr * 8);
#ifndef GRAD_F64
  if (BF16 && Cz == 128) {
    s.rowPn = nullptr;
    s.rowP = lnForwardPairBiasBf<8>(b.row.pn, s.pair1, b.row.feat2d.w, pairMask, nullptr, s.rowNb, pr, 0, batch);
  } else
#endif
  {
    s.rowPn = tmp(pr * Cz);
    s.rowP = lnForward(b.row.pn, s.pair1, s.rowPn, pr);
    pairBias(s.rowPn, b.row.feat2d.w, s.rowNb, L, Cz, 8, batch);
    addMaskBiasK<<<blocks(pr * 8), 256, 0, STREAM>>>(s.rowNb, pairMask, 8, pr1, batch);
  }
  real* upd = ARENA.get(mr * Cm);
  s.rowA = attnForward(b.row.at, s.rowXn, msaMask, s.rowNb, upd, batch * S, L, rowBdiv);
  dropout(b, DROP_ROW, upd, S, L, Cm, false, batch);
  T* msa1 = st(mr * Cm);
  const bool tr = BF16;
  T* colX = msa1;
  s.colMask = ARENA.get(mr);
  transposeBatch(msaMask, s.colMask, batch, S, L);
  s.colXn = b.extra ? ARENA.get(mr * Cm) : tmp(mr * Cm);
  real* updT = ARENA.get(mr * Cm);
#ifndef GRAD_F64
  if constexpr (sizeof(T) == 4) {
    if (BF16) {
      s.msa1 = keep(msa1);
      s.colX = keep(colX);
      if (!b.extra) {
        s.colQ = resAddLnForward(b.col.qn, msa, upd, msa1, s.colXn, mr, S, batch);
        s.colA = attnForward(b.col.at, s.colXn, s.colMask, nullptr, updT, batch * L, S);
      } else {
        s.colQ = resAddLnForward(b.colg.qn, msa, upd, msa1, s.colXn, mr, S, batch);
        s.colG = gaForward(b.colg.at, s.colXn, s.colMask, updT, batch * L, S);
      }
      T* msa2 = st(mr * Cm);
      s.msa2 = keep(msa2);
      bf* msaTxn = bfGet(mr * Cm);
      LnSave msaTln = resSwapAddLnForwardBf(b.msaTrans.ln, updT, msa1, msa2, msaTxn, L, S, batch);
      T* msa3 = st(mr * Cm);
      s.msaT = transForwardBfPreNorm(b.msaTrans, msaTln, msaTxn, msa3, mr, msa2);
      s.msa3 = keep(msa3);
      goto after_msa_track;
    }
  }
#endif
  resAdd(msa1, msa, upd, mr * Cm);
  s.msa1 = keep(msa1);
  if (!tr) { colX = st(mr * Cm); swap01Batch(msa1, colX, batch, S, L, Cm); }
  s.colX = keep(colX);
  if (!b.extra) {
    s.colQ = lnForward(b.col.qn, colX, s.colXn, mr, tr ? S : 0, batch);
    s.colA = attnForward(b.col.at, s.colXn, s.colMask, nullptr, updT, batch * L, S);
  } else {
    s.colQ = lnForward(b.colg.qn, colX, s.colXn, mr, tr ? S : 0, batch);
    s.colG = gaForward(b.colg.at, s.colXn, s.colMask, updT, batch * L, S);
  }
  {
    T* msa2 = st(mr * Cm);
    resSwapAdd(updT, msa2, L, S, Cm, msa1, batch);
    s.msa2 = keep(msa2);
    s.msaT = transForward(b.msaTrans, msa2, upd, mr);
    T* msa3 = st(mr * Cm);
    resAdd(msa3, msa2, upd, mr * Cm);
    s.msa3 = keep(msa3);
  }
after_msa_track:
  real* pc = s.pair1;
  if (!b.opmFirst) {
    pc = tmp(pr * Cz);
    GK(cudaMemcpyAsync(pc, s.pair1, pr * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    s.opm = opmForward(b.opm, reinterpret_cast<const T*>(s.msa3), msaMask, pc, S, L, batch);
    s.pairOpm = pc;
  }
  // triangle multiplications
  real* pu = ARENA.get(pr * Cz);
  T* pair2 = st(pr * Cz);
  T* pair3 = st(pr * Cz);
  auto makeTriResid = [&](const real* in, DropMod m) -> Resid {
    Resid rs{};
    rs.in = in;
    if (b.dropout) {
      rs.perRow = (m != DROP_TRI_END);
      rs.rate = 0.25f;
      rs.hashDrop = true;
      rs.dropSeed = mix64(b.dropSeed * 8 + m);
      rs.dropSeedPtr = b.dropSeedPtr;
      rs.dropSalt = b.dropSalt;
      rs.dropMod = (unsigned long long)m;
    }
    return rs;
  };
  const bool canFusedTriResid = BF16 && sizeof(T) == 4 && (Cz % 4 == 0) &&
                                !(((uintptr_t)pc | (uintptr_t)pair2 | (uintptr_t)pair3) & 15);
  if (canFusedTriResid) {
    s.tOut = triMulForward(b.triOut, pc, pairMask, reinterpret_cast<real*>(pair2), L, makeTriResid(pc, DROP_TRI_OUT), batch);
    s.tIn = triMulForward(b.triIn, pair2, pairMask, reinterpret_cast<real*>(pair3), L,
                          makeTriResid(reinterpret_cast<const real*>(pair2), DROP_TRI_IN), batch);
  } else {
    s.tOut = triMulForward(b.triOut, pc, pairMask, pu, L, Resid{}, batch);
    dropout(b, DROP_TRI_OUT, pu, L, L, Cz, false, batch);
    resAdd(pair2, pc, pu, pr * Cz);
    s.tIn = triMulForward(b.triIn, pair2, pairMask, pu, L, Resid{}, batch);
    dropout(b, DROP_TRI_IN, pu, L, L, Cz, false, batch);
    resAdd(pair3, pair2, pu, pr * Cz);
  }
  // triangle attention, starting node (per row)
  s.stNb = ARENA.get(pr * 4);
#ifndef GRAD_F64
  if (BF16 && Cz == 128) {
    s.stXn = nullptr;
    bf* stXb = bfGet(pr * Cz);
    s.stQ = lnForwardPairBiasBf<4>(b.triStart.qn, pair3, b.triStart.feat2d.w, nullptr, stXb, s.stNb, pr, 0, batch);
    s.stA = attnForwardBfPreBf(b.triStart.at, stXb, pairMask, s.stNb, pu, batch * L, L, triBdiv);
  } else
#endif
  {
    s.stXn = tmp(pr * Cz);
    s.stQ = lnForward(b.triStart.qn, pair3, s.stXn, pr);
    pairBias(s.stXn, b.triStart.feat2d.w, s.stNb, L, Cz, 4, batch);
    s.stA = attnForward(b.triStart.at, s.stXn, pairMask, s.stNb, pu, batch * L, L, triBdiv);
  }
  T* pair4 = st(pr * Cz);
  T* enX = pair4;
  s.pairMaskT = ARENA.get(pr);
  transposeBatch(pairMask, s.pairMaskT, batch, L, L);
  s.enNb = ARENA.get(pr * 4);
  T* pair5 = st(pr * Cz);
#ifndef GRAD_F64
  if constexpr (sizeof(T) == 4) {
    if (BF16 && Cz == 128) {
      s.enXn = nullptr;
      bf* enXb = bfGet(pr * Cz);
      s.enQ = resAddLnForwardPairBiasBf<4>(b.triEnd.qn, pair3, pu, pair4, b.triEnd.feat2d.w, enXb, s.enNb, pr, L,
                                           batch, makeHashDrop(b, DROP_TRI_START));
      s.enA = attnForwardBfPreBf(b.triEnd.at, enXb, s.pairMaskT, s.enNb, pu, batch * L, L, triBdiv);
      s.pair2 = keep(pair2); s.pair3 = keep(pair3); s.pair4 = keep(pair4); s.enX = keep(enX); s.pair5 = keep(pair5);
      bf* pairTxn = bfGet(pr * Cz);
      LnSave pairTln = resSwapAddLnForwardBf(b.pairTrans.ln, pu, pair4, pair5, pairTxn, L, L, batch,
                                             makeHashDrop(b, DROP_TRI_END));
      s.pairT = transForwardBfPreNorm(b.pairTrans, pairTln, pairTxn, pairOut, pr, pair5);
      resWiden(msaOut, reinterpret_cast<const T*>(s.msa3), mr * Cm);
      goto after_pair_track;
    }
  }
#endif
  dropout(b, DROP_TRI_START, pu, L, L, Cz, false, batch);
#ifndef GRAD_F64
  if constexpr (sizeof(T) == 4) {
    if (BF16) {
      s.enXn = tmp(pr * Cz);
      s.enQ = resAddLnForward(b.triEnd.qn, pair3, pu, pair4, s.enXn, pr, L, batch);
      pairBias(s.enXn, b.triEnd.feat2d.w, s.enNb, L, Cz, 4, batch);
      s.enA = attnForward(b.triEnd.at, s.enXn, s.pairMaskT, s.enNb, pu, batch * L, L, triBdiv);
      dropout(b, DROP_TRI_END, pu, L, L, Cz, true, batch);
      s.pair2 = keep(pair2); s.pair3 = keep(pair3); s.pair4 = keep(pair4); s.enX = keep(enX); s.pair5 = keep(pair5);
      bf* pairTxn = bfGet(pr * Cz);
      LnSave pairTln = resSwapAddLnForwardBf(b.pairTrans.ln, pu, pair4, pair5, pairTxn, L, L, batch);
      s.pairT = transForwardBfPreNorm(b.pairTrans, pairTln, pairTxn, pairOut, pr, pair5);
      resWiden(msaOut, reinterpret_cast<const T*>(s.msa3), mr * Cm);
      goto after_pair_track;
    }
  }
#endif
  s.enXn = tmp(pr * Cz);
  resAdd(pair4, pair3, pu, pr * Cz);
  if (!tr) { enX = st(pr * Cz); swap01Batch(pair4, enX, batch, L, L, Cz); }
  s.enQ = lnForward(b.triEnd.qn, enX, s.enXn, pr, tr ? L : 0, batch);
  pairBias(s.enXn, b.triEnd.feat2d.w, s.enNb, L, Cz, 4, batch);
  s.enA = attnForward(b.triEnd.at, s.enXn, s.pairMaskT, s.enNb, pu, batch * L, L, triBdiv);
  dropout(b, DROP_TRI_END, pu, L, L, Cz, true, batch);
  resSwapAdd(pu, pair5, L, L, Cz, pair4, batch);
  s.pair2 = keep(pair2); s.pair3 = keep(pair3); s.pair4 = keep(pair4); s.enX = keep(enX); s.pair5 = keep(pair5);
  // pair transition
  s.pairT = transForward(b.pairTrans, pair5, pu, pr);
  resAdd(pairOut, pair5, pu, pr * Cz);
  resWiden(msaOut, reinterpret_cast<const T*>(s.msa3), mr * Cm);
after_pair_track:
  for (void* p : tmps) GK(cudaFreeAsync(p, STREAM));
  if (!tmps.empty()) {
    s.rowXn = s.rowPn = s.stXn = s.enXn = nullptr; if (!b.extra) s.colXn = nullptr;
    s.msa1 = s.msa2 = s.msa3 = s.colX = s.pair2 = s.pair3 = s.pair4 = s.enX = s.pair5 = s.pairOpm = nullptr;
    if (b.opmFirst) s.pair1 = nullptr;
  }
  return s;
}
inline BlockSave blockForward(Block& b, const real* msa, const real* pair, const real* msaMask, const real* pairMask,
                              real* msaOut, real* pairOut, int S, int L, int batch = 1) {
#ifndef GRAD_F64
  if (BF16 && b.bf16Res && !b.extra) return blockForwardT<bf>(b, msa, pair, msaMask, pairMask, msaOut, pairOut, S, L, batch);
#endif
  return blockForwardT<real>(b, msa, pair, msaMask, pairMask, msaOut, pairOut, S, L, batch);
}

// Allocation helper for T (real or bf) directly from ARENA (zero cudaMallocAsync).
template <class T>
inline T* arenaGetT(size_t n) {
  return reinterpret_cast<T*>(ARENA.get((n * sizeof(T) + sizeof(real) - 1) / sizeof(real)));
}

// Forward-only block executing each submodule in its own Scratch scope so ARENA never holds
// more than ONE submodule's activations at once (~5-6x lower peak ARENA at L >= 512, bit-identical math).
template <class T>
inline void blockForwardNoSaveT(Block& b, const real* msa, const real* pair, const real* msaMask, const real* pairMask,
                                real* msaOut, real* pairOut, int S, int L, int batch = 1) {
  const int Cm = b.Cm, Cz = b.Cz;
  const size_t mr1 = (size_t)S * L, pr1 = (size_t)L * L;
  const size_t mr = (size_t)batch * mr1, pr = (size_t)batch * pr1;
  const int rowBdiv = batch > 1 ? S : 0;
  const int triBdiv = batch > 1 ? L : 0;
  {
    const bool f = BF16;
    b.col.qn.saveBf = b.colg.qn.saveBf = b.triStart.qn.saveBf = b.triEnd.qn.saveBf = f;
    b.msaTrans.ln.saveBf = b.pairTrans.ln.saveBf = b.triOut.lnIn.saveBf = b.triIn.lnIn.saveBf = f;
    b.row.pn.saveBf = f && b.opmFirst;
    b.opm.ln.saveBf = f && !b.opmFirst;
  }
  Scratch outer;
  real* pair1 = const_cast<real*>(pair);
  if (b.opmFirst) {
    pair1 = ARENA.get(pr * Cz);
    GK(cudaMemcpyAsync(pair1, pair, pr * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    Scratch sc;
    (void)opmForward(b.opm, msa, msaMask, pair1, S, L, batch);
  }
  T* msa3 = nullptr;
#ifndef GRAD_F64
  if constexpr (sizeof(T) == 4) {
    if (BF16) {
      Scratch scMsa;
      real* msa1 = ARENA.get(mr * Cm);
      real* upd = ARENA.get(mr * Cm);
      {
        Scratch scRow;
        real* rowXn = ARENA.get(mr * Cm);
        (void)lnForward(b.row.qn, msa, rowXn, mr);
        real* rowNb = ARENA.get(pr * 8);
        if (Cz == 128) {
          (void)lnForwardPairBiasBf<8>(b.row.pn, pair1, b.row.feat2d.w, pairMask, nullptr, rowNb, pr, 0, batch);
        } else {
          real* rowPn = ARENA.get(pr * Cz);
          (void)lnForward(b.row.pn, pair1, rowPn, pr);
          pairBias(rowPn, b.row.feat2d.w, rowNb, L, Cz, 8, batch);
          addMaskBiasK<<<blocks(pr * 8), 256, 0, STREAM>>>(rowNb, pairMask, 8, pr1, batch);
        }
        (void)attnForward(b.row.at, rowXn, msaMask, rowNb, upd, batch * S, L, rowBdiv);
        dropout(b, DROP_ROW, upd, S, L, Cm, false, batch);
      }
      real* updT = ARENA.get(mr * Cm);
      {
        Scratch scCol;
        real* colMask = ARENA.get(mr);
        transposeBatch(msaMask, colMask, batch, S, L);
        real* colXn = ARENA.get(mr * Cm);
        if (!b.extra) {
          (void)resAddLnForward(b.col.qn, msa, upd, msa1, colXn, mr, S, batch);
          (void)attnForward(b.col.at, colXn, colMask, nullptr, updT, batch * L, S);
        } else {
          (void)resAddLnForward(b.colg.qn, msa, upd, msa1, colXn, mr, S, batch);
          (void)gaForward(b.colg.at, colXn, colMask, updT, batch * L, S);
        }
      }
      {
        Scratch scTr;
        real* msa2 = ARENA.get(mr * Cm);
        bf* msaTxn = bfGet(mr * Cm);
        LnSave msaTln = resSwapAddLnForwardBf(b.msaTrans.ln, updT, msa1, msa2, msaTxn, L, S, batch);
        (void)transForwardBfPreNorm(b.msaTrans, msaTln, msaTxn, msaOut, mr, msa2);
      }
      msa3 = reinterpret_cast<T*>(msaOut);
      goto nosave_after_msa;
    }
  }
#endif
  {
    T* msa1 = arenaGetT<T>(mr * Cm);
    {
      Scratch sc;
      real* rowXn = ARENA.get(mr * Cm);
      (void)lnForward(b.row.qn, msa, rowXn, mr);
      real* rowNb = ARENA.get(pr * 8);
#ifndef GRAD_F64
      if (BF16 && Cz == 128) {
        (void)lnForwardPairBiasBf<8>(b.row.pn, pair1, b.row.feat2d.w, pairMask, nullptr, rowNb, pr, 0, batch);
      } else
#endif
      {
        real* rowPn = ARENA.get(pr * Cz);
        (void)lnForward(b.row.pn, pair1, rowPn, pr);
        pairBias(rowPn, b.row.feat2d.w, rowNb, L, Cz, 8, batch);
        addMaskBiasK<<<blocks(pr * 8), 256, 0, STREAM>>>(rowNb, pairMask, 8, pr1, batch);
      }
      real* upd = ARENA.get(mr * Cm);
      (void)attnForward(b.row.at, rowXn, msaMask, rowNb, upd, batch * S, L, rowBdiv);
      dropout(b, DROP_ROW, upd, S, L, Cm, false, batch);
      resAdd(msa1, msa, upd, mr * Cm);
    }
    const bool tr = BF16;
    T* msa2 = arenaGetT<T>(mr * Cm);
    {
      Scratch sc;
      T* colX = msa1;
      if (!tr) { colX = arenaGetT<T>(mr * Cm); swap01Batch(msa1, colX, batch, S, L, Cm); }
      real* colMask = ARENA.get(mr);
      transposeBatch(msaMask, colMask, batch, S, L);
      real* colXn = ARENA.get(mr * Cm);
      real* updT = ARENA.get(mr * Cm);
      if (!b.extra) {
        (void)lnForward(b.col.qn, colX, colXn, mr, tr ? S : 0, batch);
        (void)attnForward(b.col.at, colXn, colMask, nullptr, updT, batch * L, S);
      } else {
        (void)lnForward(b.colg.qn, colX, colXn, mr, tr ? S : 0, batch);
        (void)gaForward(b.colg.at, colXn, colMask, updT, batch * L, S);
      }
      resSwapAdd(updT, msa2, L, S, Cm, msa1, batch);
    }
    msa3 = arenaGetT<T>(mr * Cm);
    {
      Scratch sc;
      real* upd = ARENA.get(mr * Cm);
      (void)transForward(b.msaTrans, msa2, upd, mr);
      resAdd(msa3, msa2, upd, mr * Cm);
    }
    resWiden(msaOut, msa3, mr * Cm);
  }
nosave_after_msa:
  const bool tr = BF16;
  real* pc = pair1;
  if (!b.opmFirst) {
    pc = ARENA.get(pr * Cz);
    GK(cudaMemcpyAsync(pc, pair1, pr * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    Scratch sc;
    (void)opmForward(b.opm, msa3, msaMask, pc, S, L, batch);
  }
  T* pA = arenaGetT<T>(pr * Cz);
  T* pB = arenaGetT<T>(pr * Cz);
  auto makeTriResid = [&](const real* in, DropMod m) -> Resid {
    Resid rs{};
    rs.in = in;
    if (b.dropout) {
      rs.perRow = (m != DROP_TRI_END);
      rs.rate = 0.25f;
      rs.hashDrop = true;
      rs.dropSeed = mix64(b.dropSeed * 8 + m);
      rs.dropSeedPtr = b.dropSeedPtr;
      rs.dropSalt = b.dropSalt;
      rs.dropMod = (unsigned long long)m;
    }
    return rs;
  };
  const bool canFusedTriResid = BF16 && sizeof(T) == 4 && (Cz % 4 == 0) &&
                                !(((uintptr_t)pc | (uintptr_t)pA | (uintptr_t)pB) & 15);
  {
    Scratch sc;
    if (canFusedTriResid) {
      (void)triMulForward(b.triOut, pc, pairMask, reinterpret_cast<real*>(pA), L, makeTriResid(pc, DROP_TRI_OUT), batch);
    } else {
      real* pu = ARENA.get(pr * Cz);
      (void)triMulForward(b.triOut, pc, pairMask, pu, L, Resid{}, batch);
      dropout(b, DROP_TRI_OUT, pu, L, L, Cz, false, batch);
      resAdd(pA, pc, pu, pr * Cz);
    }
  }
  {
    Scratch sc;
    if (canFusedTriResid) {
      (void)triMulForward(b.triIn, pA, pairMask, reinterpret_cast<real*>(pB), L,
                          makeTriResid(reinterpret_cast<const real*>(pA), DROP_TRI_IN), batch);
    } else {
      real* pu = ARENA.get(pr * Cz);
      (void)triMulForward(b.triIn, pA, pairMask, pu, L, Resid{}, batch);
      dropout(b, DROP_TRI_IN, pu, L, L, Cz, false, batch);
      resAdd(pB, pA, pu, pr * Cz);
    }
  }
#ifndef GRAD_F64
  if constexpr (sizeof(T) == 4) {
    if (BF16 && Cz == 128) {
      Scratch sc;
      real* pu = ARENA.get(pr * Cz);
      {
        Scratch scSt;
        real* stNb = ARENA.get(pr * 4);
        bf* stXb = bfGet(pr * Cz);
        (void)lnForwardPairBiasBf<4>(b.triStart.qn, pB, b.triStart.feat2d.w, nullptr, stXb, stNb, pr, 0, batch);
        (void)attnForwardBfPreBf(b.triStart.at, stXb, pairMask, stNb, pu, batch * L, L, triBdiv);
      }
      {
        Scratch scEn;
        real* pairMaskT = ARENA.get(pr);
        transposeBatch(pairMask, pairMaskT, batch, L, L);
        real* enNb = ARENA.get(pr * 4);
        bf* enXb = bfGet(pr * Cz);
        (void)resAddLnForwardPairBiasBf<4>(b.triEnd.qn, pB, pu, pA, b.triEnd.feat2d.w, enXb, enNb, pr, L, batch,
                                           makeHashDrop(b, DROP_TRI_START));
        (void)attnForwardBfPreBf(b.triEnd.at, enXb, pairMaskT, enNb, pu, batch * L, L, triBdiv);
      }
      {
        Scratch scTr;
        bf* pairTxn = bfGet(pr * Cz);
        LnSave pairTln = resSwapAddLnForwardBf(b.pairTrans.ln, pu, pA, pB, pairTxn, L, L, batch,
                                               makeHashDrop(b, DROP_TRI_END));
        (void)transForwardBfPreNorm(b.pairTrans, pairTln, pairTxn, pairOut, pr, pB);
      }
      return;
    }
  }
#endif
  {
    Scratch sc;
    real* stNb = ARENA.get(pr * 4);
    real* pu = ARENA.get(pr * Cz);
#ifndef GRAD_F64
    if (BF16 && Cz == 128) {
      bf* stXb = bfGet(pr * Cz);
      (void)lnForwardPairBiasBf<4>(b.triStart.qn, pB, b.triStart.feat2d.w, nullptr, stXb, stNb, pr, 0, batch);
      (void)attnForwardBfPreBf(b.triStart.at, stXb, pairMask, stNb, pu, batch * L, L, triBdiv);
    } else
#endif
    {
      real* stXn = ARENA.get(pr * Cz);
      (void)lnForward(b.triStart.qn, pB, stXn, pr);
      pairBias(stXn, b.triStart.feat2d.w, stNb, L, Cz, 4, batch);
      (void)attnForward(b.triStart.at, stXn, pairMask, stNb, pu, batch * L, L, triBdiv);
    }
    dropout(b, DROP_TRI_START, pu, L, L, Cz, false, batch);
    resAdd(pA, pB, pu, pr * Cz);
  }
  {
    Scratch sc;
    T* enX = pA;
    if (!tr) { enX = arenaGetT<T>(pr * Cz); swap01Batch(pA, enX, batch, L, L, Cz); }
    real* pairMaskT = ARENA.get(pr);
    transposeBatch(pairMask, pairMaskT, batch, L, L);
    real* enNb = ARENA.get(pr * 4);
    real* pu = ARENA.get(pr * Cz);
#ifndef GRAD_F64
    if (BF16 && Cz == 128) {
      bf* enXb = bfGet(pr * Cz);
      (void)lnForwardPairBiasBf<4>(b.triEnd.qn, enX, b.triEnd.feat2d.w, nullptr, enXb, enNb, pr, tr ? L : 0, batch);
      (void)attnForwardBfPreBf(b.triEnd.at, enXb, pairMaskT, enNb, pu, batch * L, L, triBdiv);
    } else
#endif
    {
      real* enXn = ARENA.get(pr * Cz);
      (void)lnForward(b.triEnd.qn, enX, enXn, pr, tr ? L : 0, batch);
      pairBias(enXn, b.triEnd.feat2d.w, enNb, L, Cz, 4, batch);
      (void)attnForward(b.triEnd.at, enXn, pairMaskT, enNb, pu, batch * L, L, triBdiv);
    }
    dropout(b, DROP_TRI_END, pu, L, L, Cz, true, batch);
    resSwapAdd(pu, pB, L, L, Cz, pA, batch);
  }
  {
    Scratch sc;
    real* pu = ARENA.get(pr * Cz);
    (void)transForward(b.pairTrans, pB, pu, pr);
    resAdd(pairOut, pB, pu, pr * Cz);
  }
}

inline void blockForwardNoSave(Block& b, const real* msa, const real* pair, const real* msaMask, const real* pairMask,
                               real* msaOut, real* pairOut, int S, int L, int batch = 1) {
#ifndef GRAD_F64
  if (BF16 && b.bf16Res && !b.extra) {
    blockForwardNoSaveT<bf>(b, msa, pair, msaMask, pairMask, msaOut, pairOut, S, L, batch);
    return;
  }
#endif
  blockForwardNoSaveT<real>(b, msa, pair, msaMask, pairMask, msaOut, pairOut, S, L, batch);
}

// the gradient of a pair bias nb = transpose(pn W) to pn and W: dnb [H, L L]
inline void pairBiasBackward(const real* pn, Param& w, const real* dnb, real* dpn, int L, int Cz, int H,
                             bool accumulate) {
  Scratch scratch;
  real* t = ARENA.get((size_t)L * L * H);
  transpose(dnb, t, H, L * L);                // [L L, H]
  mmAT(pn, t, w.g, L * L, Cz, H);
  mmBT(t, w.w, dpn, L * L, Cz, H, accumulate ? 1.f : 0.f);
}

// the pair gradient's buffers either way (blockBackwardT)
#ifndef GRAD_F64
inline bf* bfGetT(size_t n) { return bfGet(n); }
inline void toP(const real* x, bf* y, size_t n) { toBf(x, y, n); }
inline void fromP(const bf* x, real* y, size_t n) { bfToFK<<<blocks(n), 256, 0, STREAM>>>(x, y, n); }
#else
inline real* bfGetT(size_t n) { return ARENA.get(n); }
#endif
inline void toP(const real* x, real* y, size_t n) { GK(cudaMemcpyAsync(y, x, n * sizeof(real), cudaMemcpyDeviceToDevice, STREAM)); }
inline void fromP(const real* x, real* y, size_t n) { GK(cudaMemcpyAsync(y, x, n * sizeof(real), cudaMemcpyDeviceToDevice, STREAM)); }
// PD: the running gradients' type - real, or bf16 in BF16 mode (the pair's and the MSA's: bindcraft2 keeps its MSA
// cotangent float; test-bf16 holds this one to autocast's level)
// dm, dp: the running gradients of the MSA and the pair, the block's output's in and its input's out (in place;
// bf16 in BF16 mode, where a stack keeps them so between blocks)
template <class PD>
inline void blockBackwardRun(Block& b, const BlockSave& s, const real* msaMask, const real* pairMask, PD* dm, PD* dp) {
  const int S = s.S, L = s.L, batch = s.batch, Cm = b.Cm, Cz = b.Cz;
  const size_t mr1 = (size_t)S * L, pr1 = (size_t)L * L;
  const size_t mr = (size_t)batch * mr1, pr = (size_t)batch * pr1;
  const size_t pbStride = batch > 1 ? pr1 : 0;
  constexpr bool BP = sizeof(PD) == 2;
  auto getP = [&](size_t n) { return reinterpret_cast<PD*>(BP ? (real*)bfGetT(n) : ARENA.get(n)); };
  auto cloneP = [&](const PD* x, size_t n) { PD* y = getP(n); GK(cudaMemcpyAsync(y, x, n * sizeof(PD), cudaMemcpyDeviceToDevice, STREAM)); return y; };
  // pair transition
  { Range r("bw.pairTrans"); transBackward(b.pairTrans, s.pairT, (const PD*)dp, dp, true); }
  // ending node: pair5 = pair4 + swap(attn(enXn))
  {
    Range r("bw.triEnd");
    Scratch scratch;
    PD* dupdT = getP(pr * Cz);
    swap01Batch(dp, dupdT, batch, L, L, Cz);
    dropout(b, DROP_TRI_END, dupdT, L, L, Cz, true, batch);
    real* dnb = ARENA.zeros(pr * 4);
    PD* dxn = getP(pr * Cz);
    attnBackward(b.triEnd.at, s.enA, s.pairMaskT, s.enNb, dupdT, dxn, dnb, false);
    PD* dx = getP(pr * Cz);
    lnBackwardPairBias(b.triEnd.qn, s.enQ, dxn, dx, pr, false, dnb, b.triEnd.feat2d, 4, pbStride);
    swap01Batch(dx, dp, batch, L, L, Cz, true);
  }
  // starting node
  {
    Range r("bw.triStart");
    Scratch scratch;
    real* dnb = ARENA.zeros(pr * 4);
    PD* dxn = getP(pr * Cz);
    const PD* dst = dp;
    if (b.dropout) { PD* t = cloneP(dp, pr * Cz); dropout(b, DROP_TRI_START, t, L, L, Cz, false, batch); dst = t; }
    attnBackward(b.triStart.at, s.stA, pairMask, s.stNb, dst, dxn, dnb, false);
    lnBackwardPairBias(b.triStart.qn, s.stQ, dxn, dp, pr, true, dnb, b.triStart.feat2d, 4, pbStride);
  }
  // triangle multiplications: pair3 = pair2 + tIn(pair2); pair2 = pc + tOut(pc)
  {
    Scratch scratch;
    const bool inPlace = BF16 && !b.dropout;
    PD* dpu = inPlace ? dp : cloneP(dp, pr * Cz);
    dropout(b, DROP_TRI_IN, dpu, L, L, Cz, false, batch);
    { Range r("bw.triIn"); triMulBackward(b.triIn, s.tIn, pairMask, dpu, dp); }
    Range r("bw.triOut");
    if (!inPlace) dpu = cloneP(dp, pr * Cz);
    dropout(b, DROP_TRI_OUT, dpu, L, L, Cz, false, batch);
    triMulBackward(b.triOut, s.tOut, pairMask, dpu, dp);
  }
  if (!b.opmFirst) opmBackward(b.opm, s.opm, msaMask, dp, dm);
  // MSA transition: msa3 = msa2 + T(msa2)
  { Range r("bw.msaTrans"); transBackward(b.msaTrans, s.msaT, dm, dm, true); }
  // column attention: msa2 = msa1 + swap(col(swap(msa1)))
  {
    Scratch scratch;
    Range r("bw.col");
    PD* dupdT = getP(mr * Cm);
    swap01Batch(dm, dupdT, batch, S, L, Cm);
    PD* dx = getP(mr * Cm);
    if (!b.extra) {
      PD* dxn = getP(mr * Cm);
      attnBackward(b.col.at, s.colA, s.colMask, nullptr, (const PD*)dupdT, dxn, nullptr, false);
      lnBackward(b.col.qn, s.colQ, (const PD*)dxn, dx, mr, false);
    } else {
      real* dxn = ARENA.get(mr * Cm);
      const real* du;
      if constexpr (BP) { real* t = ARENA.get(mr * Cm); fromP(dupdT, t, mr * Cm); du = t; } else du = dupdT;
      gaBackward(b.colg.at, s.colG, s.colMask, du, dxn, false);
      lnBackward(b.colg.qn, s.colQ, dxn, dx, mr, false);
    }
    swap01Batch(dx, dm, batch, L, S, Cm, true);
  }
  // row attention: msa1 = msa + row(LN(msa), bias(LN(pair1)))
  {
    Scratch scratch;
    Range r("bw.row");
    real* dnb = ARENA.zeros(pr * 8);
    PD* dxn = getP(mr * Cm);
    const PD* drow = dm;
    if (b.dropout) { PD* t = cloneP(dm, mr * Cm); dropout(b, DROP_ROW, t, S, L, Cm, false, batch); drow = t; }
    attnBackward(b.row.at, s.rowA, msaMask, s.rowNb, drow, dxn, dnb, false);
    lnBackward(b.row.qn, s.rowQ, (const PD*)dxn, dm, mr, true);
    lnBackwardPairBias(b.row.pn, s.rowP, (const real*)nullptr, dp, pr, true, dnb, b.row.feat2d, 8, pbStride);
  }
  if (b.opmFirst) { Range r("bw.opm"); opmBackward(b.opm, s.opm, msaMask, dp, dm); }
}
template <class PD>
inline void blockBackwardT(Block& b, const BlockSave& s, const real* msaMask, const real* pairMask,
                           const real* dmsaOut, const real* dpairOut, real* dmsa, real* dpair) {
  const size_t mr = (size_t)s.batch * s.S * s.L, pr = (size_t)s.batch * s.L * s.L;
  constexpr bool BP = sizeof(PD) == 2;
  auto getP = [&](size_t n) { return reinterpret_cast<PD*>(BP ? (real*)bfGetT(n) : ARENA.get(n)); };
  PD* dp = getP(pr * b.Cz);
  toP(dpairOut, dp, pr * b.Cz);
  PD* dm = getP(mr * b.Cm);
  toP(dmsaOut, dm, mr * b.Cm);
  blockBackwardRun(b, s, msaMask, pairMask, dm, dp);
  fromP(dm, dmsa, mr * b.Cm);
  fromP(dp, dpair, pr * b.Cz);
}
// dmsaOut, dpairOut -> dmsa, dpair (written). Every parameter gradient accumulates.
inline void blockBackward(Block& b, const BlockSave& s, const real* msaMask, const real* pairMask,
                          const real* dmsaOut, const real* dpairOut, real* dmsa, real* dpair) {
#ifndef GRAD_F64
  if (BF16) { blockBackwardT<bf>(b, s, msaMask, pairMask, dmsaOut, dpairOut, dmsa, dpair); return; }
#endif
  blockBackwardT<real>(b, s, msaMask, pairMask, dmsaOut, dpairOut, dmsa, dpair);
}

// Submodule-level rematerializing backward: saves ONLY residual boundaries (pair1..pair5, msa1..msa3)
// in LIFO ARENA order, then replays and backpropagates ONE submodule at a time and rewinds ARENA
// after each submodule. Cuts single-block peak VRAM ~5-6x (~20 GiB -> ~3.5 GiB at L=1024).
template <class T, class PD>
inline void blockBackwardRematT(Block& b, const real* msa0, const real* pair0, const real* msaMask,
                                const real* pairMask, PD* dm, PD* dp, int S, int L, int batch = 1) {
  const int Cm = b.Cm, Cz = b.Cz;
  const size_t mr1 = (size_t)S * L, pr1 = (size_t)L * L;
  const size_t mr = (size_t)batch * mr1, pr = (size_t)batch * pr1;
  const int rowBdiv = batch > 1 ? S : 0;
  const int triBdiv = batch > 1 ? L : 0;
  const size_t pbStride = batch > 1 ? pr1 : 0;
  constexpr bool BP = sizeof(PD) == 2;
  const bool tr = BF16;
  auto getP = [&](size_t n) { return reinterpret_cast<PD*>(BP ? (real*)bfGetT(n) : ARENA.get(n)); };
  auto cloneP = [&](const PD* x, size_t n) {
    PD* y = getP(n);
    GK(cudaMemcpyAsync(y, x, n * sizeof(PD), cudaMemcpyDeviceToDevice, STREAM));
    return y;
  };
  {
    const bool f = BF16;
    b.col.qn.saveBf = b.colg.qn.saveBf = b.triStart.qn.saveBf = b.triEnd.qn.saveBf = f;
    b.msaTrans.ln.saveBf = b.pairTrans.ln.saveBf = b.triOut.lnIn.saveBf = b.triIn.lnIn.saveBf = f;
    b.row.pn.saveBf = f && b.opmFirst;
    b.opm.ln.saveBf = f && !b.opmFirst;
  }

  Scratch outer;
  const Arena::Mark mark0 = ARENA.mark();
  real* pair1 = const_cast<real*>(pair0);
  if (b.opmFirst) {
    pair1 = ARENA.get(pr * Cz);
    GK(cudaMemcpyAsync(pair1, pair0, pr * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    Scratch sc;
    (void)opmForward(b.opm, msa0, msaMask, pair1, S, L, batch);
  }

  const Arena::Mark markM1 = ARENA.mark();
  T* msa1 = arenaGetT<T>(mr * Cm);
  {
    Scratch sc;
    real* rowXn = ARENA.get(mr * Cm);
    (void)lnForward(b.row.qn, msa0, rowXn, mr);
    real* rowNb = ARENA.get(pr * 8);
#ifndef GRAD_F64
    if (BF16 && Cz == 128) {
      (void)lnForwardPairBiasBf<8>(b.row.pn, pair1, b.row.feat2d.w, pairMask, nullptr, rowNb, pr, 0, batch);
    } else
#endif
    {
      real* rowPn = ARENA.get(pr * Cz);
      (void)lnForward(b.row.pn, pair1, rowPn, pr);
      pairBias(rowPn, b.row.feat2d.w, rowNb, L, Cz, 8, batch);
      addMaskBiasK<<<blocks(pr * 8), 256, 0, STREAM>>>(rowNb, pairMask, 8, pr1, batch);
    }
    real* upd = ARENA.get(mr * Cm);
    (void)attnForward(b.row.at, rowXn, msaMask, rowNb, upd, batch * S, L, rowBdiv);
    dropout(b, DROP_ROW, upd, S, L, Cm, false, batch);
    resAdd(msa1, msa0, upd, mr * Cm);
  }

  const Arena::Mark markM2 = ARENA.mark();
  T* msa2 = arenaGetT<T>(mr * Cm);
  {
    Scratch sc;
    T* colX = msa1;
    if (!tr) { colX = arenaGetT<T>(mr * Cm); swap01Batch(msa1, colX, batch, S, L, Cm); }
    real* colMask = ARENA.get(mr);
    transposeBatch(msaMask, colMask, batch, S, L);
    real* colXn = ARENA.get(mr * Cm);
    real* updT = ARENA.get(mr * Cm);
    if (!b.extra) {
      (void)lnForward(b.col.qn, colX, colXn, mr, tr ? S : 0, batch);
      (void)attnForward(b.col.at, colXn, colMask, nullptr, updT, batch * L, S);
    } else {
      (void)lnForward(b.colg.qn, colX, colXn, mr, tr ? S : 0, batch);
      (void)gaForward(b.colg.at, colXn, colMask, updT, batch * L, S);
    }
    resSwapAdd(updT, msa2, L, S, Cm, msa1, batch);
  }

  const Arena::Mark markM3 = ARENA.mark();
  T* msa3 = arenaGetT<T>(mr * Cm);
  {
    Scratch sc;
    real* upd = ARENA.get(mr * Cm);
    (void)transForward(b.msaTrans, msa2, upd, mr);
    resAdd(msa3, msa2, upd, mr * Cm);
  }

  const Arena::Mark markPc = ARENA.mark();
  real* pc = pair1;
  if (!b.opmFirst) {
    pc = ARENA.get(pr * Cz);
    GK(cudaMemcpyAsync(pc, pair1, pr * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    Scratch sc;
    (void)opmForward(b.opm, msa3, msaMask, pc, S, L, batch);
  }

  const Arena::Mark markP2 = ARENA.mark();
  T* pair2 = arenaGetT<T>(pr * Cz);
  auto makeTriResidRemat = [&](const real* in, DropMod m) -> Resid {
    Resid rs{};
    rs.in = in;
    if (b.dropout) {
      rs.perRow = (m != DROP_TRI_END);
      rs.rate = 0.25f;
      rs.hashDrop = true;
      rs.dropSeed = mix64(b.dropSeed * 8 + m);
      rs.dropSeedPtr = b.dropSeedPtr;
      rs.dropSalt = b.dropSalt;
      rs.dropMod = (unsigned long long)m;
    }
    return rs;
  };
  const bool canFusedTriResidR = BF16 && sizeof(T) == 4 && (Cz % 4 == 0) &&
                                 !(((uintptr_t)pc | (uintptr_t)pair2) & 15);
  {
    Scratch sc;
    if (canFusedTriResidR) {
      (void)triMulForward(b.triOut, pc, pairMask, reinterpret_cast<real*>(pair2), L, makeTriResidRemat(pc, DROP_TRI_OUT), batch);
    } else {
      real* pu = ARENA.get(pr * Cz);
      (void)triMulForward(b.triOut, pc, pairMask, pu, L, Resid{}, batch);
      dropout(b, DROP_TRI_OUT, pu, L, L, Cz, false, batch);
      resAdd(pair2, pc, pu, pr * Cz);
    }
  }

  const Arena::Mark markP3 = ARENA.mark();
  T* pair3 = arenaGetT<T>(pr * Cz);
  {
    Scratch sc;
    if (canFusedTriResidR && !((uintptr_t)pair3 & 15)) {
      (void)triMulForward(b.triIn, pair2, pairMask, reinterpret_cast<real*>(pair3), L,
                          makeTriResidRemat(reinterpret_cast<const real*>(pair2), DROP_TRI_IN), batch);
    } else {
      real* pu = ARENA.get(pr * Cz);
      (void)triMulForward(b.triIn, pair2, pairMask, pu, L, Resid{}, batch);
      dropout(b, DROP_TRI_IN, pu, L, L, Cz, false, batch);
      resAdd(pair3, pair2, pu, pr * Cz);
    }
  }

  const Arena::Mark markP4 = ARENA.mark();
  T* pair4 = arenaGetT<T>(pr * Cz);
  {
    Scratch sc;
    real* stNb = ARENA.get(pr * 4);
    real* pu = ARENA.get(pr * Cz);
#ifndef GRAD_F64
    if (BF16 && Cz == 128) {
      bf* stXb = bfGet(pr * Cz);
      (void)lnForwardPairBiasBf<4>(b.triStart.qn, pair3, b.triStart.feat2d.w, nullptr, stXb, stNb, pr, 0, batch);
      (void)attnForwardBfPreBf(b.triStart.at, stXb, pairMask, stNb, pu, batch * L, L, triBdiv);
    } else
#endif
    {
      real* stXn = ARENA.get(pr * Cz);
      (void)lnForward(b.triStart.qn, pair3, stXn, pr);
      pairBias(stXn, b.triStart.feat2d.w, stNb, L, Cz, 4, batch);
      (void)attnForward(b.triStart.at, stXn, pairMask, stNb, pu, batch * L, L, triBdiv);
    }
    dropout(b, DROP_TRI_START, pu, L, L, Cz, false, batch);
    resAdd(pair4, pair3, pu, pr * Cz);
  }

  const Arena::Mark markP5 = ARENA.mark();
  T* pair5 = arenaGetT<T>(pr * Cz);
  {
    Scratch sc;
    T* enX = pair4;
    if (!tr) { enX = arenaGetT<T>(pr * Cz); swap01Batch(pair4, enX, batch, L, L, Cz); }
    real* pairMaskT = ARENA.get(pr);
    transposeBatch(pairMask, pairMaskT, batch, L, L);
    real* enNb = ARENA.get(pr * 4);
    real* pu = ARENA.get(pr * Cz);
#ifndef GRAD_F64
    if (BF16 && Cz == 128) {
      bf* enXb = bfGet(pr * Cz);
      (void)lnForwardPairBiasBf<4>(b.triEnd.qn, enX, b.triEnd.feat2d.w, nullptr, enXb, enNb, pr, tr ? L : 0, batch);
      (void)attnForwardBfPreBf(b.triEnd.at, enXb, pairMaskT, enNb, pu, batch * L, L, triBdiv);
    } else
#endif
    {
      real* enXn = ARENA.get(pr * Cz);
      (void)lnForward(b.triEnd.qn, enX, enXn, pr, tr ? L : 0, batch);
      pairBias(enXn, b.triEnd.feat2d.w, enNb, L, Cz, 4, batch);
      (void)attnForward(b.triEnd.at, enXn, pairMaskT, enNb, pu, batch * L, L, triBdiv);
    }
    dropout(b, DROP_TRI_END, pu, L, L, Cz, true, batch);
    resSwapAdd(pu, pair5, L, L, Cz, pair4, batch);
  }

  // --- Reverse submodule replay + backward with LIFO boundary release ---
  // 1. Pair transition (remat skips l2 GEMM since transBackward only reads ln, xn, h)
  {
    Range r("bw.pairTrans");
    Scratch sc;
    TransSave pairT = transForwardRematOnly(b.pairTrans, pair5, pr);
    transBackward(b.pairTrans, pairT, (const PD*)dp, dp, true);
  }
  ARENA.rewind(markP5);

  // 2. Triangle attention ending node
  {
    Range r("bw.triEnd");
    Scratch sc;
    T* enX = pair4;
    if (!tr) { enX = arenaGetT<T>(pr * Cz); swap01Batch(pair4, enX, batch, L, L, Cz); }
    real* pairMaskT = ARENA.get(pr);
    transposeBatch(pairMask, pairMaskT, batch, L, L);
    real* enNb = ARENA.get(pr * 4);
    real* pu = ARENA.get(pr * Cz);
    LnSave enQ{};
    AttnSave enA{};
#ifndef GRAD_F64
    if (BF16 && Cz == 128) {
      bf* enXb = bfGet(pr * Cz);
      enQ = lnForwardPairBiasBf<4>(b.triEnd.qn, enX, b.triEnd.feat2d.w, nullptr, enXb, enNb, pr, tr ? L : 0, batch);
      enA = attnForwardBfPreBf(b.triEnd.at, enXb, pairMaskT, enNb, pu, batch * L, L, triBdiv);
    } else
#endif
    {
      real* enXn = ARENA.get(pr * Cz);
      enQ = lnForward(b.triEnd.qn, enX, enXn, pr, tr ? L : 0, batch);
      pairBias(enXn, b.triEnd.feat2d.w, enNb, L, Cz, 4, batch);
      enA = attnForward(b.triEnd.at, enXn, pairMaskT, enNb, pu, batch * L, L, triBdiv);
    }

    PD* dupdT = getP(pr * Cz);
    swap01Batch(dp, dupdT, batch, L, L, Cz);
    dropout(b, DROP_TRI_END, dupdT, L, L, Cz, true, batch);
    real* dnb = ARENA.zeros(pr * 4);
    PD* dxn = getP(pr * Cz);
    attnBackward(b.triEnd.at, enA, pairMaskT, enNb, dupdT, dxn, dnb, false);
    PD* dx = getP(pr * Cz);
    lnBackwardPairBias(b.triEnd.qn, enQ, dxn, dx, pr, false, dnb, b.triEnd.feat2d, 4, pbStride);
    swap01Batch(dx, dp, batch, L, L, Cz, true);
  }
  ARENA.rewind(markP4);

  // 3. Triangle attention starting node
  {
    Range r("bw.triStart");
    Scratch sc;
    real* stNb = ARENA.get(pr * 4);
    real* pu = ARENA.get(pr * Cz);
    LnSave stQ{};
    AttnSave stA{};
#ifndef GRAD_F64
    if (BF16 && Cz == 128) {
      bf* stXb = bfGet(pr * Cz);
      stQ = lnForwardPairBiasBf<4>(b.triStart.qn, pair3, b.triStart.feat2d.w, nullptr, stXb, stNb, pr, 0, batch);
      stA = attnForwardBfPreBf(b.triStart.at, stXb, pairMask, stNb, pu, batch * L, L, triBdiv);
    } else
#endif
    {
      real* stXn = ARENA.get(pr * Cz);
      stQ = lnForward(b.triStart.qn, pair3, stXn, pr);
      pairBias(stXn, b.triStart.feat2d.w, stNb, L, Cz, 4, batch);
      stA = attnForward(b.triStart.at, stXn, pairMask, stNb, pu, batch * L, L, triBdiv);
    }

    real* dnb = ARENA.zeros(pr * 4);
    PD* dxn = getP(pr * Cz);
    const PD* dst = dp;
    if (b.dropout) { PD* t = cloneP(dp, pr * Cz); dropout(b, DROP_TRI_START, t, L, L, Cz, false, batch); dst = t; }
    attnBackward(b.triStart.at, stA, pairMask, stNb, dst, dxn, dnb, false);
    lnBackwardPairBias(b.triStart.qn, stQ, dxn, dp, pr, true, dnb, b.triStart.feat2d, 4, pbStride);
  }
  ARENA.rewind(markP3);

  // 4. Triangle multiplication incoming
  {
    Range r("bw.triIn");
    Scratch sc;
    real* pu = ARENA.get(pr * Cz);
    TriMulSave tIn = triMulForward(b.triIn, pair2, pairMask, pu, L, Resid{}, batch);
    const bool inPlace = BF16 && !b.dropout;
    PD* dpu = inPlace ? dp : cloneP(dp, pr * Cz);
    dropout(b, DROP_TRI_IN, dpu, L, L, Cz, false, batch);
    triMulBackward(b.triIn, tIn, pairMask, dpu, dp);
  }
  ARENA.rewind(markP2);

  // 5. Triangle multiplication outgoing
  {
    Range r("bw.triOut");
    Scratch sc;
    real* pu = ARENA.get(pr * Cz);
    TriMulSave tOut = triMulForward(b.triOut, pc, pairMask, pu, L, Resid{}, batch);
    const bool inPlace = BF16 && !b.dropout;
    PD* dpu = inPlace ? dp : cloneP(dp, pr * Cz);
    dropout(b, DROP_TRI_OUT, dpu, L, L, Cz, false, batch);
    triMulBackward(b.triOut, tOut, pairMask, dpu, dp);
  }

  // 6. Outer product mean (monomer order: after MSA stack)
  if (!b.opmFirst) {
    Range r("bw.opm");
    Scratch sc;
    real* pDummy = ARENA.zeros(pr * Cz);
    OpmSave opmS = opmForward(b.opm, msa3, msaMask, pDummy, S, L, batch);
    opmBackward(b.opm, opmS, msaMask, dp, dm);
  }
  ARENA.rewind(markPc);

  // 7. MSA transition (remat skips l2 GEMM since transBackward only reads ln, xn, h)
  {
    Range r("bw.msaTrans");
    Scratch sc;
    TransSave msaT = transForwardRematOnly(b.msaTrans, msa2, mr);
    transBackward(b.msaTrans, msaT, dm, dm, true);
  }
  ARENA.rewind(markM3);

  // 8. MSA column attention
  {
    Range r("bw.col");
    Scratch sc;
    T* colX = msa1;
    if (!tr) { colX = arenaGetT<T>(mr * Cm); swap01Batch(msa1, colX, batch, S, L, Cm); }
    real* colMask = ARENA.get(mr);
    transposeBatch(msaMask, colMask, batch, S, L);
    real* colXn = ARENA.get(mr * Cm);
    real* updT = ARENA.get(mr * Cm);
    PD* dupdT = getP(mr * Cm);
    swap01Batch(dm, dupdT, batch, S, L, Cm);
    PD* dx = getP(mr * Cm);
    if (!b.extra) {
      LnSave colQ = lnForward(b.col.qn, colX, colXn, mr, tr ? S : 0, batch);
      AttnSave colA = attnForward(b.col.at, colXn, colMask, nullptr, updT, batch * L, S);
      PD* dxn = getP(mr * Cm);
      attnBackward(b.col.at, colA, colMask, nullptr, (const PD*)dupdT, dxn, nullptr, false);
      lnBackward(b.col.qn, colQ, (const PD*)dxn, dx, mr, false);
    } else {
      LnSave colQ = lnForward(b.colg.qn, colX, colXn, mr, tr ? S : 0, batch);
      GaSave colG = gaForward(b.colg.at, colXn, colMask, updT, batch * L, S);
      real* dxn = ARENA.get(mr * Cm);
      const real* du;
      if constexpr (BP) { real* t = ARENA.get(mr * Cm); fromP(dupdT, t, mr * Cm); du = t; } else du = dupdT;
      gaBackward(b.colg.at, colG, colMask, du, dxn, false);
      lnBackward(b.colg.qn, colQ, dxn, dx, mr, false);
    }
    swap01Batch(dx, dm, batch, L, S, Cm, true);
  }
  ARENA.rewind(markM2);

  // 9. MSA row attention with pair bias
  {
    Range r("bw.row");
    Scratch sc;
    real* rowXn = ARENA.get(mr * Cm);
    LnSave rowQ = lnForward(b.row.qn, msa0, rowXn, mr);
    real* rowPn = ARENA.get(pr * Cz);
    LnSave rowP = lnForward(b.row.pn, pair1, rowPn, pr);
    real* rowNb = ARENA.get(pr * 8);
    pairBias(rowPn, b.row.feat2d.w, rowNb, L, Cz, 8, batch);
    addMaskBiasK<<<blocks(pr * 8), 256, 0, STREAM>>>(rowNb, pairMask, 8, pr1, batch);
    real* upd = ARENA.get(mr * Cm);
    AttnSave rowA = attnForward(b.row.at, rowXn, msaMask, rowNb, upd, batch * S, L, rowBdiv);

    real* dnb = ARENA.zeros(pr * 8);
    PD* dxn = getP(mr * Cm);
    const PD* drow = dm;
    if (b.dropout) { PD* t = cloneP(dm, mr * Cm); dropout(b, DROP_ROW, t, S, L, Cm, false, batch); drow = t; }
    attnBackward(b.row.at, rowA, msaMask, rowNb, drow, dxn, dnb, false);
    lnBackward(b.row.qn, rowQ, (const PD*)dxn, dm, mr, true);
    lnBackwardPairBias(b.row.pn, rowP, (const real*)nullptr, dp, pr, true, dnb, b.row.feat2d, 8, pbStride);
  }
  ARENA.rewind(markM1);

  // 10. Outer product mean (multimer order: before MSA stack)
  if (b.opmFirst) {
    Range r("bw.opm");
    Scratch sc;
    real* pDummy = ARENA.zeros(pr * Cz);
    OpmSave opmS = opmForward(b.opm, msa0, msaMask, pDummy, S, L, batch);
    opmBackward(b.opm, opmS, msaMask, dp, dm);
  }
  ARENA.rewind(mark0);
}

template <class PD>
inline void blockBackwardRemat(Block& b, const real* msa0, const real* pair0, const real* msaMask,
                               const real* pairMask, PD* dm, PD* dp, int S, int L, int batch = 1) {
#ifndef GRAD_F64
  if (BF16 && b.bf16Res && !b.extra) {
    blockBackwardRematT<bf, PD>(b, msa0, pair0, msaMask, pairMask, dm, dp, S, L, batch);
    return;
  }
#endif
  blockBackwardRematT<real, PD>(b, msa0, pair0, msaMask, pairMask, dm, dp, S, L, batch);
}

}  // namespace af2
}  // namespace grad

namespace grad {
namespace af2 {

// ---------------------------------------------------------------- a stack of blocks, rematerialised
// The forward keeps every block's INPUT (msa and pair, fp32) and nothing else; the backward replays block i's
// forward with its saves straight before block i's backward, and resets the arena after. Held: n block inputs plus
// ONE block's activations, for the price of one extra forward - AF2's own use_remat.
// KEEP TIERS (bindcraft2's): where the device has the room, the forward keeps the LAST blocks' whole saves - the
// first the backward reaches - and their backward runs on them with no replay. They live in the stack's own arena
// (`keep`, swapped in for those blocks' forwards), which a caller's Scratch around forward() cannot rewind. How many:
// keepBytes of saves, or by default what the device has free past one block's working set, measured on block 0.
// THE BF16 CARRY (BF16 mode, bf16Carry): the blocks' inputs kept in bf16 - half the stack's saved inputs - and every
// block, the first too, reads its input widened from that copy, so the forward and the backward's replay see the
// same numbers: the residual stream rounded to bf16 where one block hands it to the next (bindcraft2's bf16 chain at
// the block boundary; a pure-bf16 PyTorch block rounds it after every op). The output, msaIn/pairIn.back(), is float.
struct Stack {
  std::vector<Block> blocks;
  std::vector<real*> msaIn, pairIn;     // [n + 1]: block i's input (float; with the carry only the output, [n]), and the stack's output last
  int S = 0, L = 0, batch = 1;
  size_t keepBytes = SIZE_MAX;          // the kept saves' budget (SIZE_MAX: the free memory; 0: none, every block replays)
  bool bf16Carry = false;               // (BF16 mode only; off: at L 256 it is 1% slower and frees 1.4 of 3.1 GiB)
  bool subRemat = false;                // submodule-level remat inside each non-kept block (~5-6x lower peak ARENA)
  size_t ckptStride = 1;                // strided block checkpointing (1 = every block; >1 = 1 anchor per stride blocks)
  size_t activeStride = 1;              // stride latched in ensure()
  // each block's replay and backward captured as a CUDA graph and launched as one, the exec updated in place from
  // block to block (same kernels, other pointers): 2.6% of the stack's backward at L 256. Only on a capturable STREAM
  // - not the legacy default one.
  bool graphs = true;
  Arena keep;
  std::vector<BlockSave> kept;
  std::vector<Arena::Mark> keptAt;
  size_t firstKept = 0;                 // blocks [firstKept, n) kept by the last forward
  size_t keptBlocks() const { return blocks.size() - firstKept; }
  // GRADED KEEP (bindcraft2's per-tensor tiers, BF16): blocks [1, 1 + graded) of the replayed ones keep their four
  // attentions' outputs and lse in `keep`, so their replay skips the flash forwards - ~0.8 ms of a block's forward for
  // ~70 MB at L 256, about three times what a whole kept block buys a GB. Priced before the whole blocks.
  bool gradedKeep = true;
  size_t graded = 0;
  std::vector<bool> isGraded;
  static void attnRecord(Block& b, Arena* to) {
    for (Attention* a : {&b.row.at, &b.col.at, &b.triStart.at, &b.triEnd.at}) a->recordTo = to;
  }
  static void attnClear(Block& b) {
    for (Attention* a : {&b.row.at, &b.col.at, &b.triStart.at, &b.triEnd.at}) a->recordTo = nullptr, a->cachedO = a->cachedLse = nullptr, a->cachedCueq = false;
  }
  // the bytes a block's graded keep takes: four attentions' bf16 O and float lse (the extra stack's global column
  // attention keeps nothing)
  size_t gradedBytes(const Block& b) const {
    auto one = [](size_t rows, const Attention& a) { return rows * a.H * a.D * 2 + 2 * rows * a.H * sizeof(real); };
    const size_t mr = (size_t)batch * S * L, pr = (size_t)batch * L * L;
    return one(mr, b.row.at) + (b.extra ? 0 : one(mr, b.col.at)) + one(pr, b.triStart.at) + one(pr, b.triEnd.at);
  }
#ifndef GRAD_F64
  std::vector<bf*> msaInB, pairInB;     // the carry: block i's input in bf16 (or anchors when activeStride > 1)
  std::vector<bf*> winMsaB, winPairB;   // strided backward segment replay window in bf16 [activeStride]
  real *outM = nullptr, *outP = nullptr;   // a block's float output before it is narrowed into the next's input
  bool carry = false;
#else
  static constexpr bool carry = false;
#endif
  std::vector<real*> winMsaR, winPairR; // strided backward segment replay window in float [activeStride]
  size_t nm() const { return (size_t)batch * S * L * blocks[0].Cm; }
  size_t np() const { return (size_t)batch * L * L * 128; }
  size_t inputBytes() const {
    const size_t n = blocks.size();
    const size_t st = activeStride > 1 ? activeStride : 1;
    if (st > 1) {
      const size_t nAnchors = (n + st - 1) / st;
      const size_t slots = nAnchors + st;
      if (carry) {
        return 2 * (nm() + np()) * sizeof(real) + slots * (nm() + np()) * 2;
      }
      return (slots + 1) * (nm() + np()) * sizeof(real);
    }
    const size_t f = (size_t)(carry ? 2 : n + 1) * (nm() + np()) * sizeof(real);
    return carry ? f + n * (nm() + np()) * 2 : f;
  }
  void ensure(int S_, int L_, int batch_ = 1) {
    const size_t n = blocks.size();
    const size_t st = std::max<size_t>(1, std::min(ckptStride, n > 0 ? n : 1));
#ifndef GRAD_F64
    const bool c = BF16 && bf16Carry;
#else
    const bool c = false;
#endif
    if (S_ == S && L_ == L && batch_ == batch && !msaIn.empty() && c == carry && st == activeStride) return;
    if (STREAM) {   // (the buffers are allocated here, which a stream capture forbids: prepare first)
      cudaStreamCaptureStatus cs;
      GK(cudaStreamIsCapturing(STREAM, &cs));
      if (cs != cudaStreamCaptureStatusNone) {
        fprintf(stderr, "af2::Stack: S %d, L %d, B %d first seen inside a stream capture - call prepare(S, L, B) "
                "before capturing\n", S_, L_, batch_);
        exit(1);
      }
    }
    for (real* p : msaIn) if (p) GK(cudaFree(p));
    for (real* p : pairIn) if (p) GK(cudaFree(p));
    for (real* p : winMsaR) if (p) GK(cudaFree(p));
    for (real* p : winPairR) if (p) GK(cudaFree(p));
    winMsaR.clear(); winPairR.clear();
    msaIn.assign(n + 1, nullptr); pairIn.assign(n + 1, nullptr);
    S = S_; L = L_; batch = batch_;
    activeStride = st;
#ifndef GRAD_F64
    for (bf* p : msaInB) if (p) GK(cudaFree(p));
    for (bf* p : pairInB) if (p) GK(cudaFree(p));
    for (bf* p : winMsaB) if (p) GK(cudaFree(p));
    for (bf* p : winPairB) if (p) GK(cudaFree(p));
    msaInB.clear(); pairInB.clear(); winMsaB.clear(); winPairB.clear();
    if (outM) { GK(cudaFree(outM)); GK(cudaFree(outP)); outM = outP = nullptr; }
    carry = c;
    if (carry) {
      const size_t nSlots = st > 1 ? (n + st - 1) / st : n;
      msaInB.assign(nSlots, nullptr); pairInB.assign(nSlots, nullptr);
      for (size_t i = 0; i < nSlots; ++i) {
        GK(cudaMalloc(&msaInB[i], nm() * sizeof(bf)));
        GK(cudaMalloc(&pairInB[i], np() * sizeof(bf)));
      }
      if (st > 1) {
        winMsaB.assign(st, nullptr); winPairB.assign(st, nullptr);
        for (size_t k = 0; k < st; ++k) {
          GK(cudaMalloc(&winMsaB[k], nm() * sizeof(bf)));
          GK(cudaMalloc(&winPairB[k], np() * sizeof(bf)));
        }
      }
      GK(cudaMalloc(&outM, nm() * sizeof(real))); GK(cudaMalloc(&outP, np() * sizeof(real)));
      GK(cudaMalloc(&msaIn[n], nm() * sizeof(real))); GK(cudaMalloc(&pairIn[n], np() * sizeof(real)));
      return;
    }
#endif
    if (st > 1) {
      const size_t nAnchors = (n + st - 1) / st;
      for (size_t a = 0; a < nAnchors; ++a) {
        GK(cudaMalloc(&msaIn[a], nm() * sizeof(real)));
        GK(cudaMalloc(&pairIn[a], np() * sizeof(real)));
      }
      winMsaR.assign(st, nullptr); winPairR.assign(st, nullptr);
      for (size_t k = 0; k < st; ++k) {
        GK(cudaMalloc(&winMsaR[k], nm() * sizeof(real)));
        GK(cudaMalloc(&winPairR[k], np() * sizeof(real)));
      }
      GK(cudaMalloc(&msaIn[n], nm() * sizeof(real)));
      GK(cudaMalloc(&pairIn[n], np() * sizeof(real)));
      return;
    }
    for (size_t i = 0; i <= n; ++i) {
      GK(cudaMalloc(&msaIn[i], nm() * sizeof(real)));
      GK(cudaMalloc(&pairIn[i], np() * sizeof(real)));
    }
  }
  void releaseBuffers() {
    for (real* p : msaIn) if (p) GK(cudaFree(p));
    for (real* p : pairIn) if (p) GK(cudaFree(p));
    for (real* p : winMsaR) if (p) GK(cudaFree(p));
    for (real* p : winPairR) if (p) GK(cudaFree(p));
    msaIn.clear(); pairIn.clear(); winMsaR.clear(); winPairR.clear();
#ifndef GRAD_F64
    for (bf* p : msaInB) if (p) GK(cudaFree(p));
    for (bf* p : pairInB) if (p) GK(cudaFree(p));
    for (bf* p : winMsaB) if (p) GK(cudaFree(p));
    for (bf* p : winPairB) if (p) GK(cudaFree(p));
    msaInB.clear(); pairInB.clear(); winMsaB.clear(); winPairB.clear();
    if (outM) { GK(cudaFree(outM)); outM = nullptr; }
    if (outP) { GK(cudaFree(outP)); outP = nullptr; }
    carry = false;
#endif
    kept.clear(); keptAt.clear(); isGraded.clear();
    firstKept = 0; graded = 0;
    activeStride = 1;
    S = 0; L = 0; batch = 1;
    keep.unmapPhysical();
  }
  // block i's input as the forward and the replay both read it: in place, or widened from its bf16 copy into the
  // arena in use (the keep arena for a kept block, whose saves point at it)
  void input(size_t i, const real*& m, const real*& p) {
#ifndef GRAD_F64
    if (carry) {
      real *a = ARENA.get(nm()), *b = ARENA.get(np());
      fromP(msaInB[i], a, nm()); fromP(pairInB[i], b, np());
      m = a; p = b;
      return;
    }
#endif
    m = msaIn[i]; p = pairIn[i];
  }
  // block i's forward, its output into the next block's input (narrowed, with the carry)
  BlockSave run(size_t i, const real* msaMask, const real* pairMask) {
    const size_t n = blocks.size();
    const real *m, *p;
    input(i, m, p);
    if (!carry || i + 1 == n) return blockForward(blocks[i], m, p, msaMask, pairMask, msaIn[i + 1], pairIn[i + 1], S, L, batch);
#ifndef GRAD_F64
    BlockSave s = blockForward(blocks[i], m, p, msaMask, pairMask, outM, outP, S, L, batch);
    toBf(outM, msaInB[i + 1], nm()); toBf(outP, pairInB[i + 1], np());
    return s;
#else
    return BlockSave{};
#endif
  }
  void runNoSave(size_t i, const real* msaMask, const real* pairMask) {
    const size_t n = blocks.size();
    const real *m, *p;
    input(i, m, p);
    if (!carry || i + 1 == n) {
      blockForwardNoSave(blocks[i], m, p, msaMask, pairMask, msaIn[i + 1], pairIn[i + 1], S, L, batch);
      return;
    }
#ifndef GRAD_F64
    blockForwardNoSave(blocks[i], m, p, msaMask, pairMask, outM, outP, S, L, batch);
    toBf(outM, msaInB[i + 1], nm()); toBf(outP, pairInB[i + 1], np());
#endif
  }
  // msa/pair -> msaIn.back()/pairIn.back()
  void forward(const real* msa, const real* pair, const real* msaMask, const real* pairMask, int S_, int L_, int batch_ = 1) {
    ensure(S_, L_, batch_);
    const size_t n = blocks.size();
    keep.reset();
    kept.assign(n, BlockSave{}); keptAt.assign(n, Arena::Mark{});
    firstKept = n;
    graded = 0;
    isGraded.assign(n, false);
    for (Block& b : blocks) attnClear(b);

    // Strided block checkpointing path (activeStride > 1): store 1 anchor every activeStride blocks,
    // running every block with submodule-level Scratch scopes (zero full-block ARENA spike).
    if (activeStride > 1) {
#ifndef GRAD_F64
      if (carry) {
        toBf(msa, msaInB[0], nm()); toBf(pair, pairInB[0], np());
        GK(cudaMemcpyAsync(winMsaB[0], msaInB[0], nm() * sizeof(bf), cudaMemcpyDeviceToDevice, STREAM));
        GK(cudaMemcpyAsync(winPairB[0], pairInB[0], np() * sizeof(bf), cudaMemcpyDeviceToDevice, STREAM));
        for (size_t i = 0; i < n; ++i) {
          Scratch sc;
          real* mCur = ARENA.get(nm());
          real* pCur = ARENA.get(np());
          fromP(winMsaB[0], mCur, nm());
          fromP(winPairB[0], pCur, np());
          if (i + 1 == n) {
            blockForwardNoSave(blocks[i], mCur, pCur, msaMask, pairMask, msaIn[n], pairIn[n], S, L, batch);
          } else {
            blockForwardNoSave(blocks[i], mCur, pCur, msaMask, pairMask, outM, outP, S, L, batch);
            toBf(outM, winMsaB[0], nm());
            toBf(outP, winPairB[0], np());
            if ((i + 1) % activeStride == 0) {
              const size_t anc = (i + 1) / activeStride;
              GK(cudaMemcpyAsync(msaInB[anc], winMsaB[0], nm() * sizeof(bf), cudaMemcpyDeviceToDevice, STREAM));
              GK(cudaMemcpyAsync(pairInB[anc], winPairB[0], np() * sizeof(bf), cudaMemcpyDeviceToDevice, STREAM));
            }
          }
        }
        return;
      }
#endif
      GK(cudaMemcpyAsync(msaIn[0], msa, nm() * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      GK(cudaMemcpyAsync(pairIn[0], pair, np() * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      GK(cudaMemcpyAsync(winMsaR[0], msa, nm() * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      GK(cudaMemcpyAsync(winPairR[0], pair, np() * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      for (size_t i = 0; i < n; ++i) {
        Scratch sc;
        real* mIn = winMsaR[i & 1];
        real* pIn = winPairR[i & 1];
        real* mDst = (i + 1 == n) ? msaIn[n] : winMsaR[(i + 1) & 1];
        real* pDst = (i + 1 == n) ? pairIn[n] : winPairR[(i + 1) & 1];
        blockForwardNoSave(blocks[i], mIn, pIn, msaMask, pairMask, mDst, pDst, S, L, batch);
        if (i + 1 < n && (i + 1) % activeStride == 0) {
          const size_t anc = (i + 1) / activeStride;
          GK(cudaMemcpyAsync(msaIn[anc], mDst, nm() * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
          GK(cudaMemcpyAsync(pairIn[anc], pDst, np() * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
        }
      }
      return;
    }

#ifndef GRAD_F64
    if (carry) { toBf(msa, msaInB[0], nm()); toBf(pair, pairInB[0], np()); }
    else
#endif
    {
      GK(cudaMemcpyAsync(msaIn[0], msa, nm() * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      GK(cudaMemcpyAsync(pairIn[0], pair, np() * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    }
    size_t K = 0;
    for (size_t i = 0; i < n; ++i) {
      if (i >= 1 && i <= graded && i < n - K) {   // a graded block: its attentions' outputs into `keep`
        Scratch sc;
        keptAt[i] = keep.mark();
        isGraded[i] = true;
        attnRecord(blocks[i], &keep);
        run(i, msaMask, pairMask);
        for (Attention* a : {&blocks[i].row.at, &blocks[i].col.at, &blocks[i].triStart.at, &blocks[i].triEnd.at})
          a->recordTo = nullptr;
        continue;
      }
      if (i >= n - K) {   // a kept block: its saves (and its widened input) into `keep`
        std::swap(ARENA, keep);
        keptAt[i] = ARENA.mark();
        kept[i] = run(i, msaMask, pairMask);
        std::swap(ARENA, keep);
        continue;
      }
      Scratch sc;          // (a scope, not a reset: a caller's saves in the arena outlive the stack)
      if (i > 0 || keepBytes == 0) {
        if (subRemat || keepBytes == 0) runNoSave(i, msaMask, pairMask);
        else run(i, msaMask, pairMask);
        continue;
      }
      // block 0 sizes the tiers: its saves' bytes, and its forward's working set as the backward's stand-in
      const Arena::Mark m = ARENA.mark();
      const size_t high = ARENA.high;
      ARENA.high = ARENA.used;
      run(i, msaMask, pairMask);
      const size_t save = ARENA.used - m.used, peak = ARENA.high - m.used;
      ARENA.high = std::max(high, ARENA.high);
      size_t budget = keepBytes;
      if (budget == SIZE_MAX) {
        size_t fr = 0, tot = 0;
        GK(cudaMemGetInfo(&fr, &tot));
        // the keep arena grows into what is free (and its own chunks); the backward's working set - one block's
        // replay and backward - comes out of the main arena's spare chunks first and what is free after
        const size_t spare = ARENA.held() - m.used, have = fr + keep.held();
        const size_t need = (size_t)(1.5 * peak) + ((size_t)1 << 30);   // (one block's backward, cuBLAS, slack)
        const size_t reserve = need > spare ? need - spare : 0;
        budget = have > reserve ? have - reserve : 0;
      }
      const size_t whole = save + save / 6 + (16u << 20);   // (an arena chunk's tail is lost: 14% measured)
      size_t g = 0;
#ifndef GRAD_F64
      if (BF16 && gradedKeep && save) g = gradedBytes(blocks[0]) + gradedBytes(blocks[0]) / 6 + (4u << 20);
#endif
      if (!save) K = 0;
      else if (!g) K = std::min(n - 1, budget / whole);
      else if (budget >= (n - 1) * g) {   // every replayed block graded, then as many whole blocks as the rest buys
        K = std::min(n - 1, (budget - (n - 1) * g) / (whole - g));
        graded = n - 1 - K;
      } else { K = 0; graded = budget / g; }
      firstKept = n - K;
    }
  }
  // block i's saves for its backward: kept, or replayed into the scratch the caller holds
  BlockSave saves(size_t i, const real* msaMask, const real* pairMask) {
    if (i >= firstKept) return kept[i];
#ifndef GRAD_F64
    if (carry) {
      const real *m, *p;
      input(i, m, p);
      return blockForward(blocks[i], m, p, msaMask, pairMask, outM, outP, S, L, batch);
    }
#endif
    return blockForward(blocks[i], msaIn[i], pairIn[i], msaMask, pairMask, scratchM, scratchP, S, L, batch);
  }
  real *scratchM = nullptr, *scratchP = nullptr;
  void prepare(int S_, int L_, int batch_ = 1) {
    ensure(S_, L_, batch_);
    if (!keep.base && keep.chunks.empty()) keep.growable();
#ifndef GRAD_F64
    ltWorkspace();
#endif
  }
  void forwardOnly(const real* msa, const real* pair, const real* msaMask, const real* pairMask, int S_, int L_,
                   int batch_ = 1) {
    const size_t kb = keepBytes;
    keepBytes = 0;
    forward(msa, pair, msaMask, pairMask, S_, L_, batch_);
    keepBytes = kb;
  }
  void forwardPingPong(const real* msa, const real* pair, const real* msaMask, const real* pairMask,
                       real* msaOut, real* pairOut, int S_, int L_, int batch_ = 1) {
    const size_t n = blocks.size();
    const size_t mr = (size_t)batch_ * S_ * L_ * blocks[0].Cm;
    const size_t pr = (size_t)batch_ * L_ * L_ * 128;
    if (n == 0) {
      GK(cudaMemcpyAsync(msaOut, msa, mr * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      GK(cudaMemcpyAsync(pairOut, pair, pr * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      return;
    }
    Scratch outer;
    real* mBuf[2] = {ARENA.get(mr), n > 1 ? ARENA.get(mr) : msaOut};
    real* pBuf[2] = {ARENA.get(pr), n > 1 ? ARENA.get(pr) : pairOut};
    GK(cudaMemcpyAsync(mBuf[0], msa, mr * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    GK(cudaMemcpyAsync(pBuf[0], pair, pr * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    for (size_t i = 0; i < n; ++i) {
      Scratch sc;
      const real* mIn = mBuf[i & 1];
      const real* pIn = pBuf[i & 1];
      real* mDst = (i + 1 == n) ? msaOut : mBuf[(i + 1) & 1];
      real* pDst = (i + 1 == n) ? pairOut : pBuf[(i + 1) & 1];
      blockForwardNoSave(blocks[i], mIn, pIn, msaMask, pairMask, mDst, pDst, S_, L_, batch_);
    }
  }
  void backward(const real* msaMask, const real* pairMask, real* dmsa, real* dpair) {
    const size_t n = blocks.size();
    if (activeStride > 1) {
      const size_t nAnchors = (n + activeStride - 1) / activeStride;
#ifndef GRAD_F64
      if (BF16) {
        bf *bm, *bp;
        GK(cudaMallocAsync(&bm, nm() * sizeof(bf), STREAM));
        GK(cudaMallocAsync(&bp, np() * sizeof(bf), STREAM));
        toBf(dmsa, bm, nm()); toBf(dpair, bp, np());
        for (size_t seg = nAnchors; seg-- > 0;) {
          const size_t segStart = seg * activeStride;
          const size_t segEnd = std::min(n, segStart + activeStride);
          const size_t segLen = segEnd - segStart;
          if (carry) {
            GK(cudaMemcpyAsync(winMsaB[0], msaInB[seg], nm() * sizeof(bf), cudaMemcpyDeviceToDevice, STREAM));
            GK(cudaMemcpyAsync(winPairB[0], pairInB[seg], np() * sizeof(bf), cudaMemcpyDeviceToDevice, STREAM));
            for (size_t k = 0; k + 1 < segLen; ++k) {
              Scratch sc;
              real* mCur = ARENA.get(nm());
              real* pCur = ARENA.get(np());
              fromP(winMsaB[k], mCur, nm());
              fromP(winPairB[k], pCur, np());
              blockForwardNoSave(blocks[segStart + k], mCur, pCur, msaMask, pairMask, outM, outP, S, L, batch);
              toBf(outM, winMsaB[k + 1], nm());
              toBf(outP, winPairB[k + 1], np());
            }
            for (size_t k = segLen; k-- > 0;) {
              Scratch sc;
              real* mCur = ARENA.get(nm());
              real* pCur = ARENA.get(np());
              fromP(winMsaB[k], mCur, nm());
              fromP(winPairB[k], pCur, np());
              blockBackwardRemat<bf>(blocks[segStart + k], mCur, pCur, msaMask, pairMask, bm, bp, S, L, batch);
            }
          } else {
            GK(cudaMemcpyAsync(winMsaR[0], msaIn[seg], nm() * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
            GK(cudaMemcpyAsync(winPairR[0], pairIn[seg], np() * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
            for (size_t k = 0; k + 1 < segLen; ++k) {
              Scratch sc;
              blockForwardNoSave(blocks[segStart + k], winMsaR[k], winPairR[k], msaMask, pairMask,
                                 winMsaR[k + 1], winPairR[k + 1], S, L, batch);
            }
            for (size_t k = segLen; k-- > 0;) {
              Scratch sc;
              blockBackwardRemat<bf>(blocks[segStart + k], winMsaR[k], winPairR[k], msaMask, pairMask, bm, bp, S, L, batch);
            }
          }
        }
        firstKept = n;
        fromP(bm, dmsa, nm()); fromP(bp, dpair, np());
        GK(cudaFreeAsync(bm, STREAM)); GK(cudaFreeAsync(bp, STREAM));
        return;
      }
#endif
      for (size_t seg = nAnchors; seg-- > 0;) {
        const size_t segStart = seg * activeStride;
        const size_t segEnd = std::min(n, segStart + activeStride);
        const size_t segLen = segEnd - segStart;
        GK(cudaMemcpyAsync(winMsaR[0], msaIn[seg], nm() * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
        GK(cudaMemcpyAsync(winPairR[0], pairIn[seg], np() * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
        for (size_t k = 0; k + 1 < segLen; ++k) {
          Scratch sc;
          blockForwardNoSave(blocks[segStart + k], winMsaR[k], winPairR[k], msaMask, pairMask,
                             winMsaR[k + 1], winPairR[k + 1], S, L, batch);
        }
        for (size_t k = segLen; k-- > 0;) {
          Scratch sc;
          blockBackwardRemat<real>(blocks[segStart + k], winMsaR[k], winPairR[k], msaMask, pairMask, dmsa, dpair, S, L, batch);
        }
      }
      firstKept = n;
      return;
    }

    GK(cudaMallocAsync(&scratchM, nm() * sizeof(real), STREAM));
    GK(cudaMallocAsync(&scratchP, np() * sizeof(real), STREAM));
#ifndef GRAD_F64
    if (BF16) {
      bf *bm, *bp;
      GK(cudaMallocAsync(&bm, nm() * sizeof(bf), STREAM)); GK(cudaMallocAsync(&bp, np() * sizeof(bf), STREAM));
      toBf(dmsa, bm, nm()); toBf(dpair, bp, np());
      cudaGraphExec_t ge = nullptr;
      int geKind = -1;
      cudaStreamCaptureStatus outer = cudaStreamCaptureStatusNone;
      if (STREAM) GK(cudaStreamIsCapturing(STREAM, &outer));
      bool ranKept = false, ranReplay = false, ranGraded = false;
      for (size_t i = blocks.size(); i-- > 0;) {
        {
          Scratch sc;
          const int kind = i >= firstKept ? 0 : isGraded[i] ? 1 : 2;
          bool& ran = kind == 0 ? ranKept : kind == 1 ? ranGraded : ranReplay;
          const bool cap = graphs && STREAM && ran && outer == cudaStreamCaptureStatusNone;
          ran = true;
          if (cap) GK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
          if (kind == 2 && subRemat) {
            const real *m, *p;
            input(i, m, p);
            blockBackwardRemat<bf>(blocks[i], m, p, msaMask, pairMask, bm, bp, S, L, batch);
          } else {
            const BlockSave s = saves(i, msaMask, pairMask);
            blockBackwardRun<bf>(blocks[i], s, msaMask, pairMask, bm, bp);
          }
          if (cap) {
            cudaGraph_t g;
            GK(cudaStreamEndCapture(STREAM, &g));
            cudaGraphExecUpdateResultInfo info;
            // (an exec is updated only from a block of its own kind: a graded block's replay is the plain replay
            // less its flash forwards, and cudaGraphExecUpdate from one to the other was measured to SUCCEED and
            // compute the wrong gradient - 1.4e-1 in test-bf16 - rather than refuse)
            if (ge && geKind != kind) { GK(cudaGraphExecDestroy(ge)); ge = nullptr; }
            geKind = kind;
            if (ge && cudaGraphExecUpdate(ge, g, &info) != cudaSuccess) {
              (void)cudaGetLastError();
              GK(cudaGraphExecDestroy(ge)); ge = nullptr;
            }
            if (!ge) GK(cudaGraphInstantiate(&ge, g, 0));
            GK(cudaGraphLaunch(ge, STREAM));
            GK(cudaGraphDestroy(g));
          }
        }
        if (i >= firstKept || isGraded[i]) keep.rewind(keptAt[i]);
        if (isGraded[i]) attnClear(blocks[i]);
      }
      if (ge) GK(cudaGraphExecDestroy(ge));
      firstKept = blocks.size();
      fromP(bm, dmsa, nm()); fromP(bp, dpair, np());
      GK(cudaFreeAsync(bm, STREAM)); GK(cudaFreeAsync(bp, STREAM));
      GK(cudaFreeAsync(scratchM, STREAM)); GK(cudaFreeAsync(scratchP, STREAM));
      scratchM = scratchP = nullptr;
      return;
    }
#endif
    for (size_t i = blocks.size(); i-- > 0;) {
      {
        Scratch sc;
        if (i < firstKept && subRemat) {
          const real *m, *p;
          input(i, m, p);
          blockBackwardRemat<real>(blocks[i], m, p, msaMask, pairMask, dmsa, dpair, S, L, batch);
        } else {
          const BlockSave s = saves(i, msaMask, pairMask);
          blockBackward(blocks[i], s, msaMask, pairMask, dmsa, dpair, dmsa, dpair);
        }
      }
      if (i >= firstKept) keep.rewind(keptAt[i]);
    }
    firstKept = blocks.size();
    GK(cudaFreeAsync(scratchM, STREAM)); GK(cudaFreeAsync(scratchP, STREAM));
    scratchM = scratchP = nullptr;
  }
};

}  // namespace af2
}  // namespace grad
