// Optional runtime-loaded NVIDIA cuEquivariance (libcue_ops.so) Flash Triangle Attention backend.
//
// Zero compile-time or link-time dependency on cuequivariance: loaded lazily via dlopen() when
// BC2_USE_CUEQ != 0 and libcue_ops.so is discoverable (via BC2_CUEQ_LIB_PATH or default linker path).
// Automatically falls back to native grad::flash (pure C++/CUDA) when:
//   - BC2_USE_CUEQ=0
//   - libcue_ops.so is unavailable (e.g. standalone DGX Spark / aarch64 without cuEq)
//   - DETERMINISTIC is enabled (cuEq uses float atomics for dBias)
//   - shape/dtype/architecture is outside the supported fast path
#pragma once
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>

namespace grad {
namespace cueq {

enum class Datatype : uint32_t {
  kFloat32 = 0,
  kFloat64 = 1,
  kFloat16 = 2,
  kBFloat16 = 3,
  kInt32 = 4,
  kInt64 = 5
};

using RunFmhaForDtypeFn = void (*)(Datatype dtype,
                                   void* q_ptr,
                                   void* k_ptr,
                                   void* v_ptr,
                                   void* o_ptr,
                                   bool* mask_bias_ptr,
                                   float* triangle_bias_ptr,
                                   float* softmax_lse_ptr,
                                   float* softmax_max_ptr,
                                   uint32_t B,
                                   uint32_t I,
                                   uint32_t H,
                                   uint32_t S_qo,
                                   uint32_t S_kv,
                                   uint32_t D,
                                   float bmm_scale,
                                   bool use_tf32,
                                   void* stream);

using RunFmhaBwdForDtypeFn = void (*)(Datatype dtype,
                                      void* do_ptr,
                                      void* o_ptr,
                                      float* softmax_lse_ptr,
                                      void* q_ptr,
                                      void* k_ptr,
                                      void* v_ptr,
                                      bool* mask_bias_ptr,
                                      float* triangle_bias_ptr,
                                      void* dq_ptr,
                                      void* dk_ptr,
                                      void* dv_ptr,
                                      float* triangle_dbias_ptr,
                                      float* do_o_dot_ptr,
                                      float* dq_fp32_buf_ptr,
                                      uint32_t B,
                                      uint32_t I,
                                      uint32_t H,
                                      uint32_t S_qo,
                                      uint32_t S_kv,
                                      uint32_t D,
                                      float bmm_scale,
                                      bool use_tf32,
                                      void* stream,
                                      bool zero_init_dbias_dq_buf);

using RunFmhaSm120ForDtypeFn = void (*)(Datatype dtype,
                                        void* q_ptr,
                                        void* k_ptr,
                                        void* v_ptr,
                                        void* o_ptr,
                                        bool* mask_bias_ptr,
                                        int* actual_s_kv_ptr,
                                        void* triangle_bias_ptr,
                                        float* softmax_lse_ptr,
                                        float* softmax_max_ptr,
                                        uint32_t B,
                                        uint32_t I,
                                        uint32_t H,
                                        uint32_t S_qo,
                                        uint32_t S_kv,
                                        uint32_t D,
                                        const uint64_t qo_strides[5],
                                        const uint64_t kv_strides[5],
                                        float bmm_scale,
                                        void* stream);

using RunFmhaBwdSm120ForDtypeFn = void (*)(Datatype dtype,
                                           void* do_ptr,
                                           void* o_ptr,
                                           float* softmax_lse_ptr,
                                           void* q_ptr,
                                           void* k_ptr,
                                           void* v_ptr,
                                           bool* mask_bias_ptr,
                                           int* actual_s_kv_ptr,
                                           void* triangle_bias_ptr,
                                           void* dq_ptr,
                                           void* dk_ptr,
                                           void* dv_ptr,
                                           float* triangle_dbias_ptr,
                                           float* do_o_dot_ptr,
                                           uint32_t B,
                                           uint32_t I,
                                           uint32_t H,
                                           uint32_t S_qo,
                                           uint32_t S_kv,
                                           uint32_t D,
                                           float bmm_scale,
                                           void* stream);

// cuEquivariance >= 0.14.0 sm_120 backward ABI adds explicit qo_strides[5] and kv_strides[5].
using RunFmhaBwdSm120V2ForDtypeFn = void (*)(Datatype dtype,
                                             void* do_ptr,
                                             void* o_ptr,
                                             float* softmax_lse_ptr,
                                             void* q_ptr,
                                             void* k_ptr,
                                             void* v_ptr,
                                             bool* mask_bias_ptr,
                                             int* actual_s_kv_ptr,
                                             void* triangle_bias_ptr,
                                             void* dq_ptr,
                                             void* dk_ptr,
                                             void* dv_ptr,
                                             float* triangle_dbias_ptr,
                                             float* do_o_dot_ptr,
                                             uint32_t B,
                                             uint32_t I,
                                             uint32_t H,
                                             uint32_t S_qo,
                                             uint32_t S_kv,
                                             uint32_t D,
                                             const uint64_t qo_strides[5],
                                             const uint64_t kv_strides[5],
                                             float bmm_scale,
                                             void* stream);

// cuEquivariance >= 0.14.0 direct templated sm_120 ABI with independent 5D strides per operand.
struct Sm120Strides {
  int64_t strides[5];
};

using RunFmhaSm120DirectFn = void (*)(__nv_bfloat16* q_ptr,
                                      __nv_bfloat16* k_ptr,
                                      __nv_bfloat16* v_ptr,
                                      __nv_bfloat16* o_ptr,
                                      bool* mask_bias_ptr,
                                      int* actual_s_kv_ptr,
                                      __nv_bfloat16* triangle_bias_ptr,
                                      float* softmax_lse_ptr,
                                      float* softmax_max_ptr,
                                      uint32_t B,
                                      uint32_t I,
                                      uint32_t H,
                                      uint32_t S_qo,
                                      uint32_t S_kv,
                                      uint32_t D,
                                      const Sm120Strides& q_strides,
                                      const Sm120Strides& k_strides,
                                      const Sm120Strides& v_strides,
                                      const Sm120Strides& o_strides,
                                      float bmm_scale,
                                      void* stream);

using RunFmhaBwdSm120DirectFn = void (*)(__nv_bfloat16* do_ptr,
                                         __nv_bfloat16* o_ptr,
                                         float* softmax_lse_ptr,
                                         __nv_bfloat16* q_ptr,
                                         __nv_bfloat16* k_ptr,
                                         __nv_bfloat16* v_ptr,
                                         bool* mask_bias_ptr,
                                         int* actual_s_kv_ptr,
                                         __nv_bfloat16* triangle_bias_ptr,
                                         __nv_bfloat16* dq_ptr,
                                         __nv_bfloat16* dk_ptr,
                                         __nv_bfloat16* dv_ptr,
                                         float* triangle_dbias_ptr,
                                         float* do_o_dot_ptr,
                                         float* dq_fp32_buf_ptr,
                                         uint32_t B,
                                         uint32_t I,
                                         uint32_t H,
                                         uint32_t S_qo,
                                         uint32_t S_kv,
                                         uint32_t D,
                                         const Sm120Strides& q_strides,
                                         const Sm120Strides& k_strides,
                                         const Sm120Strides& v_strides,
                                         const Sm120Strides& o_strides,
                                         const Sm120Strides& do_strides,
                                         float bmm_scale,
                                         void* stream);

struct Lib {
  void* handle = nullptr;
  RunFmhaForDtypeFn fwd = nullptr;
  RunFmhaBwdForDtypeFn bwd = nullptr;
  RunFmhaSm120ForDtypeFn fwdSm120 = nullptr;
  RunFmhaBwdSm120ForDtypeFn bwdSm120 = nullptr;
  RunFmhaBwdSm120V2ForDtypeFn bwdSm120V2 = nullptr;
  RunFmhaSm120DirectFn fwdSm120Direct = nullptr;
  RunFmhaBwdSm120DirectFn bwdSm120Direct = nullptr;
  int ccMajor = 0;
  int ccMinor = 0;
  bool tried = false;
  bool available = false;
};

inline Lib& libState() {
  static Lib st{};
  return st;
}

inline bool initLib() {
  Lib& st = libState();
  if (st.tried) return st.available;
  st.tried = true;

  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess) {
    cudaDeviceGetAttribute(&st.ccMajor, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&st.ccMinor, cudaDevAttrComputeCapabilityMinor, dev);
  }
  // Only Ampere (8.x), Hopper (9.0), and Blackwell desktop (12.0) are verified.
  // Grace-Blackwell GB10 (12.1) and cu12 < 0.14 wheels lacking sm_120 FMHA CUBINs fall back cleanly.
  const char* disSm120 = std::getenv("BC2_CUEQ_DISABLE_SM120");
  const bool sm120Ok = (st.ccMajor == 12 && st.ccMinor == 0) && !(disSm120 && disSm120[0] == '1');
  const bool archSupported = (st.ccMajor == 8) || (st.ccMajor == 9) || sm120Ok;
  if (!archSupported) return false;

  const char* envPath = std::getenv("BC2_CUEQ_LIB_PATH");
  const char* candidates[2] = {
      (envPath && envPath[0]) ? envPath : nullptr,
      "libcue_ops.so",
  };
  for (int i = 0; i < 2 && !st.handle; ++i) {
    if (!candidates[i]) continue;
    st.handle = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
  }
  if (!st.handle) return false;

  st.fwd = reinterpret_cast<RunFmhaForDtypeFn>(
      dlsym(st.handle, "_ZN10cudnn_fmha18run_fmha_for_dtypeENS_8DatatypeEPvS1_S1_S1_PbPfS3_S3_jjjjjjfbS1_"));
  st.bwd = reinterpret_cast<RunFmhaBwdForDtypeFn>(
      dlsym(st.handle, "_ZN10cudnn_fmha22run_fmha_bwd_for_dtypeENS_8DatatypeEPvS1_PfS1_S1_S1_PbS2_S1_S1_S1_S2_S2_S2_jjjjjjfbS1_b"));
  st.fwdSm120 = reinterpret_cast<RunFmhaSm120ForDtypeFn>(
      dlsym(st.handle, "_ZN10cudnn_fmha24run_fmha_sm120_for_dtypeENS_8DatatypeEPvS1_S1_S1_PbPiS1_PfS4_jjjjjjPKmS6_fS1_"));
  st.bwdSm120V2 = reinterpret_cast<RunFmhaBwdSm120V2ForDtypeFn>(
      dlsym(st.handle, "_ZN10cudnn_fmha28run_fmha_bwd_sm120_for_dtypeENS_8DatatypeEPvS1_PfS1_S1_S1_PbPiS1_S1_S1_S1_S2_S2_jjjjjjPKmS6_fS1_"));
  st.bwdSm120 = reinterpret_cast<RunFmhaBwdSm120ForDtypeFn>(
      dlsym(st.handle, "_ZN10cudnn_fmha28run_fmha_bwd_sm120_for_dtypeENS_8DatatypeEPvS1_PfS1_S1_S1_PbPiS1_S1_S1_S1_S2_S2_jjjjjjfS1_"));
  st.fwdSm120Direct = reinterpret_cast<RunFmhaSm120DirectFn>(
      dlsym(st.handle, "_ZN10cudnn_fmha14run_fmha_sm120I13__nv_bfloat16EEvPT_S3_S3_S3_PbPiS3_PfS6_jjjjjjRKNS_9strides_tES9_S9_S9_fPv"));
  st.bwdSm120Direct = reinterpret_cast<RunFmhaBwdSm120DirectFn>(
      dlsym(st.handle, "_ZN10cudnn_fmha18run_fmha_bwd_sm120I13__nv_bfloat16EEvPT_S3_PfS3_S3_S3_PbPiS3_S3_S3_S3_S4_S4_S4_jjjjjjRKNS_9strides_tES9_S9_S9_S9_fPv"));

  st.available = (st.fwd != nullptr && st.bwd != nullptr);
  return st.available;
}

inline bool enabled() {
  const char* e = std::getenv("BC2_USE_CUEQ");
  const bool explicitSet = (e && e[0] != '\0');
  if (explicitSet) {
    if (std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 || std::strcmp(e, "False") == 0) return false;
  }
  if (!initLib()) return false;
  if (explicitSet) return true;
  // Auto default: enable cuEquivariance on Ampere/Ada (sm_8x) where it speeds up L in [384..1024] by ~10%.
  // On Hopper (sm_90) and Blackwell (sm_120), native grad::flash avoids QKV head pack/unpack overhead and
  // outperforms libcue_ops.so (+9.6%..+12.0% on H200 and +0.8% on RTX PRO 6000 at L=457); users can still
  // opt in explicitly via BC2_USE_CUEQ=1.
  return libState().ccMajor == 8;
}

inline bool sm120Ready() {
  if (!enabled()) return false;
  const Lib& st = libState();
  return st.ccMajor == 12 && st.ccMinor == 0 && st.fwdSm120 != nullptr &&
         (st.bwdSm120V2 != nullptr || st.bwdSm120 != nullptr);
}

inline int minL() {
  const char* e = std::getenv("BC2_CUEQ_MIN_L");
  if (e && e[0] != '\0') {
    int v = std::atoi(e);
    if (v >= 0) return v;
  }
  return 384;
}

inline int maxL() {
  const char* e = std::getenv("BC2_CUEQ_MAX_L");
  if (e && e[0] != '\0') {
    int v = std::atoi(e);
    if (v >= 0) return v;
  }
  return 1024;
}

inline int minB() {
  const char* e = std::getenv("BC2_CUEQ_MIN_B");
  if (e && e[0] != '\0') {
    int v = std::atoi(e);
    if (v >= 0) return v;
  }
  return 16;
}

inline int activeModeFor(int L, bool deterministic) {
  if (deterministic || !enabled()) return 0;
  if (L < minL() || L > maxL()) return 0;
  const Lib& st = libState();
  if (st.ccMajor == 12) {
    if (!(st.ccMinor == 0 && st.fwdSm120 != nullptr &&
          (st.bwdSm120V2 != nullptr || st.bwdSm120 != nullptr) && (L % 8 == 0))) {
      return 0;
    }
    const char* dirEnv = std::getenv("BC2_CUEQ_SM120_DIRECT");
    const bool allowDirect = (dirEnv && dirEnv[0] == '1');
    if (allowDirect && st.fwdSm120Direct != nullptr && st.bwdSm120Direct != nullptr) return 2;
  }
  return 1;
}

inline bool useSm120(const Sdpa& a) {
  const Lib& st = libState();
  return st.ccMajor == 12 && st.ccMinor == 0 && st.fwdSm120 != nullptr &&
         (st.bwdSm120V2 != nullptr || st.bwdSm120 != nullptr) &&
         (a.D == 16 || a.D == 32 || a.D == 64 || a.D == 128) && (a.K % 8 == 0);
}

inline bool splitBatch(const Sdpa& a, uint32_t& B_outer, uint32_t& I_inner) {
  if (a.bias[0].bm != 0) return false;
  if (a.bias[0].sb == 0) {
    B_outer = 1u;
    I_inner = (uint32_t)a.B;
    return true;
  }
  if (a.bias[0].bdiv > 1 && a.B % a.bias[0].bdiv == 0 &&
      a.bias[0].sb == (long long)a.H * a.Q * a.K) {
    B_outer = (uint32_t)(a.B / a.bias[0].bdiv);
    I_inner = (uint32_t)a.bias[0].bdiv;
    return true;
  }
  return false;
}

inline bool canRun(const Sdpa& a) {
  if (!BF16 || DETERMINISTIC || !enabled()) return false;
  if (!a.bias[0].p || a.bias[1].p || a.seqQ || a.seqK) return false;
  uint32_t B_outer = 1, I_inner = 0;
  if (!splitBatch(a, B_outer, I_inner)) return false;
  if (a.Q != a.K || a.Q < minL() || a.Q > maxL() || (int)I_inner < minB()) return false;
  if (!(a.D == 16 || a.D == 32 || a.D == 64)) return false;
  if (a.D % 8 != 0) return false;
  if (a.bias[0].sh != (long long)a.Q * a.K || a.bias[0].sq != a.K) return false;
  // On sm_120, only use cuEq if the native sm120 kernel applies (S_kv % 8 == 0); otherwise fall back to grad::flash.
  const Lib& st = libState();
  if (st.ccMajor == 12 && !useSm120(a)) return false;
  return true;
}

// Vectorized [B, Q, P] -> qh, kh, vh [B, H, Q, D] (8 bf16 per thread via uint4).
__global__ void packQkvToHeadsBf8K(const uint4* __restrict__ qkvg,
                                   uint4* __restrict__ qh,
                                   uint4* __restrict__ kh,
                                   uint4* __restrict__ vh,
                                   int B, int Q, int H, int D8, int P8) {
  const size_t total = (size_t)B * Q * H * D8;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= total) return;
  const int d8 = (int)(t % D8);
  size_t r = t / D8;
  const int h = (int)(r % H);
  r /= H;
  const int q = (int)(r % Q);
  const int b = (int)(r / Q);
  const size_t hd8 = (size_t)H * D8;
  const size_t srcBase = ((size_t)b * Q + q) * P8 + (size_t)h * D8 + d8;
  const size_t dst = (((size_t)b * H + h) * Q + q) * D8 + d8;
  qh[dst] = qkvg[srcBase];
  kh[dst] = qkvg[srcBase + hd8];
  vh[dst] = qkvg[srcBase + 2 * hd8];
}

// Vectorized [B, H, Q, D] -> [B, Q, H*D] (8 bf16 per thread via uint4).
__global__ void unpackOFromHeadsBf8K(const uint4* __restrict__ oh,
                                     uint4* __restrict__ o,
                                     int B, int Q, int H, int D8) {
  const size_t total = (size_t)B * Q * H * D8;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= total) return;
  const int d8 = (int)(t % D8);
  size_t r = t / D8;
  const int h = (int)(r % H);
  r /= H;
  const int q = (int)(r % Q);
  const int b = (int)(r / Q);
  const size_t src = (((size_t)b * H + h) * Q + q) * D8 + d8;
  o[t] = oh[src];
}

// Vectorized backward input pack: qkvg [B, Q, P] + dO [B, Q, HD] + o [B, Q, HD] -> [B, H, Q, D].
__global__ void packBwdToHeadsBf8K(const uint4* __restrict__ qkvg,
                                   const uint4* __restrict__ dO,
                                   const uint4* __restrict__ o,
                                   uint4* __restrict__ qh,
                                   uint4* __restrict__ kh,
                                   uint4* __restrict__ vh,
                                   uint4* __restrict__ doh,
                                   uint4* __restrict__ oh,
                                   int B, int Q, int H, int D8, int P8) {
  const size_t total = (size_t)B * Q * H * D8;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= total) return;
  const int d8 = (int)(t % D8);
  size_t r = t / D8;
  const int h = (int)(r % H);
  r /= H;
  const int q = (int)(r % Q);
  const int b = (int)(r / Q);
  const size_t hd8 = (size_t)H * D8;
  const size_t srcBase = ((size_t)b * Q + q) * P8 + (size_t)h * D8 + d8;
  const size_t dst = (((size_t)b * H + h) * Q + q) * D8 + d8;
  qh[dst] = qkvg[srcBase];
  kh[dst] = qkvg[srcBase + hd8];
  vh[dst] = qkvg[srcBase + 2 * hd8];
  doh[dst] = dO[t];
  oh[dst] = o[t];
}

// Vectorized backward output unpack: dqh, dkh, dvh [B, H, Q, D] -> dqb [B, Q, P].
__global__ void unpackDqkvFromHeadsBf8K(const uint4* __restrict__ dqh,
                                        const uint4* __restrict__ dkh,
                                        const uint4* __restrict__ dvh,
                                        uint4* __restrict__ dqb,
                                        int B, int Q, int H, int D8, int P8) {
  const size_t total = (size_t)B * Q * H * D8;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= total) return;
  const int d8 = (int)(t % D8);
  size_t r = t / D8;
  const int h = (int)(r % H);
  r /= H;
  const int q = (int)(r % Q);
  const int b = (int)(r / Q);
  const size_t hd8 = (size_t)H * D8;
  const size_t src = (((size_t)b * H + h) * Q + q) * D8 + d8;
  const size_t dstBase = ((size_t)b * Q + q) * P8 + (size_t)h * D8 + d8;
  dqb[dstBase] = dqh[src];
  dqb[dstBase + hd8] = dkh[src];
  dqb[dstBase + 2 * hd8] = dvh[src];
}

__global__ void maskFloatToBoolK(const float* __restrict__ in, bool* __restrict__ out, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) out[t] = (in[t] > 0.5f);
}

inline bool* buildBoolMask(const float* keyMask, size_t n) {
  bool* m = reinterpret_cast<bool*>(ARENA.get((n + sizeof(real) - 1) / sizeof(real)));
  if (keyMask) {
    maskFloatToBoolK<<<blocks(n), 256, 0, STREAM>>>(keyMask, m, n);
  } else {
    GK(cudaMemsetAsync(m, 1, n, STREAM));
  }
  return m;
}

// Forward BF16 triangle/row attention via libcue_ops.so.
// Expects qkvg [B, Q, P] with q at 0, k at HD, v at 2*HD; writes o [B, Q, HD] and lse [2*B*H*Q].
inline bool forwardBf(const Sdpa& a, const bf* qkvg, int P, bf* o, float* lse) {
  if (!canRun(a)) return false;
  if (P % 8 != 0 || ((uintptr_t)qkvg & 15) != 0 || ((uintptr_t)o & 15) != 0) return false;
  Scratch sc;
  uint32_t B_outer = 1, I_inner = (uint32_t)a.B;
  splitBatch(a, B_outer, I_inner);
  const int B = a.B, Q = a.Q, H = a.H, D = a.D;
  const size_t elems = (size_t)B * H * Q * D;
  const size_t bhq = (size_t)B * H * Q;
  bool* maskBool = buildBoolMask(a.keyMask, (size_t)B * Q);
  float* lsePtr = lse;
  float* maxPtr = lse + bhq;
  const Lib& st = libState();

  if (useSm120(a)) {
    const size_t nBias = (size_t)B_outer * H * Q * Q;
    bf* biasBf = toBf(a.bias[0].p, nBias);
    const char* dirEnv = std::getenv("BC2_CUEQ_SM120_DIRECT");
    const bool allowDirect = (dirEnv && dirEnv[0] == '1');
    const int HD = H * D;
    if (allowDirect && st.fwdSm120Direct != nullptr && (HD % 8 == 0)) {
      const Sm120Strides qkvSt{{(int64_t)I_inner * Q * P, (int64_t)Q * P, (int64_t)D, (int64_t)P, 1ll}};
      const Sm120Strides oSt{{(int64_t)I_inner * Q * HD, (int64_t)Q * HD, (int64_t)D, (int64_t)HD, 1ll}};
      auto* qPtr = const_cast<__nv_bfloat16*>(qkvg);
      st.fwdSm120Direct(qPtr, qPtr + HD, qPtr + 2 * HD, o, maskBool, nullptr, biasBf, lsePtr, maxPtr,
                        B_outer, I_inner, (uint32_t)H, (uint32_t)Q, (uint32_t)Q, (uint32_t)D,
                        qkvSt, qkvSt, qkvSt, oSt, a.scale, (void*)STREAM);
      return true;
    }
    bf* qh = bfGet(elems);
    bf* kh = bfGet(elems);
    bf* vh = bfGet(elems);
    bf* oh = bfGet(elems);
    packQkvToHeadsBf8K<<<blocks(elems / 8), 256, 0, STREAM>>>(
        reinterpret_cast<const uint4*>(qkvg), reinterpret_cast<uint4*>(qh),
        reinterpret_cast<uint4*>(kh), reinterpret_cast<uint4*>(vh), B, Q, H, D / 8, P / 8);
    const uint64_t canon[5] = {
        (uint64_t)I_inner * H * Q * D, (uint64_t)H * Q * D, (uint64_t)Q * D, (uint64_t)D, 1ull};
    st.fwdSm120(Datatype::kBFloat16, qh, kh, vh, oh, maskBool, nullptr, biasBf, lsePtr, maxPtr,
                B_outer, I_inner, (uint32_t)H, (uint32_t)Q, (uint32_t)Q, (uint32_t)D,
                canon, canon, a.scale, (void*)STREAM);
    unpackOFromHeadsBf8K<<<blocks(elems / 8), 256, 0, STREAM>>>(
        reinterpret_cast<const uint4*>(oh), reinterpret_cast<uint4*>(o), B, Q, H, D / 8);
    return true;
  }

  bf* qh = bfGet(elems);
  bf* kh = bfGet(elems);
  bf* vh = bfGet(elems);
  bf* oh = bfGet(elems);
  packQkvToHeadsBf8K<<<blocks(elems / 8), 256, 0, STREAM>>>(
      reinterpret_cast<const uint4*>(qkvg), reinterpret_cast<uint4*>(qh),
      reinterpret_cast<uint4*>(kh), reinterpret_cast<uint4*>(vh), B, Q, H, D / 8, P / 8);
  st.fwd(Datatype::kBFloat16, qh, kh, vh, oh, maskBool, const_cast<float*>(a.bias[0].p),
         lsePtr, maxPtr, B_outer, I_inner, (uint32_t)H, (uint32_t)Q, (uint32_t)Q, (uint32_t)D,
         a.scale, false, (void*)STREAM);
  unpackOFromHeadsBf8K<<<blocks(elems / 8), 256, 0, STREAM>>>(
      reinterpret_cast<const uint4*>(oh), reinterpret_cast<uint4*>(o), B, Q, H, D / 8);
  return true;
}

// Backward BF16 triangle/row attention via libcue_ops.so.
// Writes dq, dk, dv straight into dqb [B, Q, P] (columns 0, HD, 2*HD) and accumulates/writes dnb [B_outer, H, Q, Q].
inline bool backwardBf(const Sdpa& a, const bf* qkvg, int P, const bf* dO, const bf* o,
                       const float* lse, bf* dqb) {
  if (!canRun(a)) return false;
  if (P % 8 != 0 || ((uintptr_t)qkvg & 15) != 0 || ((uintptr_t)dO & 15) != 0 ||
      ((uintptr_t)o & 15) != 0 || ((uintptr_t)dqb & 15) != 0)
    return false;
  Scratch sc;
  uint32_t B_outer = 1, I_inner = (uint32_t)a.B;
  splitBatch(a, B_outer, I_inner);
  const int B = a.B, Q = a.Q, H = a.H, D = a.D;
  const size_t elems = (size_t)B * H * Q * D;
  const size_t bhq = (size_t)B * H * Q;
  const size_t nBias = (size_t)B_outer * H * Q * Q;

  bool* maskBool = buildBoolMask(a.keyMask, (size_t)B * Q);
  float* doODot = ARENA.get(bhq);
  float* dbiasTmp = ARENA.zeros(nBias);
  const Lib& st = libState();

  if (useSm120(a)) {
    bf* biasBf = toBf(a.bias[0].p, nBias);
    const char* dirEnv = std::getenv("BC2_CUEQ_SM120_DIRECT");
    const bool allowDirect = (dirEnv && dirEnv[0] == '1');
    const int HD = H * D;
    if (allowDirect && st.bwdSm120Direct != nullptr && (HD % 8 == 0)) {
      const Sm120Strides qkvSt{{(int64_t)I_inner * Q * P, (int64_t)Q * P, (int64_t)D, (int64_t)P, 1ll}};
      const Sm120Strides oSt{{(int64_t)I_inner * Q * HD, (int64_t)Q * HD, (int64_t)D, (int64_t)HD, 1ll}};
      auto* qPtr = const_cast<__nv_bfloat16*>(qkvg);
      st.bwdSm120Direct(const_cast<__nv_bfloat16*>(dO), const_cast<__nv_bfloat16*>(o),
                        const_cast<float*>(lse), qPtr, qPtr + HD, qPtr + 2 * HD,
                        maskBool, nullptr, biasBf, dqb, dqb + HD, dqb + 2 * HD,
                        dbiasTmp, doODot, nullptr,
                        B_outer, I_inner, (uint32_t)H, (uint32_t)Q, (uint32_t)Q, (uint32_t)D,
                        qkvSt, qkvSt, qkvSt, oSt, oSt, a.scale, (void*)STREAM);
      if (a.bias[0].grad) {
        add3(a.bias[0].grad, a.bias[0].grad, dbiasTmp, nBias);
      }
      return true;
    }
    bf* qh = bfGet(elems);
    bf* kh = bfGet(elems);
    bf* vh = bfGet(elems);
    bf* doh = bfGet(elems);
    bf* oh = bfGet(elems);
    packBwdToHeadsBf8K<<<blocks(elems / 8), 256, 0, STREAM>>>(
        reinterpret_cast<const uint4*>(qkvg), reinterpret_cast<const uint4*>(dO),
        reinterpret_cast<const uint4*>(o), reinterpret_cast<uint4*>(qh),
        reinterpret_cast<uint4*>(kh), reinterpret_cast<uint4*>(vh),
        reinterpret_cast<uint4*>(doh), reinterpret_cast<uint4*>(oh), B, Q, H, D / 8, P / 8);
    bf* dqh = bfGet(elems);
    bf* dkh = bfGet(elems);
    bf* dvh = bfGet(elems);
    if (st.bwdSm120V2 != nullptr) {
      const uint64_t canon[5] = {
          (uint64_t)I_inner * H * Q * D, (uint64_t)H * Q * D, (uint64_t)Q * D, (uint64_t)D, 1ull};
      st.bwdSm120V2(Datatype::kBFloat16, doh, oh, const_cast<float*>(lse), qh, kh, vh,
                    maskBool, nullptr, biasBf, dqh, dkh, dvh, dbiasTmp, doODot,
                    B_outer, I_inner, (uint32_t)H, (uint32_t)Q, (uint32_t)Q, (uint32_t)D,
                    canon, canon, a.scale, (void*)STREAM);
    } else {
      st.bwdSm120(Datatype::kBFloat16, doh, oh, const_cast<float*>(lse), qh, kh, vh,
                  maskBool, nullptr, biasBf, dqh, dkh, dvh, dbiasTmp, doODot,
                  B_outer, I_inner, (uint32_t)H, (uint32_t)Q, (uint32_t)Q, (uint32_t)D,
                  a.scale, (void*)STREAM);
    }
    if (a.bias[0].grad) {
      add3(a.bias[0].grad, a.bias[0].grad, dbiasTmp, nBias);
    }
    unpackDqkvFromHeadsBf8K<<<blocks(elems / 8), 256, 0, STREAM>>>(
        reinterpret_cast<const uint4*>(dqh), reinterpret_cast<const uint4*>(dkh),
        reinterpret_cast<const uint4*>(dvh), reinterpret_cast<uint4*>(dqb), B, Q, H, D / 8, P / 8);
    return true;
  }

  bf* qh = bfGet(elems);
  bf* kh = bfGet(elems);
  bf* vh = bfGet(elems);
  bf* doh = bfGet(elems);
  bf* oh = bfGet(elems);
  packBwdToHeadsBf8K<<<blocks(elems / 8), 256, 0, STREAM>>>(
      reinterpret_cast<const uint4*>(qkvg), reinterpret_cast<const uint4*>(dO),
      reinterpret_cast<const uint4*>(o), reinterpret_cast<uint4*>(qh),
      reinterpret_cast<uint4*>(kh), reinterpret_cast<uint4*>(vh),
      reinterpret_cast<uint4*>(doh), reinterpret_cast<uint4*>(oh), B, Q, H, D / 8, P / 8);

  bf* dqh = bfGet(elems);
  bf* dkh = bfGet(elems);
  bf* dvh = bfGet(elems);
  float* dqFp32Buf = ARENA.get(elems);
  st.bwd(Datatype::kBFloat16, doh, oh, const_cast<float*>(lse), qh, kh, vh,
         maskBool, const_cast<float*>(a.bias[0].p), dqh, dkh, dvh, dbiasTmp,
         doODot, dqFp32Buf, B_outer, I_inner, (uint32_t)H, (uint32_t)Q, (uint32_t)Q,
         (uint32_t)D, a.scale, false, (void*)STREAM, /*zero_init_dbias_dq_buf=*/true);

  if (a.bias[0].grad) {
    add3(a.bias[0].grad, a.bias[0].grad, dbiasTmp, nBias);
  }
  unpackDqkvFromHeadsBf8K<<<blocks(elems / 8), 256, 0, STREAM>>>(
      reinterpret_cast<const uint4*>(dqh), reinterpret_cast<const uint4*>(dkh),
      reinterpret_cast<const uint4*>(dvh), reinterpret_cast<uint4*>(dqb), B, Q, H, D / 8, P / 8);
  return true;
}

}  // namespace cueq
}  // namespace grad
