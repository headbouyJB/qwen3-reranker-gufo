// rr_gemm.hpp: batch-invariant bf16 WMMA GEMM for the reranker, with its fused epilogues (the GEMM behind qrr::k::Gemm and friends).
//
//   y[tok][n] = sum_k x[tok][k] * w[n][k]      x, w: bf16 bits (uint16), y: fp32
//   rr::Gemm(w, x, y, tokens, n, k, ldw, ldx, ldy, stream)
//   Requirements: n % 128 == 0, k % 32 == 0, ldw and ldx >= k and multiples of 8 elements (16 B rows), ldy >= n.
//   Row pitch matters for speed: a pitch that is an exact multiple of 2 KB (k = 1024/2048/3072 with ld == k) aliases in the
//   memory system and costs ~20%; use ldx = k + 64 for activations the caller produces and ldw = k + 64 for repacked weights.
//
// Exactness: every output element is accumulated over k in strictly increasing 16-wide WMMA steps from zero, in fp32, with no
// split-K, independent of tile shape, `tokens`, row position and neighbouring rows. Bit-identical to the previous build (checked by
// tools/gate.sh); derived from Gufo's BlockedBf16Wmma.
//
// Structure: token operand direct from global memory to VGPRs (prefetch depth D), weights through an LDS double buffer (one barrier
// per K stage), fragments exchanged across the half-waves with lane^16, grouped raster so concurrent blocks share operand tiles in
// L2/MALL. Derived from Gufo's BlockedBf16Wmma (MIT, gufo-org/gufo tools/bench/bf16_gemm_bench.hip): same WMMA math and
// fragment-order staging; the pipeline and the epilogues are new. Implemented in namespace rr2, exposed as rr (alias at the end).
#pragma once
#include <hip/hip_runtime.h>
#include "rr_rope.hpp"
#include <hip/hip_fp16.h>
#include <cstddef>
#include <cstdint>
namespace rr2 {
namespace gemm_detail {
using v16s = __attribute__((__vector_size__(16 * sizeof(short)))) short;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;
__device__ __forceinline__ v8f Wmma(v16s a, v16s b, v8f c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c); }
// Fragment = 16 contiguous bf16 of one staged row. Each lane reads its half-wave's 16 B and gets the other 16 B from lane^16
// (WMMA wants the same 32 B in both half-waves).
__device__ __forceinline__ v16s LoadFragH(const short* p, int hi) {
  const uint4 own = *reinterpret_cast<const uint4*>(p + hi * 8);
  uint4 peer;
  peer.x = __builtin_amdgcn_permlanex16(own.x, own.x, 0x76543210u, 0xfedcba98u, false, false);
  peer.y = __builtin_amdgcn_permlanex16(own.y, own.y, 0x76543210u, 0xfedcba98u, false, false);
  peer.z = __builtin_amdgcn_permlanex16(own.z, own.z, 0x76543210u, 0xfedcba98u, false, false);
  peer.w = __builtin_amdgcn_permlanex16(own.w, own.w, 0x76543210u, 0xfedcba98u, false, false);
  union { v16s f; uint4 u[2]; } c;
  c.u[0] = hi ? peer : own;
  c.u[1] = hi ? own : peer;
  return c.f;
}
// C fragment: element l of lane (sl = lane % 16, hi = lane / 16) is token 2l+hi, feature sl of the 16 x 16 tile.
struct EpiF32 {
  static constexpr bool kBlock = false;  // y fp32 [tokens][ldy]
  float* y;
  int ldy;
  template <int TT, int TF>
  __device__ __forceinline__ void operator()(const v8f (&acc)[TT][TF], int tok0, int feat0, int lane, int M) const {
    const int sl = lane & 15, hi = lane >> 4;
#pragma unroll
    for (int i = 0; i < TT; ++i)
#pragma unroll
      for (int j = 0; j < TF; ++j)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int t = tok0 + i * 16 + 2 * l + hi;
          if (t < M) y[(size_t)t * ldy + feat0 + j * 16 + sl] = acc[i][j][l];
        }
  }
};

// Weight-row maps: logical row L (0 .. n-1) of the GEMM -> physical row of w.
struct RowMapId { __device__ __forceinline__ int operator()(int L) const { return L; } };
// gate_up fusion: w = [gate rows 0..I-1 ; up rows I..2I-1]. Logical rows alternate 16 gate / 16 up so one wave holds both
// halves of the same 16 intermediate features in one lane (SiluMul fuses in the epilogue). n = 2*I, I % 16 == 0.
struct RowMapGateUp {
  int inter;
  __device__ __forceinline__ int operator()(int L) const { return (((L >> 4) & 1) ? inter : 0) + ((L >> 5) << 4) + (L & 15); }
};
// resid[t][n] += acc (fp32). Bit-identical to y = Gemm(...); resid += y (one fp32 add of the same fp32 sum).
struct EpiResid {
  static constexpr bool kBlock = false;
  float* resid;
  int ldr;
  template <int TT, int TF>
  __device__ __forceinline__ void operator()(const v8f (&acc)[TT][TF], int tok0, int feat0, int lane, int M) const {
    const int sl = lane & 15, hi = lane >> 4;
#pragma unroll
    for (int i = 0; i < TT; ++i)
#pragma unroll
      for (int j = 0; j < TF; ++j)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int t = tok0 + i * 16 + 2 * l + hi;
          if (t < M) { float* p = resid + (size_t)t * ldr + feat0 + j * 16 + sl; *p = *p + acc[i][j][l]; }
        }
  }
};
__device__ __forceinline__ uint16_t F2BfE(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
// out[t][f] = bf16( (g / (1 + expf(-g))) * u ), g/u = gate/up accumulators of intermediate feature f. Use with RowMapGateUp.
// Same expression as the baseline SiluMul kernel -> bit-identical to Gemm + SiluMul.
struct EpiSiluMul {
  static constexpr bool kBlock = false;
  uint16_t* out;
  int ldo;
  template <int TT, int TF>
  __device__ __forceinline__ void operator()(const v8f (&acc)[TT][TF], int tok0, int feat0, int lane, int M) const {
    static_assert(TF % 2 == 0);
    const int sl = lane & 15, hi = lane >> 4;
#pragma unroll
    for (int i = 0; i < TT; ++i)
#pragma unroll
      for (int m = 0; m < TF / 2; ++m)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int t = tok0 + i * 16 + 2 * l + hi;
          const float g = acc[i][2 * m][l], u = acc[i][2 * m + 1][l];
          const float sg = g / (1.0F + expf(-g));
          if (t < M) out[(size_t)t * ldo + (feat0 >> 1) + m * 16 + sl] = F2BfE(sg * u);
        }
  }
};


// qkv GEMM (n = 4096 = [q 2048 | k 1024 | v 1024], one 128-feature tile = one head) with qk-norm + RoPE (+ f16 rounding) fused:
//   heads 0..15  -> Q: qk-norm + RoPE, fp32 into q_out[row][head*128 + d]   (row stride ldq)
//   heads 16..23 -> K: qk-norm + RoPE, rounded to f16, into the attention fragment layout (all slots of the row)
//   heads 24..31 -> V: rounded to f16, into the fragment layout
// Per (token, head) it runs the extension's NormRope arithmetic in the same lane order (lane owns d = lane + 32 i), so the results are bit-identical
// to Gemm(fp32) followed by a separate qk-norm + RoPE pass and the f16 packing into the fragment layouts. The tile is staged through LDS 32 tokens at a time.
struct EpiQkvPrep {
  static constexpr bool kBlock = true;
  const int32_t* pos;  // RoPE position of each row (Q and K rows use the same row index)
  const uint16_t* q_norm; const uint16_t* k_norm; const float* inv_freq; float eps;
  float* q_out; int ldq;  // q_out fp32, or (if q16_out != nullptr) f16(q * 1/sqrt(128)) written to q16_out [row][2048] instead
  float* dbg_k = nullptr;  // optional: fp32 K after norm+RoPE [row][1024] (debug/tests)
  const int32_t* row_slot_off; const int32_t* row_slots; uint16_t* kf; uint16_t* vf; uint32_t nkt;
  uint16_t* q16_out = nullptr;
  uint16_t* qf_out = nullptr; const int32_t* q_row_slot = nullptr;  // if qf_out: f16(q*scale) in the attention's tile fragment layout (needs q_row_slot from the plan)
  template <int TT, int TF>
  __device__ __forceinline__ void block(const v8f (&acc)[TT][TF], int head, int t_base, int wf, int wt, int nwt, int lane, int tid, int M, float* lds) const {
    const int sl = lane & 15, hi = lane >> 4, wave = tid >> 5;
    for (int p = 0; p < nwt; ++p) {
      if (p) __syncthreads();
      if (wt == p) {
#pragma unroll
        for (int i = 0; i < TT; ++i)
#pragma unroll
          for (int j = 0; j < TF; ++j)
#pragma unroll
            for (int l = 0; l < 8; ++l) lds[(i * 16 + 2 * l + hi) * 128 + wf * (TF * 16) + j * 16 + sl] = acc[i][j][l];
      }
      __syncthreads();
      for (int r = wave; r < TT * 16; r += 8) {
        const int row = t_base + p * (TT * 16) + r;
        if (row >= M) continue;
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = lds[r * 128 + lane + 32 * i];
        if (head < 16) {
          rrc::NormRope(x, q_norm, pos[row], inv_freq, eps, lane);
          if (qf_out) {
            const int qs = q_row_slot[row];
            if (qs >= 0) {
              const uint32_t tile = (uint32_t)qs >> 4, qi = (uint32_t)qs & 15;
#pragma unroll
              for (int i = 0; i < 4; ++i) { float qv = x[i] * 0.08838834764831845f; asm volatile("" : "+v"(qv)); const uint32_t d = lane + 32 * i;
                qf_out[((size_t)((tile * 16 + head) * 8 + (d >> 4))) * 256 + qi * 16 + (d & 15)] = __half_as_ushort(__float2half_rn(qv)); }
            }
          } else if (q16_out) {
            uint16_t* d16 = q16_out + (size_t)row * ldq + head * 128;
#pragma unroll
            for (int i = 0; i < 4; ++i) { float qs = x[i] * 0.08838834764831845f; asm volatile("" : "+v"(qs)); d16[lane + 32 * i] = __half_as_ushort(__float2half_rn(qs)); }
          } else {
            float* dst = q_out + (size_t)row * ldq + head * 128;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = x[i];
          }
        } else {
          const int s0 = row_slot_off[row], s1 = row_slot_off[row + 1];
          if (s0 == s1) continue;
          const uint32_t h = head < 24 ? head - 16 : head - 24;
          if (head < 24) rrc::NormRope(x, k_norm, pos[row], inv_freq, eps, lane);
          if (dbg_k && head < 24) { for (int i = 0; i < 4; ++i) dbg_k[(size_t)row * 1024 + h * 128 + lane + 32 * i] = x[i]; }
          uint16_t hv[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            asm volatile("" : "+v"(x[i]));  // keep the fp32 value: without this the compiler fuses the last FMA into a mixed-precision f16 FMA (single rounding) and K differs by 1 ulp from the fp32-then-f16 reference
            hv[i] = __half_as_ushort(__float2half_rn(x[i]));
          }
          for (int s = s0; s < s1; ++s) {
            const uint32_t slot = (uint32_t)row_slots[s];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const uint32_t d = lane + 32 * i;
              if (head < 24) kf[((size_t)((h * nkt + (slot >> 4)) * 8 + (d >> 4))) * 256 + (slot & 15) * 16 + (d & 15)] = hv[i];
              else { const uint32_t key = slot & 15, m = (key & 1) ? 8 + (key >> 1) : (key >> 1); vf[((size_t)((h * 8 + (d >> 4)) * nkt + (slot >> 4))) * 256 + (d & 15) * 16 + m] = hv[i]; }
            }
          }
        }
      }
    }
  }
};

// ======================================================================================================================
// rr2 kernel: token operand (WMMA A) direct global -> VGPR, weights (WMMA B) through LDS only.
//   block = (WF*TF*16 features) x (WT*TT*16 tokens), WF*WT waves, wave tile TF x TT WMMA tiles (TT*TF accumulators).
//   main config  : WF=1 WT=8 TF=4 TT=4  -> 64 features x 512 tokens, 16 accumulators (64x64 wave tile)
//   qkv config   : WF=2 WT=4 TF=4 TT=4  -> 128 features x 256 tokens (one head per block for the fused qkv epilogue)
//   fallback     : WF=1 WT=8 TF=2 TT=4  -> 32 features x 512 tokens, 8 accumulators
// Every output element is still one fp32 chain over k in increasing 16-wide WMMA steps from zero (same as rr::Gemm).
// ======================================================================================================================
// SKIPIDLE (template flag): waves whose tokens are all >= M skip their A loads and WMMAs (used when there are few token tiles).
__device__ __forceinline__ v16s FragFromReg(uint4 own, int hi) {
  uint4 peer;
  peer.x = __builtin_amdgcn_permlanex16(own.x, own.x, 0x76543210u, 0xfedcba98u, false, false);
  peer.y = __builtin_amdgcn_permlanex16(own.y, own.y, 0x76543210u, 0xfedcba98u, false, false);
  peer.z = __builtin_amdgcn_permlanex16(own.z, own.z, 0x76543210u, 0xfedcba98u, false, false);
  peer.w = __builtin_amdgcn_permlanex16(own.w, own.w, 0x76543210u, 0xfedcba98u, false, false);
  union { v16s f; uint4 u[2]; } c;
  c.u[0] = hi ? peer : own;
  c.u[1] = hi ? own : peer;
  return c.f;
}

template <class Epi, class RowMap, int WF, int WT, int TF, int TT, int KB, int D, int GRP, bool SKIPIDLE>
__launch_bounds__(WF* WT * 32) __global__ void Gemm2Kernel(const short* __restrict__ w, const short* __restrict__ x, int M, int N, int K, int ldw,
                                                         int ldx, Epi epi, RowMap rmap) {
  constexpr int NT = WF * WT * 32, BM = WF * TF * 16, BN = WT * TT * 16, RF = WF * TF, CPR = KB * 2, KST = 16 * KB;
  constexpr int PW = BM * CPR / NT;
  static_assert((BM * CPR) % NT == 0, "staging must divide evenly");
  static_assert(D >= 1 && D < KB, "prefetch depth must be in [1, KB-1]");
  __shared__ __align__(16) short s_w[2][KB][RF][16][16];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, sl = lane & 15, hi = lane >> 4;
  const int wf = wave / WT, wt = wave % WT;
  const int nTok = (M + BN - 1) / BN, nFeat = N / BM;
  const int pid = blockIdx.x, gsz0 = GRP * nTok, g = pid / gsz0, ff = g * GRP;
  const int gsz = min(GRP, nFeat - ff), loc = pid - g * gsz0;
  const int f_base = (ff + loc % gsz) * BM, t_base = (loc / gsz) * BN;
  const int nst = K / KST;
  const int tok_w = t_base + wt * TT * 16;
  const bool active = !SKIPIDLE || tok_w < M;  // wave-uniform
  const short* xr[TT];
#pragma unroll
  for (int i = 0; i < TT; ++i) { const int t = tok_w + i * 16 + sl; xr[i] = x + (size_t)(t < M ? t : M - 1) * ldx + hi * 8; }
  const short* wp[PW];
#pragma unroll
  for (int p = 0; p < PW; ++p) { const int c = p * NT + tid; wp[p] = w + (size_t)rmap(f_base + c / CPR) * ldw + (c % CPR) * 8; }
  uint4 ra[KB][TT], rw[PW];
#define RR2_AISSUE(ST, KSV, SLOT) do { const size_t ko_ = (size_t)(ST) * KST + (size_t)(KSV) * 16; \
    _Pragma("unroll") for (int i = 0; i < TT; ++i) ra[SLOT][i] = *reinterpret_cast<const uint4*>(xr[i] + ko_); } while (0)
#define RR2_BGLOAD(S) do { const size_t ko_ = (size_t)(S) * KST; \
    _Pragma("unroll") for (int p = 0; p < PW; ++p) rw[p] = *reinterpret_cast<const uint4*>(wp[p] + ko_); } while (0)
#define RR2_BSTORE(B) do { \
    _Pragma("unroll") for (int p = 0; p < PW; ++p) { const int c = p * NT + tid, r = c / CPR, kk = c % CPR; *reinterpret_cast<uint4*>(&s_w[B][kk >> 1][r >> 4][r & 15][(kk & 1) * 8]) = rw[p]; } } while (0)
  v8f acc[TT][TF] = {};
  RR2_BGLOAD(0); RR2_BSTORE(0); __syncthreads();
  if (active) {
#pragma unroll
    for (int d = 0; d < D; ++d) RR2_AISSUE(0, d, d);
  }
  for (int s = 0; s < nst; ++s) {
    RR2_BGLOAD(min(s + 1, nst - 1));  // branch-free: the last iteration re-reads the final stage
    const short* sb = &s_w[s & 1][0][0][0][0];
    if (active) {
#pragma unroll
      for (int ks = 0; ks < KB; ++ks) {
        RR2_AISSUE(min(s + ((ks + D) >= KB ? 1 : 0), nst - 1), (ks + D) % KB, (ks + D) % KB);
        v16s a[TT];
#pragma unroll
        for (int i = 0; i < TT; ++i) a[i] = FragFromReg(ra[ks][i], hi);
#pragma unroll
        for (int j = 0; j < TF; ++j) {
          const v16s bj = LoadFragH(sb + ((ks * RF + wf * TF + j) * 16 + sl) * 16, hi);
#pragma unroll
          for (int i = 0; i < TT; ++i) acc[i][j] = Wmma(a[i], bj, acc[i][j]);
        }
      }
    }
    if (s & 1) RR2_BSTORE(0); else RR2_BSTORE(1);
    __syncthreads();
  }
#undef RR2_AISSUE
#undef RR2_BGLOAD
#undef RR2_BSTORE
  if constexpr (Epi::kBlock) {
    __syncthreads();
    epi.block(acc, f_base / 128, t_base, wf, wt, WT, lane, tid, M, reinterpret_cast<float*>(&s_w[0][0][0][0][0]));
  } else {
    epi(acc, tok_w, f_base + wf * TF * 16, lane, M);
  }
}

template <int WF, int WT, int TF, int TT, int KB, int D, int GRP, bool SKIPIDLE, class Epi, class RowMap = RowMapId>
inline void LaunchCfg(const uint16_t* w, const uint16_t* x, int tokens, int n, int k, int ldw, int ldx, Epi epi, hipStream_t st = 0, RowMap rmap = RowMap{}) {
  constexpr int BM = WF * TF * 16, BN = WT * TT * 16;
  if (tokens <= 0) return;
  const int blocks = ((tokens + BN - 1) / BN) * (n / BM);
  Gemm2Kernel<Epi, RowMap, WF, WT, TF, TT, KB, D, GRP, SKIPIDLE><<<blocks, WF * WT * 32, 0, st>>>(reinterpret_cast<const short*>(w), reinterpret_cast<const short*>(x), tokens, n, k, ldw, ldx, epi, rmap);
}
// Default config (all epilogues, all shapes, all M): 128 features x 256 tokens, 2 x 4 waves, 64 x 64 wave tile (16 accumulators), K stage 64,
// A direct from global (prefetch depth D), weights through a 32 KB LDS double buffer. Requirements: n % 128 == 0, k % 32 == 0 (k % 64 == 0 takes
// the K-stage-64 path, otherwise a 128 x 128 / K-stage-32 fallback), ldw / ldx multiples of 8 elements.
// The prefetch depth is picked per (k, tokens) on the host; it never changes a bit of the output (invariance tests).
constexpr int kDefGrp = 8;
template <class Epi> constexpr int DepthMid() { return Epi::kBlock ? 3 : 2; }  // D = 2 with the qkv block epilogue spills 3 VGPRs; D = 3 is slower for the O/down residual epilogues
}  // namespace gemm_detail

template <class Epi, class RowMap = gemm_detail::RowMapId>
inline void GemmEpi(const uint16_t* w, const uint16_t* x, int tokens, int n, int k, int ldw, int ldx, Epi epi, hipStream_t st = 0, RowMap rmap = RowMap{}) {
  using namespace gemm_detail;
  constexpr int kDmid = DepthMid<Epi>();
  const bool small = tokens < 1024;  // few token tiles: let waves whose tokens are all >= M skip their loads and WMMAs
  if (k % 64 == 0) {
    if (small) LaunchCfg<2, 4, 4, 4, 4, 3, kDefGrp, true>(w, x, tokens, n, k, ldw, ldx, epi, st, rmap);
    else LaunchCfg<2, 4, 4, 4, 4, kDmid, kDefGrp, false>(w, x, tokens, n, k, ldw, ldx, epi, st, rmap);
  } else {
    LaunchCfg<2, 4, 4, 2, 2, 1, kDefGrp, true>(w, x, tokens, n, k, ldw, ldx, epi, st, rmap);
  }
}
inline void GemmResid(const uint16_t* w, const uint16_t* x, float* resid, int tokens, int n, int k, int ldw, int ldx, int ldr, hipStream_t st = 0) {
  GemmEpi(w, x, tokens, n, k, ldw, ldx, gemm_detail::EpiResid{resid, ldr}, st);
}
inline void GemmGateUpSilu(const uint16_t* w, const uint16_t* x, uint16_t* out, int tokens, int inter, int k, int ldw, int ldx, int ldo, hipStream_t st = 0) {
  GemmEpi(w, x, tokens, 2 * inter, k, ldw, ldx, gemm_detail::EpiSiluMul{out, ldo}, st, gemm_detail::RowMapGateUp{inter});
}
inline void GemmQkvPrep(const uint16_t* w, const uint16_t* x, int tokens, int k, int ldw, int ldx, const gemm_detail::EpiQkvPrep& epi, hipStream_t st = 0) {
  GemmEpi(w, x, tokens, 4096, k, ldw, ldx, epi, st);
}
inline void Gemm(const uint16_t* w, const uint16_t* x, float* y, int tokens, int n, int k, int ldw, int ldx, int ldy, hipStream_t st = 0) {
  GemmEpi(w, x, tokens, n, k, ldw, ldx, gemm_detail::EpiF32{y, ldy}, st);
}
}  // namespace rr2
namespace rr = rr2;
