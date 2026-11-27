// wmma_zero_columns.hip: does an all-zero probability column leave the WMMA accumulator bit-exact?
//
// D = A * B + C with v_wmma_f32_16x16x16_f16 (gfx11, wave32). A holds V (f16), B holds P (f16), C the running fp32 output.
// For a column j of B that is entirely zero, D[:, j] must equal C[:, j] bit for bit, whatever A and C hold. The attention
// kernel relies on it (docs/FORWARD.md). Cases cover the accumulator values that `o *= corr` can produce: ordinary values,
// tiny normals, fp32 denormals, +0 and -0 (mixed per element), and the operand values of V: ordinary, huge, f16 denormals, +-0.
// Build: hipcc --offload-arch=gfx1151 -O2 -o wmma_zero_columns wmma_zero_columns.hip
// Output: one line per case, "<case>: <trials> trials, <n> changed (<k> only in the sign of zero)"; exit status 1 if any case changed.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;
// A[i][k] (16x16), B[k][j] (16x16): D = A*B + C. Lane l: row/col = l%16; both halves hold the same 16 values.
__global__ void K(const _Float16* A, const _Float16* B, const float* C, float* D) {
  const int l = threadIdx.x & 31, r = l & 15, hi = l >> 4;
  v16h a, b; v8f c;
  for (int k = 0; k < 16; ++k) { a[k] = A[r * 16 + k]; b[k] = B[k * 16 + r]; }
  for (int e = 0; e < 8; ++e) c[e] = C[(2 * e + hi) * 16 + r];
  c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
  for (int e = 0; e < 8; ++e) D[(2 * e + hi) * 16 + r] = c[e];
}
static float F(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static float Rnd() { return ((rand() % 2001) - 1000) / 100.0f; }
static float CVal(int mode) {
  switch (mode) {
    case 0: return Rnd();                                              // ordinary
    case 1: return Rnd() * 1e-30f;                                     // tiny normals
    case 2: return F((rand() & 1 ? 0x80000000u : 0u) | (uint32_t)(1 + rand() % 0x7fffff));  // fp32 denormals, both signs
    case 3: return rand() & 1 ? -0.0f : 0.0f;                          // +-0 mixed
    case 4: return -0.0f;                                              // all -0
    case 5: return 0.0f;                                               // all +0
    default: { const int m = rand() % 5; return m == 0 ? CVal(1) : m == 1 ? CVal(2) : m == 2 ? CVal(3) : m == 3 ? CVal(0) : 1e30f * Rnd(); }  // mixture
  }
}
static _Float16 AVal(int mode) {
  switch (mode) {
    case 0: return (_Float16)(Rnd() / 3.0f);                          // ordinary, both signs
    case 1: return (_Float16)(Rnd() * 500.0f);                        // large (V up to 500x)
    case 2: { uint16_t u = (uint16_t)((rand() & 1 ? 0x8000 : 0) | (1 + rand() % 0x3ff)); _Float16 h; memcpy(&h, &u, 2); return h; }  // f16 denormals
    case 3: return rand() & 1 ? (_Float16)-0.0f : (_Float16)0.0f;     // +-0
    default: return (_Float16)(1 + rand() % 100);                      // positive only (the 0 * V = +0 side of fma(0, V, -0))
  }
}
int main() {
  _Float16 *A, *B; float *C, *D;
  hipMallocManaged(&A, 512); hipMallocManaged(&B, 512); hipMallocManaged(&C, 1024); hipMallocManaged(&D, 1024);
  srand(3);
  const char* cn[] = {"C ordinary", "C tiny normal (1e-30 scale)", "C fp32 denormal", "C +-0 mixed", "C all -0", "C all +0", "C mixture"};
  const char* an[] = {"V ordinary", "V large (500x)", "V f16 denormal", "V +-0", "V positive"};
  const int trials = 20000;
  int total_changed = 0;
  for (int cm = 0; cm < 7; ++cm)
    for (int am = 0; am < 5; ++am) {
      int changed = 0, sign_only = 0;
      for (int t = 0; t < trials; ++t) {
        for (int i = 0; i < 256; ++i) { A[i] = AVal(am); B[i] = (_Float16)((rand() % 1000) / 1000.0f); C[i] = CVal(cm); }
        const int col = rand() % 16;
        for (int k = 0; k < 16; ++k) B[k * 16 + col] = (_Float16)0.0f;  // P = +0 for all 16 keys of this column
        K<<<1, 32>>>(A, B, C, D);
        hipDeviceSynchronize();
        bool bad = false, only_sign = true;
        for (int i = 0; i < 16; ++i) {
          uint32_t x, y; memcpy(&x, &C[i * 16 + col], 4); memcpy(&y, &D[i * 16 + col], 4);
          if (x != y) { bad = true; if ((x ^ y) != 0x80000000u || (x & 0x7fffffffu) != 0) only_sign = false; }
        }
        changed += bad; sign_only += bad && only_sign;
      }
      printf("%s, %s: %d trials, %d changed (%d only in the sign of zero)\n", cn[cm], an[am], trials, changed, sign_only);
      total_changed += changed;
    }
  printf("TOTAL: %d of %d trials changed bits\n", total_changed, 35 * trials);
  return total_changed ? 1 : 0;
}
