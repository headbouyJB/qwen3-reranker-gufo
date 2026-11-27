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
int main() {
  _Float16 *A, *B; float *C, *D; hipMallocManaged(&A, 512); hipMallocManaged(&B, 512); hipMallocManaged(&C, 1024); hipMallocManaged(&D, 1024);
  srand(1); int bad = 0, trials = 20000;
  for (int t = 0; t < trials; ++t) {
    for (int i = 0; i < 256; ++i) { A[i] = (_Float16)(((rand() % 2001) - 1000) / 300.0f * (rand() % 7 == 0 ? 50.f : 1.f)); B[i] = (_Float16)((rand() % 1000) / 1000.0f * (rand() % 4 == 0 ? 0.001f : 1.f)); }
    for (int i = 0; i < 256; ++i) C[i] = ((rand() % 2001) - 1000) / 100.0f;
    int kz = rand() % 16; for (int j = 0; j < 16; ++j) B[kz * 16 + j] = (_Float16)0.0f;  // P = 0 at k = kz for all columns
    K<<<1, 32>>>(A, B, C, D); hipDeviceSynchronize(); float d1[256]; memcpy(d1, D, 1024);
    for (int i = 0; i < 16; ++i) A[i * 16 + kz] = (_Float16)((rand() % 2 ? 1 : -1) * (rand() % 5000) / 7.0f);  // change V at the zero-probability key
    K<<<1, 32>>>(A, B, C, D); hipDeviceSynchronize();
    if (memcmp(d1, D, 1024)) ++bad;
  }
  printf("trials %d, results changed by the V of a zero-probability key: %d\n", trials, bad);
}
