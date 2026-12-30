// Kernel 7: warp tiling on top of kernel 6 (Lecture 9, Boehm's kernel 10). The BM x BN tile is split into WM x WN
// warp tiles, one for each warp. A warp tile is covered in WMITER x WNITER steps by sub-tiles of WSUBM x WSUBN; inside
// a sub-tile each of the warp's 32 threads owns a TM x TN patch, so each thread owns WMITER x WNITER patches.
// Sizes: -DBM -DBN -DBK -DWM -DWN -DWNITER -DTM -DTN; a2.py only sends sizes where every sub-tile is exactly 32
// patches and TN, BK, BM and BN are multiples of 4 (TM need not be).
// Launch (fixed by a2.py): grid (N/BN, M/BM), block (32 * (BM/WM) * (BN/WN)).
// Before you write it: Problem 5.
#define NT (32 * (BM / WM) * (BN / WN))
#define WMITER ((WM * WN) / (32 * TM * TN * WNITER))
#define WSUBM (WM / WMITER)
#define WSUBN (WN / WNITER)
extern "C" __global__ void __launch_bounds__(NT) sgemm(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ __align__(16) float As[BK * BM];  // turned on its side: As[k * BM + m]
    __shared__ __align__(16) float Bs[BK * BN];  // row-major:          Bs[k * BN + n]

    int tid = threadIdx.x;
    int warpIdx = tid / 32;
    int laneIdx = tid % 32;

    int warpRow = (warpIdx / (BN / WN)) * WM;
    int warpCol = (warpIdx % (BN / WN)) * WN;

    int patchesPerSubRow = WSUBN / TN;
    int threadRowInSub = (laneIdx / patchesPerSubRow) * TM;
    int threadColInSub = (laneIdx % patchesPerSubRow) * TN;

    A += blockIdx.y * BM * K;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * N + blockIdx.x * BN;

    float acc[WMITER * TM][WNITER * TN] = {0.0f};
    float regM[WMITER * TM];
    float regN[WNITER * TN];

    constexpr int numVecA = (BM * BK) / 4;
    constexpr int numVecB = (BK * BN) / 4;
    constexpr int vecPerRowA = BK / 4;
    constexpr int vecPerRowB = BN / 4;

    for (int bk = 0; bk < K; bk += BK) {
        #pragma unroll
        for (int i = tid; i < numVecA; i += NT) {
            int r = i / vecPerRowA;
            int c = (i % vecPerRowA) * 4;
            float4 tmp = reinterpret_cast<const float4*>(&A[r * K + c])[0];
            As[(c + 0) * BM + r] = tmp.x;
            As[(c + 1) * BM + r] = tmp.y;
            As[(c + 2) * BM + r] = tmp.z;
            As[(c + 3) * BM + r] = tmp.w;
        }
        #pragma unroll
        for (int i = tid; i < numVecB; i += NT) {
            int r = i / vecPerRowB;
            int c = (i % vecPerRowB) * 4;
            reinterpret_cast<float4*>(&Bs[r * BN + c])[0] =
                reinterpret_cast<const float4*>(&B[r * N + c])[0];
        }
        __syncthreads();

        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int wm = 0; wm < WMITER; ++wm) {
                int rowBase = warpRow + wm * WSUBM + threadRowInSub;
                if constexpr (TM % 4 == 0) {
                    #pragma unroll
                    for (int i = 0; i < TM; i += 4) {
                        float4 v = reinterpret_cast<const float4*>(&As[k * BM + rowBase + i])[0];
                        regM[wm * TM + i + 0] = v.x;
                        regM[wm * TM + i + 1] = v.y;
                        regM[wm * TM + i + 2] = v.z;
                        regM[wm * TM + i + 3] = v.w;
                    }
                } else if constexpr (TM % 2 == 0) {
                    #pragma unroll
                    for (int i = 0; i < TM; i += 2) {
                        float2 v = reinterpret_cast<const float2*>(&As[k * BM + rowBase + i])[0];
                        regM[wm * TM + i + 0] = v.x;
                        regM[wm * TM + i + 1] = v.y;
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        regM[wm * TM + i] = As[k * BM + rowBase + i];
                    }
                }
            }
            #pragma unroll
            for (int wn = 0; wn < WNITER; ++wn) {
                int colBase = warpCol + wn * WSUBN + threadColInSub;
                #pragma unroll
                for (int j = 0; j < TN; j += 4) {
                    float4 v = reinterpret_cast<const float4*>(&Bs[k * BN + colBase + j])[0];
                    regN[wn * TN + j + 0] = v.x;
                    regN[wn * TN + j + 1] = v.y;
                    regN[wn * TN + j + 2] = v.z;
                    regN[wn * TN + j + 3] = v.w;
                }
            }
            #pragma unroll
            for (int wm = 0; wm < WMITER; ++wm) {
                #pragma unroll
                for (int wn = 0; wn < WNITER; ++wn) {
                    #pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        #pragma unroll
                        for (int j = 0; j < TN; ++j) {
                            acc[wm * TM + i][wn * TN + j] += regM[wm * TM + i] * regN[wn * TN + j];
                        }
                    }
                }
            }
        }
        __syncthreads();

        A += BK;
        B += BK * N;
    }

    #pragma unroll
    for (int wm = 0; wm < WMITER; ++wm) {
        int rowBase = warpRow + wm * WSUBM + threadRowInSub;
        #pragma unroll
        for (int wn = 0; wn < WNITER; ++wn) {
            int colBase = warpCol + wn * WSUBN + threadColInSub;
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; j += 4) {
                    float4 out = make_float4(
                        acc[wm * TM + i][wn * TN + j + 0],
                        acc[wm * TM + i][wn * TN + j + 1],
                        acc[wm * TM + i][wn * TN + j + 2],
                        acc[wm * TM + i][wn * TN + j + 3]
                    );
                    reinterpret_cast<float4*>(&C[(rowBase + i) * N + colBase + j])[0] = out;
                }
            }
        }
    }
}
