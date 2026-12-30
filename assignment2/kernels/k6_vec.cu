// Kernel 6: kernel 5 with 16-byte moves (Lecture 9): float4 loads from global memory, A's chunk stored in shared
// memory turned on its side so that a thread's TM values of A sit side by side, and float4 reads from shared memory.
// Sizes: -DBM -DBN -DBK -DTM -DTN; a2.py only sends sizes where TM, TN, BK, BM and BN are multiples of 4.
// Launch (fixed by a2.py): grid (N/BN, M/BM), block ((BM/TM) * (BN/TN)).
// Before you write it: Problem 4.
#define NT ((BM / TM) * (BN / TN))
extern "C" __global__ void __launch_bounds__(NT) sgemm(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ __align__(16) float As[BK * BM];  // turned on its side: As[k * BM + m]
    __shared__ __align__(16) float Bs[BK * BN];  // row-major:          Bs[k * BN + n]

    int tid = threadIdx.x;
    int patchesPerRow = BN / TN;
    int threadRow = (tid / patchesPerRow) * TM;
    int threadCol = (tid % patchesPerRow) * TN;

    A += blockIdx.y * BM * K;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * N + blockIdx.x * BN;

    float acc[TM][TN] = {0.0f};
    float regM[TM];
    float regN[TN];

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
            for (int i = 0; i < TM; i += 4) {
                float4 v = reinterpret_cast<const float4*>(&As[k * BM + threadRow + i])[0];
                regM[i + 0] = v.x;
                regM[i + 1] = v.y;
                regM[i + 2] = v.z;
                regM[i + 3] = v.w;
            }
            #pragma unroll
            for (int j = 0; j < TN; j += 4) {
                float4 v = reinterpret_cast<const float4*>(&Bs[k * BN + threadCol + j])[0];
                regN[j + 0] = v.x;
                regN[j + 1] = v.y;
                regN[j + 2] = v.z;
                regN[j + 3] = v.w;
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] += regM[i] * regN[j];
                }
            }
        }
        __syncthreads();

        A += BK;
        B += BK * N;
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; j += 4) {
            float4 out = make_float4(acc[i][j + 0], acc[i][j + 1], acc[i][j + 2], acc[i][j + 3]);
            reinterpret_cast<float4*>(&C[(threadRow + i) * N + threadCol + j])[0] = out;
        }
    }
}
