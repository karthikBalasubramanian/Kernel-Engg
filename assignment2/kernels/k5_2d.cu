// Kernel 5: 2D tiling (Lecture 9). Each thread owns a TM x TN patch of the BM x BN tile and builds it from outer
// products: TM values of A's chunk and TN values of B's chunk into registers at each step k.
// Sizes: -DBM -DBN -DBK -DTM -DTN. Launch (fixed by a2.py): grid (N/BN, M/BM), block ((BM/TM) * (BN/TN)).
// Before you write it: Problem 3.
#define NT ((BM / TM) * (BN / TN))
extern "C" __global__ void __launch_bounds__(NT) sgemm(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];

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

    for (int bk = 0; bk < K; bk += BK) {
        for (int i = tid; i < BM * BK; i += NT) {
            int r = i / BK;
            int c = i % BK;
            As[i] = A[r * K + c];
        }
        for (int i = tid; i < BK * BN; i += NT) {
            int r = i / BN;
            int c = i % BN;
            Bs[i] = B[r * N + c];
        }
        __syncthreads();

        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                regM[i] = As[(threadRow + i) * BK + k];
            }
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                regN[j] = Bs[k * BN + threadCol + j];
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
        for (int j = 0; j < TN; ++j) {
            C[(threadRow + i) * N + (threadCol + j)] = acc[i][j];
        }
    }
}
