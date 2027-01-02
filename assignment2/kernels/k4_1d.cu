// Kernel 4: 1D tiling (Lecture 7). A block computes a BM x BN tile of C with BM * BN / TM threads; each thread owns TM
// elements of one column of the tile. The sizes arrive as -D flags: -DBM=64 -DBN=64 -DBK=8 -DTM=8, for example.
// Launch (fixed by a2.py): grid (N/BN, M/BM), block (BM * BN / TM). M % BM == N % BN == K % BK == 0.
// Before you write it: Problem 2.
#define NT (BM * BN / TM)            // threads in a block
extern "C" __global__ void __launch_bounds__(NT) sgemm(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];

    int tid = threadIdx.x;
    int threadCol = tid % BN;
    int threadRow = (tid / BN) * TM;

    A += blockIdx.y * BM * K;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * N + blockIdx.x * BN;

    float acc[TM] = {0.0f};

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
            float bVal = Bs[k * BN + threadCol];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                acc[i] += As[(threadRow + i) * BK + k] * bVal;
            }
        }
        __syncthreads();

        A += BK;
        B += BK * N;
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        C[(threadRow + i) * N + threadCol] = acc[i];
    }
}
