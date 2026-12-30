#include "../common/cuda_utils.cuh"
#include <cuda_fp16.h>
#include <iostream>
#include <mma.h>

using namespace nvcuda;

// Tensor Core tile dimensions
const int WMMA_M = 16;
const int WMMA_N = 16;
const int WMMA_K = 16;

// Kernel expects PADDED dimensions (guaranteed multiples of 16)
__global__ void wmmaMatmulAnySize(const half* matA, const half* matB, float* matC, const int M, const int N, const int K) {
    // 1. Map each warp ("one big thread") to a 16x16 output tile of C
    // Mental model: pretend each warp (32 threads) is ONE big worker that paints a 16x16 square
    // instead of a 1x1 pixel. All 32 lanes (threadIdx.x = 0..31) get the exact same (row, col).
    // blockDim = (32, 4): x = 32 lanes in a warp (unused), y = 4 warps stacked vertically in a block.
    //   - threadIdx.y (0..3) acts as warpIdx within the block.
    //   - warpM (0..63 for M=1024): global warp-tile row across all of C.
    //   - warpN (0..63 for N=1024): global warp-tile col across all of C (1 warp wide per block).
    const int warpM = blockIdx.y * blockDim.y + threadIdx.y; // Global 16x16 tile row
    const int warpN = blockIdx.x;                            // Global 16x16 tile col

    // Convert warp-tile coordinates -> top-left element (row, col) in matrix C
    // (Same as CUDA-core blockIdx*blockDim + threadIdx, just * 16 instead of * 1!)
    const int row = warpM * WMMA_M;
    const int col = warpN * WMMA_N;

    // Exit if warp is mapped completely outside the padded matrix
    if (row >= M || col >= N)
        return;

    // 2. Declare fragments
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

    // Python: c_frag = np.zeros((16, 16), dtype=np.float32)
    wmma::fill_fragment(c_frag, 0.0f);

    // 3. Loop over the K dimension, sliding the 16x16 window
    // Python: for k in range(0, K, 16):
    for (int k = 0; k < K; k += WMMA_K) {
        // Load tiles. The trailing argument is the leading dimension (row stride) of the matrix.
        // Python: a_frag = matA[row : row+16, k : k+16]
        wmma::load_matrix_sync(a_frag, matA + (row * K) + k, K);
        // Python: b_frag = matB[k : k+16, col : col+16]
        wmma::load_matrix_sync(b_frag, matB + (k * N) + col, N);

        // Accumulate
        // Python: c_frag += a_frag @ b_frag
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    // 4. Store the resulting tile back to global memory
    // Python: matC[row : row+16, col : col+16] = c_frag
    wmma::store_matrix_sync(matC + (row * N) + col, c_frag, N, wmma::mem_row_major);
}

int main() {
    const int M = 1024;
    const int N = 1024;
    const int K = 1024;

    half *hostMatA, *hostMatB;
    float* hostMatC;
    half *deviceMatA, *deviceMatB;
    float* deviceMatC;
    initializeMatrix<half>(hostMatA, deviceMatA, M, K, __float2half(2.0f));
    initializeMatrix<half>(hostMatB, deviceMatB, K, N, __float2half(3.0f));
    initializeMatrix<float>(hostMatC, deviceMatC, M, N, 0.0f);

    // 1 warp (32 threads) paints one 16x16 tile of C.
    // 1 block stacks 4 warps vertically (blockDim = (32, 4) = 128 threads) -> paints a 64x16 strip of C.
    const int warpsPerBlock = 4;
    dim3 blockDim(32, warpsPerBlock);

    // Grid = number of 64x16 blocks needed to cover M x N (for 1024x1024: 64 wide x 16 tall = 1,024 blocks = 4,096 warps).
    //   - gridDim.x (width / cols):  N / 16       (each block is 1 warp = 16 cols wide)
    //   - gridDim.y (height / rows): ceil(M / 64) (each block is 4 warps = 64 rows tall)
    dim3 gridDim(N / WMMA_N, (M + (WMMA_M * warpsPerBlock) - 1) / (WMMA_M * warpsPerBlock));

    // Launch Kernel
    wmmaMatmulAnySize<<<gridDim, blockDim>>>(deviceMatA, deviceMatB, deviceMatC, M, N, K);
    cudaDeviceSynchronize();

    // Copy result back from Device to Host, stripping away the padding
    cudaMemcpy2D(hostMatC, N * sizeof(float), deviceMatC, N * sizeof(float), N * sizeof(float), M, cudaMemcpyDeviceToHost);

    // Verify output. C should equal K * 2.0 * 3.0 = 50 * 6.0 = 300.0
    std::cout << "Top-left element: " << hostMatC[0] << std::endl;
    std::cout << "Bottom-right element: " << hostMatC[(M - 1) * N + (N - 1)] << std::endl;

    if (hostMatC[0] == 300.0f) {
        std::cout << "Success! Arbitrary size matmul matched expected value." << std::endl;
    }

    freeMatrix<half>(hostMatA, deviceMatA);
    freeMatrix<half>(hostMatB, deviceMatB);
    freeMatrix<float>(hostMatC, deviceMatC);

    return 0;
}
