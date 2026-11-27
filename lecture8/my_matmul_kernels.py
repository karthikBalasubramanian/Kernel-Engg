import argparse
from itertools import product
import json
import time

from numba import cuda, float32
import cupy as cp
import numpy as np


ceil_div = lambda a, b: (a + b - 1) // b

# Hardware & vectorization constants (all tile hyperparameters BM/BN/BK/WM/WN/TM/TN
# are passed into kernel factories below so Numba freezes them as compile-time constants)
WARP_SIZE = 32
LOAD_SIZE = 4  # Vectorized load width (4 floats = 16 bytes = float4)




@cuda.jit
def my_naive_matmul(matA, matB, matC, M, K, N):
    # Always think a kernel from a block's thread point of view.
    # Lets say we want to know the value of C[i, j], where (i, j) is the current thread's global 2D index,
    # we do multiply add of A[i, :] and B[:, j] for all K iterations.
    out_row = cuda.threadIdx.x + cuda.blockIdx.x * cuda.blockDim.x # generally we will assign this to out_col but for the sake of naive kernel we will assign this thread idx to out_row.
    out_col = cuda.threadIdx.y + cuda.blockIdx.y * cuda.blockDim.y
    dot_product = float32(0.0)
    if out_col >= N or out_row >= M:
        return 
    
    # a multiply-add for (M, K) X (K, N) happens in K dimension, the common dimension. so we will iterate over k
    for k in range(K):
        dot_product += matA[out_row, k] * matB[k, out_col]
    
    matC[out_row, out_col] = dot_product
    
@cuda.jit
def my_mem_coalesced_matmul(matA, matB, matC, M, K, N):
    # The previous Kernel was doing uncoalesced memory access in matA, let me explain what that means
    # lets say thread 0 in warp A loads matA[0,:] and iterates over K
    # at the same time, thread 1 in warp A loads [1,:] and iterates over K
    # These two rows are NOT nearby, They are K * sizeof(float) apart. So effectively we are doing 32 diff memory access, each one separated by e.g. 4 KB (if K=1024) or 4.8 KB here (K=1200, 4-byte floats).
    # hence there will be 32 crates accessed from A but only 1 crate accessed from B , because
    # thread 1= C[I, J] will need A[I, :] and B [:, J] for K iterations 
    # thread 2= C[I+1, J] will need A[I+1, :] and B [:, J] for K iterations 
    # instead of doing 32 different memory access for A[i, :]
    # lets do this 
    # thread 1 = C[I, J] will need A[I,:] and B[:, J] for K iterations 
    # thread 2 = C[I, J+1] will still need A[I,:] and B[:, J+1] for K iterations
    # now if you see we are moving across columns in B but we use the same A crate for the warp. So total crates access will reduce from 33 to 5
    # (1 crate = 32B sector: 32 from A + 1 broadcast from B -> 1 broadcast from A + 4 coalesced from B; matC store also drops 32 -> 4)
    # this is coalesced memory access
    out_row = cuda.threadIdx.y + cuda.blockIdx.y * cuda.blockDim.y 
    out_col = cuda.threadIdx.x + cuda.blockIdx.x * cuda.blockDim.x
    dot_product = float32(0.0)
    if out_col >= N or out_row >= M:
        return     
    # a multiply-add for (M, K) X (K, N) happens in K dimension, the common dimension. so we will iterate over k
    for k in range(K):
        dot_product += matA[out_row, k] * matB[k, out_col]
    
    matC[out_row, out_col] = dot_product


def make_shared_memory_matmul(TILE_DIM=32):
    @cuda.jit
    def my_shared_memory_matmul(matA, matB, matC, M, K, N):
        # --- Motivation ---
        # Kernel 2 coalesced global loads (5 sectors), but every thread still fetches A and B from HBM
        # (~400-800 cycles) on every k step.
        #
        # --- Key Idea (Thread Block vs. Tile) ---
        # - Thread block = the workers: 32x32 = 1024 threads on one SM sharing fast on-chip Shared Memory (SMEM).
        # - Tile         = the data: a 32x32 sub-matrix of matA, matB, or matC.
        # Full matA and matB won't fit in SMEM (e.g., 228 KB/SM on H100), but two 32x32 float32 tiles
        # only take 32 * 32 * 4 bytes * 2 = 8192 bytes (8 KiB) per thread block.
        #
        # --- Why 32x Reuse (and not 1024x)? ---
        # Even though a thread block has 1024 threads, each single element in SMEM is needed by 32 of them:
        # - tileA[r, k] is reused by the 32 threads in row r (tx = 0..31) computing C[r, 0..31].
        # - tileB[k, c] is reused by the 32 threads in col c (ty = 0..31) computing C[0..31, c].
        # Per K-tile across all 1024 threads:
        #   Without SMEM: 1024 threads * (32 A + 32 B) = 65,536 HBM reads
        #   With SMEM:    1024 (tileA) + 1024 (tileB)  =  2,048 HBM reads  -->  32x fewer HBM reads!
        #
        # --- Algorithm (dot products are additive, so slide a 32-wide tile across all of K) ---
        # For each tile along K:
        #   1. Cooperatively load 32x32 tileA and tileB from HBM into SMEM (1 element per thread)
        #   2. syncthreads()  -- wait until all 1024 threads finish loading both tiles
        #   3. Compute partial dot product (32 multiply-adds from fast SMEM)
        #   4. syncthreads()  -- wait until all warps finish reading before the next tile overwrites SMEM

        tx = cuda.threadIdx.x # col index wrt to block/tile
        ty = cuda.threadIdx.y # row index wrt to block/tile

        sh_memA = cuda.shared.array(shape=(TILE_DIM, TILE_DIM), dtype=float32)
        sh_memB = cuda.shared.array(shape=(TILE_DIM, TILE_DIM), dtype=float32)

        out_row = cuda.blockIdx.y * cuda.blockDim.y + ty
        out_col = cuda.blockIdx.x * cuda.blockDim.x + tx

        total_tiles = (K + TILE_DIM - 1) // TILE_DIM # we cannot use ceil_div inside the cuda kernel
        dot_product = float32(0.0)

        for t in range(total_tiles):
            # fill up sh_memA and sh_memB
            tile_row = t * TILE_DIM + ty
            tile_col = t * TILE_DIM + tx

            if out_row < M and tile_col < K:
                sh_memA[ty, tx] = matA[out_row, tile_col]
            else:
                sh_memA[ty, tx] = float32(0.0)
            if out_col < N and tile_row < K:
                sh_memB[ty, tx] = matB[tile_row, out_col]
            else:
                sh_memB[ty, tx] = float32(0.0)

            cuda.syncthreads() # IMPORTANT: Wait for all threads across the block to finish loading before anyone starts computing

            # read from sh_memA and sh_memB
            for i in range(TILE_DIM):
                dot_product += sh_memA[ty, i] * sh_memB[i, tx]

            cuda.syncthreads() # IMPORTANT: Wait for all threads to finish computing before the next tile overwrites SMEM

        if out_row < M and out_col < N:
            matC[out_row, out_col] = dot_product

    return my_shared_memory_matmul


def make_one_d_tiled_matmul(BM=32, BN=32, BK=32, TM=8):
    NT = (BM * BN) // TM

    @cuda.jit
    def my_one_d_tiled_mat_mul(matA, matB, matC, M, K, N):
        """
        my_shared_memory_matmul (Kernel 3) staged BM x BK and BK x BN tiles of matA and matB in Shared Memory (SMEM),
        which cut HBM reads by 32x. However, it still bottlenecks on:
        - MIO (Memory Input/Output) Throttling: even with ~0 bank conflicts, every 1 FMA issues 2 SMEM loads
          (tileA + tileB), flooding the SM's MIO queue faster than it can drain.

        In Kernel 3 we used 1 register accumulator (dot_product). Registers are not in off-chip HBM — they
        live right inside each SM's register file (65,536 32-bit registers per SM on H100) and are even faster than SMEM.

        What we do in Kernel 4 (1D thread tiling along M; BM=32, BN=32, BK=32, TM=8, NT=(BM*BN)//TM=128):
        1. Bring tileA (BM x BK) and tileB (BK x BN) into SMEM just like Kernel 3.
        2. Instead of 1 thread computing 1 cell of matC, each thread computes TM = 8 vertical cells
           (same column, TM consecutive rows) using TM register accumulators (thread_results[0..TM-1]).
        3. The MIO payoff: because all TM cells share the same column, each thread loads b_val from tileB ONCE
           into a register and reuses it across all TM FMAs — cutting SMEM loads from 16 -> 9 per 8 FMAs.
        4. Fewer threads doing more work: M * N / TM = 1000 * 800 / 8 = 100,000 threads total (instead of 800,000),
           and NT = (BM * BN) // TM = 128 threads (4 warps) per block instead of 1024 (32 warps).
        5. Each thread cooperatively loads (BM*BK)//NT = 8 elements of tileA and (BK*BN)//NT = 8 elements of tileB
           into SMEM, accumulates thread_results[0..TM-1] across all K-tiles, and writes its TM cells to matC.
        """
        # 1. Shared memory (SMEM) tiles — allocated ONCE per thread block (not per thread).
        shmem_A = cuda.shared.array(shape=(BM, BK), dtype=float32)
        shmem_B = cuda.shared.array(shape=(BK, BN), dtype=float32)

        # 2. Thread & Block coordinates (1D block of NT = 128 threads = 4 warps)
        tid = cuda.threadIdx.x
        thread_col = tid % BN               # 0..31: which column in the output tile
        thread_row_base = (tid // BN) * TM  # 0, 8, 16, or 24: top row of this thread's TM-row strip

        block_row = cuda.blockIdx.y * BM
        block_col = cuda.blockIdx.x * BN

        # 3. Per-thread register accumulators
        thread_results = cuda.local.array(TM, dtype=float32)
        for tm in range(TM):
            thread_results[tm] = float32(0.0)

        # 4. Slide a BK-wide window across ALL of K
        for bk_offset in range(0, K, BK):
            # Phase 1a: Cooperatively load shmem_A
            for i in range(tid, BM * BK, NT):
                r = i // BK
                c = i % BK
                global_a_row = block_row + r
                global_a_col = bk_offset + c
                if global_a_row < M and global_a_col < K:
                    shmem_A[r, c] = matA[global_a_row, global_a_col]
                else:
                    shmem_A[r, c] = float32(0.0)

            # Phase 1b: Cooperatively load shmem_B
            for i in range(tid, BK * BN, NT):
                r = i // BN
                c = i % BN
                global_b_row = bk_offset + r
                global_b_col = block_col + c
                if global_b_row < K and global_b_col < N:
                    shmem_B[r, c] = matB[global_b_row, global_b_col]
                else:
                    shmem_B[r, c] = float32(0.0)

            cuda.syncthreads()

            # Phase 2: Register-tiled compute (reuse b_val across TM rows!)
            for dot_k in range(BK):
                b_val = shmem_B[dot_k, thread_col]
                for tm in range(TM):
                    thread_results[tm] += shmem_A[thread_row_base + tm, dot_k] * b_val

            cuda.syncthreads()

        # 5. Phase 3: Write this thread's TM finished accumulators to matC (HBM)
        out_col = block_col + thread_col
        for tm in range(TM):
            out_row = block_row + thread_row_base + tm
            if out_row < M and out_col < N:
                matC[out_row, out_col] = thread_results[tm]

    return my_one_d_tiled_mat_mul


def make_two_d_tiled_matmul(BM=64, BN=64, BK=16, TM=4, TN=4):
    NT = (BM * BN) // (TM * TN)
    patches_per_row = BN // TN

    @cuda.jit
    def my_two_d_tiled_mat_mul(matA, matB, matC, M, K, N):
        """
        Intuition:
        Kernel 3 staged tiles in Shared Memory (SMEM), cutting HBM reads by 32x, but still issued
        2 SMEM reads per 1 FMA — causing MIO throttling.
        Kernel 4 introduced 1D thread tiling along M, where each thread computed TM vertical cells in matC
        and reused each tileB load across TM FMAs — dropping SMEM reads from 2 to (1 + 1/TM) per FMA
        (e.g., 1.125 for TM = 8). Because tileA still cost 1 read/FMA, 1D tiling can never drop below 1 read/FMA.

        What we do in Kernel 5 (2D thread tiling: TM x TN patch per thread):
        1. Bring tileA (BM x BK) and tileB (BK x BN) into SMEM, just like Kernels 3 and 4.
        2. Each thread now owns a 2D (TM x TN) patch of matC using TM * TN register accumulators
           (exploiting the SM's fast register file, up to 255 32-bit registers per thread).
        3. At each dot_k step, each thread loads:
           - reg_M (TM x 1): a vertical column slice of sh_memA -> sh_memA[row_base + 0..TM-1, dot_k]
           - reg_N (1 x TN): a horizontal row slice of sh_memB  -> sh_memB[dot_k, col_base + 0..TN-1]
           and computes their (TM x 1) x (1 x TN) outer product in registers!
        4. The MIO payoff: every (TM + TN) SMEM reads now drive (TM * TN) FMAs in registers:
           - SMEM reads per FMA = (TM + TN) / (TM * TN) = 1/TN + 1/TM
           - e.g., TM = TN = 4 -> (4 + 4) / 16 = 0.50 reads/FMA (4x fewer than Kernel 3)
           - e.g., TM = TN = 8 -> (8 + 8) / 64 = 0.25 reads/FMA (8x fewer than Kernel 3)
           This dramatically increases Arithmetic Intensity (FLOPs / Memory Access).
        """
        # 1. Shared memory (SMEM) tiles — allocated ONCE per thread block (8 KiB for 64x16 + 16x64).
        sh_memA = cuda.shared.array(shape=(BM, BK), dtype=float32)
        sh_memB = cuda.shared.array(shape=(BK, BN), dtype=float32)

        # 2. Thread & Block coordinates
        tid = cuda.threadIdx.x
        thread_patch_row_base = TM * (tid // patches_per_row)
        thread_patch_col_base = TN * (tid % patches_per_row)

        block_row = cuda.blockIdx.y * BM
        block_col = cuda.blockIdx.x * BN

        # 3. Per-thread register arrays (dot_products MUST be zero-initialized since we use +=)
        dot_products = cuda.local.array(shape=(TM, TN), dtype=float32)
        reg_M = cuda.local.array(TM, dtype=float32)
        reg_N = cuda.local.array(TN, dtype=float32)

        for i in range(TM):
            for j in range(TN):
                dot_products[i, j] = float32(0.0)

        # 4. Slide a BK-wide window across ALL of K
        for bk_offset in range(0, K, BK):
            # Part 1: Cooperatively load HBM -> SMEM
            for i in range(tid, BM * BK, NT):
                r = i // BK
                c = i % BK
                global_a_row = block_row + r
                global_a_col = bk_offset + c
                if global_a_row < M and global_a_col < K:
                    sh_memA[r, c] = matA[global_a_row, global_a_col]
                else:
                    sh_memA[r, c] = float32(0.0)

            for j in range(tid, BK * BN, NT):
                r = j // BN
                c = j % BN
                global_b_row = bk_offset + r
                global_b_col = block_col + c
                if global_b_row < K and global_b_col < N:
                    sh_memB[r, c] = matB[global_b_row, global_b_col]
                else:
                    sh_memB[r, c] = float32(0.0)

            cuda.syncthreads()

            # Part 2: Register-tiled outer products across this K-tile
            for dot_k in range(BK):
                for tm in range(TM):
                    reg_M[tm] = sh_memA[tm + thread_patch_row_base, dot_k]
                for tn in range(TN):
                    reg_N[tn] = sh_memB[dot_k, tn + thread_patch_col_base]
                for i in range(TM):
                    for j in range(TN):
                        dot_products[i, j] += reg_M[i] * reg_N[j]

            cuda.syncthreads()

        # 5. Part 3: Write finished (TM x TN) patch C back to HBM once
        for i in range(TM):
            for j in range(TN):
                global_c_row = block_row + thread_patch_row_base + i
                global_c_col = block_col + thread_patch_col_base + j
                if global_c_row < M and global_c_col < N:
                    matC[global_c_row, global_c_col] = dot_products[i, j]

    return my_two_d_tiled_mat_mul
                

        

def make_warp_tiled_matmul(BM=64, BN=64, BK=16, WM=16, WN=32, TM=4, TN=4):
    """
    Factory that builds a compile-time specialized Kernel 6 (@cuda.jit) for any valid
    (BM, BN, BK, WM, WN, TM, TN) hyperparameter tuple.

    Why a factory instead of passing BM..TN as runtime kernel args?
    Numba requires cuda.shared.array and cuda.local.array shapes to be compile-time constants.
    Capturing them in a closure freezes them at JIT compile time so you can pass tile sizes
    cleanly at activation time AND run a grid-search autotuner over them!

    Intuition:
    Kernel 5 (my_two_d_tiled_mat_mul) read (TM + TN) elements from sh_memA and sh_memB
    to compute a (TM x TN) outer product per thread, boosting thread-level arithmetic intensity.
    However, it ignored how Warps — the intermediate level between a Block and a Thread
    (every warp has 32 lanes/threads) — were laid out across the block tile:
    - In Kernel 5, Warp 0 (tid 0..31) stretched into a thin (8 x 64) strip, needing 8 + 64 = 72 unique
      SMEM floats per dot_k for 512 FMAs (and hitting a 2-way bank conflict on sh_memB).
    - Also, storing sh_memA as (BM x BK) meant reg_M loads were stride-BK (non-contiguous) and hit
      2-way/4-way bank conflicts when BK = 16.

    What we do in Kernel 6 (Explicit Warp Tiling + Transposed tileA + Vectorized Loads):
    1. Explicitly tile the (BM x BN) block into (WM x WN) warp tiles (e.g., 16 x 32 -> 4 x 2 = 8 warps),
       each arranged as a 4 x 8 grid of 32 lanes owning (TM x TN) = (4 x 4) patches.
       - By perimeter-vs-area geometry, a compact (16 x 32) warp needs only 16 + 32 = 48 unique SMEM
         floats per dot_k (33% fewer than Kernel 5's 72) for the exact same 512 FMAs, with 0 bank conflicts
         via hardware broadcasts (8-way on tileA, 4-way on tileB):

                             tileB[dot_k, 0..31]  (feeds down each column -> 4-way broadcast!)
                            [0..3] [4..7] [8..11] [12..15] [16..19] [20..23] [24..27] [28..31]
                               |      |       |       |        |        |        |        |
                               v      v       v       v        v        v        v        v
       tileA[dot_k,  0..3 ] -> [L0 ]  [L1 ]   [L2 ]   [L3 ]    [L4 ]    [L5 ]    [L6 ]    [L7 ]
       tileA[dot_k,  4..7 ] -> [L8 ]  [L9 ]   [L10]   [L11]    [L12]    [L13]    [L14]    [L15]
       tileA[dot_k,  8..11] -> [L16]  [L17]   [L18]   [L19]    [L20]    [L21]    [L22]    [L23]
       tileA[dot_k, 12..15] -> [L24]  [L25]   [L26]   [L27]    [L28]    [L29]    [L30]    [L31]
          ^
          (feeds across each row -> 8-way broadcast!)
    2. Transpose sh_memA to shape (BK x BM) during HBM -> SMEM load:
       - Makes reg_M reads sh_memA[dot_k, thread_row + 0..3] contiguous (enabling 128-bit LDS.128 loads,
         4x fewer MIO instructions) and eliminates bank conflicts.
    """
    NT = (BM // TM) * (BN // TN)
    warps_per_BN = BN // WN
    patches_per_warp_tile = WN // TN
    loads_per_row_A = BK // LOAD_SIZE
    loads_per_row_B = BN // LOAD_SIZE
    num_chunks_A = (BM * BK) // LOAD_SIZE
    num_chunks_B = (BK * BN) // LOAD_SIZE

    @cuda.jit
    def my_warp_tiled_mat_mul(matA, matB, matC, M, K, N):
        # 1. Shared memory tiles (sh_memA transposed to BK x BM for LDS.128 & 0 bank conflicts)
        sh_memA = cuda.shared.array(shape=(BK, BM), dtype=float32)
        sh_memB = cuda.shared.array(shape=(BK, BN), dtype=float32)

        # 2. 3-level nested coordinates: Block -> Warp -> Thread patch
        tid = cuda.threadIdx.x
        warp_id = tid // WARP_SIZE
        lane_id = tid % WARP_SIZE

        warp_row = (warp_id // warps_per_BN) * WM
        warp_col = (warp_id % warps_per_BN) * WN

        patch_row = (lane_id // patches_per_warp_tile) * TM
        patch_col = (lane_id % patches_per_warp_tile) * TN

        thread_row = warp_row + patch_row
        thread_col = warp_col + patch_col

        block_row = cuda.blockIdx.y * BM
        block_col = cuda.blockIdx.x * BN

        # 3. Per-thread register arrays
        dot_products = cuda.local.array(shape=(TM, TN), dtype=float32)
        reg_M = cuda.local.array(TM, dtype=float32)
        reg_N = cuda.local.array(TN, dtype=float32)

        for i in range(TM):
            for j in range(TN):
                dot_products[i, j] = float32(0.0)

        # 4. Slide a BK-wide window across ALL of K
        for bk_offset in range(0, K, BK):
            # Phase 1a (Move 1): Load matA (HBM) -> sh_memA (SMEM, TRANSPOSED!)
            for i in range(tid, num_chunks_A, NT):
                a_row = i // loads_per_row_A
                a_col = (i % loads_per_row_A) * LOAD_SIZE
                global_a_row = block_row + a_row
                global_a_col = bk_offset + a_col

                if global_a_row < M and global_a_col + 3 < K:
                    sh_memA[a_col + 0, a_row] = matA[global_a_row, global_a_col + 0]
                    sh_memA[a_col + 1, a_row] = matA[global_a_row, global_a_col + 1]
                    sh_memA[a_col + 2, a_row] = matA[global_a_row, global_a_col + 2]
                    sh_memA[a_col + 3, a_row] = matA[global_a_row, global_a_col + 3]
                else:
                    for offset in range(LOAD_SIZE):
                        if global_a_row < M and global_a_col + offset < K:
                            sh_memA[a_col + offset, a_row] = matA[global_a_row, global_a_col + offset]
                        else:
                            sh_memA[a_col + offset, a_row] = float32(0.0)

            # Phase 1b (Move 2): Load matB (HBM) -> sh_memB (SMEM, NOT transposed)
            for i in range(tid, num_chunks_B, NT):
                b_row = i // loads_per_row_B
                b_col = (i % loads_per_row_B) * LOAD_SIZE
                global_b_row = bk_offset + b_row
                global_b_col = block_col + b_col

                if global_b_row < K and global_b_col + 3 < N:
                    sh_memB[b_row, b_col + 0] = matB[global_b_row, global_b_col + 0]
                    sh_memB[b_row, b_col + 1] = matB[global_b_row, global_b_col + 1]
                    sh_memB[b_row, b_col + 2] = matB[global_b_row, global_b_col + 2]
                    sh_memB[b_row, b_col + 3] = matB[global_b_row, global_b_col + 3]
                else:
                    for offset in range(LOAD_SIZE):
                        if global_b_row < K and global_b_col + offset < N:
                            sh_memB[b_row, b_col + offset] = matB[global_b_row, global_b_col + offset]
                        else:
                            sh_memB[b_row, b_col + offset] = float32(0.0)

            cuda.syncthreads()

            # Phase 2 (Move 3): Vectorized SMEM -> Register loads + Outer Product
            for dot_k in range(BK):
                for i in range(0, TM, LOAD_SIZE):
                    reg_M[i + 0] = sh_memA[dot_k, thread_row + i + 0]
                    reg_M[i + 1] = sh_memA[dot_k, thread_row + i + 1]
                    reg_M[i + 2] = sh_memA[dot_k, thread_row + i + 2]
                    reg_M[i + 3] = sh_memA[dot_k, thread_row + i + 3]

                for j in range(0, TN, LOAD_SIZE):
                    reg_N[j + 0] = sh_memB[dot_k, thread_col + j + 0]
                    reg_N[j + 1] = sh_memB[dot_k, thread_col + j + 1]
                    reg_N[j + 2] = sh_memB[dot_k, thread_col + j + 2]
                    reg_N[j + 3] = sh_memB[dot_k, thread_col + j + 3]

                for i in range(TM):
                    for j in range(TN):
                        dot_products[i, j] += reg_M[i] * reg_N[j]

            cuda.syncthreads()

        # 5. Phase 3: Write this thread's finished (TM x TN) patch to matC
        abs_row_base = block_row + thread_row
        abs_col_base = block_col + thread_col
        for i in range(TM):
            for j in range(TN):
                out_row = abs_row_base + i
                out_col = abs_col_base + j
                if out_row < M and out_col < N:
                    matC[out_row, out_col] = dot_products[i, j]

    return my_warp_tiled_mat_mul


# -----------------------------------------------------------------------------
# Grid-Search Autotuner for Kernel 6: (BM, BN, BK, WM, WN, TM, TN)
# -----------------------------------------------------------------------------
SEARCH_SPACE = {
    "BM": [32, 64, 128],
    "BN": [32, 64, 128],
    "BK": [8, 16, 32],
    "WM": [16, 32, 64],
    "WN": [16, 32, 64],
    "TM": [4, 8],
    "TN": [4, 8],
}


def is_valid_config(BM, BN, BK, WM, WN, TM, TN, max_smem_bytes=48 * 1024):
    """Filter out mathematically or hardware-invalid tile combinations before JIT compiling."""
    if BM % WM != 0 or BN % WN != 0:
        return False
    if WM % TM != 0 or WN % TN != 0:
        return False
    if (WM // TM) * (WN // TN) != WARP_SIZE:
        return False
    NT = (BM // TM) * (BN // TN)
    if NT < WARP_SIZE or NT > 1024:
        return False
    if BK % LOAD_SIZE != 0 or BN % LOAD_SIZE != 0 or TM % LOAD_SIZE != 0 or TN % LOAD_SIZE != 0:
        return False
    if (BM * BK + BK * BN) * 4 > max_smem_bytes:
        return False
    if (TM * TN) + (TM + TN) + 24 > 255:
        return False
    return True


def generate_valid_configs(search_space=SEARCH_SPACE):
    keys = ["BM", "BN", "BK", "WM", "WN", "TM", "TN"]
    return [
        dict(zip(keys, vals))
        for vals in product(*(search_space[k] for k in keys))
        if is_valid_config(*vals)
    ]


def benchmark_fn(fn, warmup=5, iters=20):
    """Time a GPU callable using CUDA events; returns median latency in ms."""
    for _ in range(warmup):
        fn()
    cp.cuda.Device().synchronize()

    times_ms = []
    for _ in range(iters):
        start = cp.cuda.Event()
        end = cp.cuda.Event()
        start.record()
        fn()
        end.record()
        end.synchronize()
        times_ms.append(cp.cuda.get_elapsed_time(start, end))
    return float(np.median(times_ms))


def run_grid_search(M=2048, K=2048, N=2048, warmup=5, iters=20, save_path="best_matmul_config.json"):
    configs = generate_valid_configs()
    print(f"\n=== Grid Search Autotuner: ({M}, {K}) x ({K}, {N}) | {len(configs)} valid configs ===")

    rng = cp.random.default_rng(42)
    matA = rng.standard_normal((M, K), dtype=cp.float32)
    matB = rng.standard_normal((K, N), dtype=cp.float32)
    matC = cp.zeros((M, N), dtype=cp.float32)

    flops = 2.0 * M * N * K
    ref_C = cp.matmul(matA, matB)
    cublas_ms = benchmark_fn(lambda: cp.matmul(matA, matB), warmup=warmup, iters=iters)
    cublas_gflops = flops / (cublas_ms * 1e-3) / 1e9
    print(f"cuBLAS baseline: {cublas_ms:.3f} ms ({cublas_gflops:.1f} GFLOP/s)\n")

    header = (
        f"{'#':>3} | {'BM':>3} {'BN':>3} {'BK':>2} | {'WM':>2} {'WN':>2} | "
        f"{'TM':>2} {'TN':>2} | {'NT':>4} {'SMEM':>6} | {'ms':>8} | {'GFLOP/s':>9} | {'%cuBLAS':>7}"
    )
    print(header)
    print("-" * len(header))

    results = []
    t0 = time.time()
    for idx, cfg in enumerate(configs, 1):
        b_m, b_n, b_k = cfg["BM"], cfg["BN"], cfg["BK"]
        w_m, w_n = cfg["WM"], cfg["WN"]
        t_m, t_n = cfg["TM"], cfg["TN"]
        n_t = (b_m // t_m) * (b_n // t_n)
        smem_kib = (b_m * b_k + b_k * b_n) * 4 / 1024.0

        try:
            kernel = make_warp_tiled_matmul(b_m, b_n, b_k, w_m, w_n, t_m, t_n)
            grid = (ceil_div(N, b_n), ceil_div(M, b_m))
            block = (n_t, 1)

            matC.fill(0.0)
            kernel[grid, block](matA, matB, matC, M, K, N)
            cp.cuda.Device().synchronize()
            np.testing.assert_allclose(cp.asnumpy(matC), cp.asnumpy(ref_C), rtol=1e-3, atol=1e-3)

            ms = benchmark_fn(lambda: kernel[grid, block](matA, matB, matC, M, K, N), warmup=warmup, iters=iters)
            gflops = flops / (ms * 1e-3) / 1e9
            pct_cublas = 100.0 * gflops / cublas_gflops

            results.append({**cfg, "NT": n_t, "smem_kib": smem_kib, "ms": round(ms, 4), "gflops": round(gflops, 2), "pct_cublas": round(pct_cublas, 2)})
            print(
                f"{idx:>3} | {b_m:>3} {b_n:>3} {b_k:>2} | {w_m:>2} {w_n:>2} | "
                f"{t_m:>2} {t_n:>2} | {n_t:>4} {smem_kib:>5.1f}K | {ms:>8.3f} | "
                f"{gflops:>9.1f} | {pct_cublas:>6.1f}%"
            )
        except Exception as e:
            print(
                f"{idx:>3} | {b_m:>3} {b_n:>3} {b_k:>2} | {w_m:>2} {w_n:>2} | "
                f"{t_m:>2} {t_n:>2} | {n_t:>4} {smem_kib:>5.1f}K | SKIPPED ({type(e).__name__}: {e})"
            )

    results.sort(key=lambda r: r["ms"])
    print(f"\nGrid search finished in {time.time() - t0:.1f}s ({len(results)}/{len(configs)} configs passed).")
    if results:
        print("\n=== Top 5 Fastest Configs ===")
        for rank, r in enumerate(results[:5], 1):
            print(
                f"  {rank}. BM={r['BM']:>3} BN={r['BN']:>3} BK={r['BK']:>2} "
                f"WM={r['WM']:>2} WN={r['WN']:>2} TM={r['TM']} TN={r['TN']} "
                f"(NT={r['NT']:>3}, SMEM={r['smem_kib']:.1f}K) -> "
                f"{r['ms']:.3f} ms | {r['gflops']:.1f} GFLOP/s ({r['pct_cublas']:.1f}% cuBLAS)"
            )
        with open(save_path, "w") as f:
            json.dump({"M": M, "K": K, "N": N, "cublas_gflops": cublas_gflops, "best": results[0], "all": results}, f, indent=2)
        print(f"Saved results to {save_path}")
    return results
            

            


    

    





    


    
    
    



def run_and_benchmark(name, kernel, grid, block, matA, matB, matC, ref_C_h, M, K, N, cublas_gflops, warmup=3, iters=10):
    """Reset matC, verify correctness once against ref_C_h, then benchmark latency & GFLOP/s."""
    matC.fill(0.0)
    kernel[grid, block](matA, matB, matC, M, K, N)
    cuda.synchronize()
    np.testing.assert_allclose(cp.asnumpy(matC), ref_C_h, rtol=1e-4, atol=1e-4)

    ms = benchmark_fn(lambda: kernel[grid, block](matA, matB, matC, M, K, N), warmup=warmup, iters=iters)
    gflops = (2.0 * M * N * K) / (ms * 1e-3) / 1e9
    pct = 100.0 * gflops / cublas_gflops
    print(f"  {name:<30} | {ms:>8.3f} ms | {gflops:>9.1f} GFLOP/s | {pct:>5.1f}% cuBLAS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MatMul Kernel Ladder (Kernels 1-6) + Autotuner")
    parser.add_argument(
        "--kernel",
        choices=["all", "cublas", "naive", "coalesced", "smem", "1d", "2d", "warp"],
        default="all",
        help="Which kernel to run (use a single kernel name with --profile for clean ncu profiling)",
    )
    parser.add_argument("--size", type=int, nargs=3, default=[1000, 1200, 800], metavar=("M", "K", "N"))
    parser.add_argument("--profile", action="store_true", help="Single launch only (ideal for Nsight Compute `ncu`)")
    parser.add_argument("--autotune", action="store_true", help="Run the 216-config grid search for Kernel 6")
    args = parser.parse_args()

    M, K, N = args.size
    matA = cp.ones(shape=(M, K), dtype=cp.float32) * 2.0
    matB = cp.ones(shape=(K, N), dtype=cp.float32) * 3.0
    matC = cp.zeros(shape=(M, N), dtype=cp.float32)

    cfg4 = dict(BM=32, BN=32, BK=32, TM=8)
    cfg5 = dict(BM=64, BN=64, BK=16, TM=4, TN=4)
    cfg6 = dict(BM=64, BN=64, BK=16, WM=16, WN=32, TM=4, TN=4)

    def build_kernel(key):
        if key == "naive":
            return "Kernel 1: Naive", my_naive_matmul, (ceil_div(M, 32), ceil_div(N, 32)), (32, 32)
        if key == "coalesced":
            return "Kernel 2: Coalesced", my_mem_coalesced_matmul, (ceil_div(N, 32), ceil_div(M, 32)), (32, 32)
        if key == "smem":
            return "Kernel 3: Shared Memory", make_shared_memory_matmul(32), (ceil_div(N, 32), ceil_div(M, 32)), (32, 32)
        if key == "1d":
            return (
                "Kernel 4: 1D Tiled (TM=8)",
                make_one_d_tiled_matmul(**cfg4),
                (ceil_div(N, cfg4["BN"]), ceil_div(M, cfg4["BM"])),
                ((cfg4["BM"] * cfg4["BN"]) // cfg4["TM"], 1),
            )
        if key == "2d":
            return (
                "Kernel 5: 2D Tiled (4x4)",
                make_two_d_tiled_matmul(**cfg5),
                (ceil_div(N, cfg5["BN"]), ceil_div(M, cfg5["BM"])),
                ((cfg5["BM"] // cfg5["TM"]) * (cfg5["BN"] // cfg5["TN"]), 1),
            )
        if key == "warp":
            return (
                "Kernel 6: Warp Tiled (16x32)",
                make_warp_tiled_matmul(**cfg6),
                (ceil_div(N, cfg6["BN"]), ceil_div(M, cfg6["BM"])),
                ((cfg6["BM"] // cfg6["TM"]) * (cfg6["BN"] // cfg6["TN"]), 1),
            )
        raise ValueError(f"Unknown kernel: {key}")

    if args.autotune:
        run_grid_search(M=M, K=K, N=N)
    elif args.profile:
        # Clean single-launch path for Nsight Compute (avoids profiling extra warmup/reference GPU kernels)
        if args.kernel == "cublas":
            matC = cp.matmul(matA, matB)
            cp.cuda.Device().synchronize()
            name = "cuBLAS (cp.matmul)"
        elif args.kernel == "all":
            raise SystemExit("Pass a specific --kernel (cublas|naive|coalesced|smem|1d|2d|warp) with --profile.")
        else:
            name, kernel, grid, block = build_kernel(args.kernel)
            kernel[grid, block](matA, matB, matC, M, K, N)
            cuda.synchronize()
        # Verify on CPU (no extra GPU kernels launched after the profiled kernel!)
        np.testing.assert_allclose(cp.asnumpy(matC), cp.asnumpy(matA) @ cp.asnumpy(matB), rtol=1e-4, atol=1e-4)
        print(f"{name} OK ({M}x{K}x{N})")
    else:
        # Benchmark mode: compute reference & cuBLAS baseline once, then run selected kernel(s)
        ref_C_h = cp.asnumpy(cp.matmul(matA, matB))
        flops = 2.0 * M * N * K
        cublas_ms = benchmark_fn(lambda: cp.matmul(matA, matB), warmup=3, iters=10)
        cublas_gflops = flops / (cublas_ms * 1e-3) / 1e9

        print(f"=== MatMul Ladder: ({M}, {K}) x ({K}, {N}) ===")
        print(f"  {'cuBLAS (cp.matmul)':<30} | {cublas_ms:>8.3f} ms | {cublas_gflops:>9.1f} GFLOP/s | 100.0% cuBLAS")
        print("  " + "-" * 72)

        keys = ["naive", "coalesced", "smem", "1d", "2d", "warp"] if args.kernel == "all" else (
            [] if args.kernel == "cublas" else [args.kernel]
        )
        for key in keys:
            name, kernel, grid, block = build_kernel(key)
            run_and_benchmark(
                name, kernel, grid=grid, block=block,
                matA=matA, matB=matB, matC=matC, ref_C_h=ref_C_h, M=M, K=K, N=N, cublas_gflops=cublas_gflops,
            )
    