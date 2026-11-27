# Lecture 8–10: FP32 MatMul Kernel Ladder (Numba CUDA)

Benchmark results for `my_matmul_kernels.py` across **T4**, **A100-SXM4-40GB**, and **H100 80GB HBM3** via Modal (`run_modal_ncu.py`).

- **Problem size:** `(2048, 2048) × (2048, 2048)` FP32 (`17.18 GFLOPs`)
- **Timing:** Median of 10 CUDA-event timed iterations after 3 warmups (`CUPY_TF32=0` so cuBLAS runs true FP32)
- **Verification:** Every kernel verified against `cp.matmul` (`rtol=1e-4, atol=1e-4`)

---

## Side-by-Side Ladder Results (`2048 × 2048 × 2048`, FP32)

| Rung | Config | Tesla T4 (SM 7.5) | A100-SXM4-40GB (SM 8.0) | H100 80GB HBM3 (SM 9.0) |
| --- | --- | --- | --- | --- |
| **cuBLAS (`cp.matmul`)** | True FP32 (`CUPY_TF32=0`) | **6.074 ms** · 2,828.4 GFLOP/s (100.0%) | **1.268 ms** · 13,546.4 GFLOP/s (100.0%) | **0.371 ms** · 46,331.9 GFLOP/s (100.0%) |
| **Kernel 1: Naive** | `x -> out_row`, `(32, 32)` | 288.556 ms · 59.5 GFLOP/s (2.1%) | 59.021 ms · 291.1 GFLOP/s (2.1%) | 35.156 ms · 488.7 GFLOP/s (1.1%) |
| **Kernel 2: Coalesced** | `x -> out_col`, `(32, 32)` | 73.412 ms · 234.0 GFLOP/s (8.3%) | 22.392 ms · 767.2 GFLOP/s (5.7%) | 13.554 ms · 1,267.5 GFLOP/s (2.7%) |
| **Kernel 3: Shared Memory** | `TILE_DIM=32`, `(32, 32)` | 20.525 ms · 837.0 GFLOP/s (29.6%) | 3.667 ms · 4,685.1 GFLOP/s (34.6%) | 2.290 ms · 7,502.9 GFLOP/s (16.2%) |
| **Kernel 4: 1D Tiled** | `BM=32, BN=32, BK=32, TM=8` | 20.566 ms · 835.4 GFLOP/s (29.5%) | 5.022 ms · 3,421.1 GFLOP/s (25.3%) | 3.346 ms · 5,134.4 GFLOP/s (11.1%) |
| **Kernel 5: 2D Tiled** | `BM=64, BN=64, BK=16, TM=4, TN=4` | 13.256 ms · 1,296.0 GFLOP/s (45.8%) | 3.446 ms · 4,985.8 GFLOP/s (36.8%) | 2.057 ms · 8,351.7 GFLOP/s (18.0%) |
| **Kernel 6: Warp Tiled** | `BM=64, BN=64, BK=16, WM=16, WN=32, TM=4, TN=4` | **9.799 ms** · **1,753.3 GFLOP/s (62.0%)** | **3.109 ms** · **5,526.1 GFLOP/s (40.8%)** | **1.707 ms** · **10,062.4 GFLOP/s (21.7%)** |
| **Speedup (K6 vs. K1)** | — | **29.4×** | **19.0×** | **20.6×** |

---

## Key Observations

1. **Coalescing (`Kernel 1 -> Kernel 2`): 2.6×–3.9× speedup across all 3 GPUs**
   - Switching `threadIdx.x` from `out_row` to `out_col` drops warp memory traffic from **33 → 5 sectors** per `k` step (1 broadcast on `A` + 4 coalesced on `B`, and `32 → 4` on `C` stores). T4 sees the biggest relative jump (**3.9×**) due to its narrower GDDR6 memory bandwidth.
2. **Shared Memory Tiling (`Kernel 2 -> Kernel 3`): 3.6×–6.1× speedup**
   - Staging `32×32` tiles in SMEM (8 KiB/block) cuts HBM reads by **32×** (`65,536 -> 2,048` reads per K-tile per block): T4 `234 -> 837`, A100 `767 -> 4,685`, H100 `1,268 -> 7,503 GFLOP/s`.
3. **Why Kernel 4 (`BM=32, BN=32, TM=8`) matched/dipped below Kernel 3 in Numba:**
   - With `BM=BN=32, TM=8`, each block only launches `128` threads (4 warps) vs. `1024` threads in Kernel 3, reducing latency hiding without increasing HBM reuse (still `32×`).
   - In Numba CUDA, dynamic indexing into `cuda.local.array` without `#pragma unroll` can also prevent full register promotion (something CUDA C++ with `#pragma unroll` and larger `BM=BN=64` avoids in Assignment 2!).
4. **2D Thread Tiling (`Kernel 5`) & Explicit Warp Tiling (`Kernel 6`):**
   - Growing the block tile to `64×64` (`BK=16`, still 8 KiB SMEM) doubles HBM reuse to **64×** and drops SMEM loads/FMA to **0.50**.
   - Explicit `16×32` warp tiling + transposed `sh_memA` (`BK × BM`) + vectorized 4-float loads removes bank conflicts on both `sh_memA` and `sh_memB` and cuts warp SMEM floats from `72 -> 48`, reaching **62.0% cuBLAS on T4 (1,753 GFLOP/s, 29.4× over Naive)**, **40.8% on A100 (5,526 GFLOP/s, 19.0×)**, and **21.7% on H100 (10,062 GFLOP/s, 20.6×)**.
5. **Why `% cuBLAS` drops across T4 (62%) → A100 (41%) → H100 (22%):**
   - cuBLAS FP32 scales **16.4×** from T4 (`2.8 TFLOP/s`) → A100 (`13.5 TFLOP/s`) → H100 (`46.3 TFLOP/s`). Keeping H100's massive FP32 pipelines saturated requires CUDA C++ (`reinterpret_cast<float4*>`, `#pragma unroll`, `WMITER × WNITER` warp sub-tiling, `cp.async` double-buffering, and shape-specific autotuning) — the exact focus of Assignment 2!

---

## Reproducing

```bash
# Run the full ladder benchmark on T4 / A100 / H100
modal run run_modal_ncu.py::ladder --gpu T4   --m 2048 --k 2048 --n 2048
modal run run_modal_ncu.py::ladder --gpu A100 --m 2048 --k 2048 --n 2048
modal run run_modal_ncu.py::ladder --gpu H100 --m 2048 --k 2048 --n 2048

# Generate Nsight Compute (.ncu-rep) reports locally into ncu_reports/<gpu>/
modal run run_modal_ncu.py::ncu --gpu T4

# Run 216-config grid-search autotuner for Kernel 6
modal run run_modal_ncu.py::autotune --gpu H100 --m 2048 --k 2048 --n 2048
```
