# Assignment 2: Climbing the Matmul Ladder, and Tuning It for Three Shapes

**Author:** Karthik Balasubramanian  
**Email:** balasubramaniankarthik102@gmail.com  
**Element $(r, c)$:** `C[430][10621]` (row `430` of `1,024`, column `10621` of `12,288`; row `430` of $X$ times column `10621` of $W$, `4,096` multiply-adds)  
**Discussed with:** None  
**Course:** AI Kernel Engineering Workshop (Vizuara)  
**Date:** December 2026  
**Target Hardware:** NVIDIA H100 SXM (80 GB HBM3, 132 SMs)  
**Target Operation:** $Y = XW$ (FP32 on CUDA cores; Qwen3-8B up-projection $W: 4,096 \times 12,288$)

---

## Hardware, Shapes & Conventions (Reference)

### Table 1: NVIDIA H100 SXM (from Lectures 3, 5, 7, and 9)
- **Streaming Multiprocessors (SMs):** 132, each with four quadrants of 32 FP32 lanes
- **FP32 Peak (CUDA Cores):** 66.9 TFLOP/s
- **Per SM:** 65,536 32-bit registers; up to 2,048 threads (64 warps) in at most 32 blocks; 228 KB of shared memory
- **Per Thread:** at most 255 registers; beyond that (or beyond what `__launch_bounds__` leaves), the compiler spills to local memory
- **Per Block:** at most 1,024 threads; at most 48 KB (49,152 bytes) of shared memory declared as `__shared__` arrays
- **Shared Memory:** 32 banks, each delivering one 4-byte word per tick; address $a$ (in 4-byte words) is in bank $a \bmod 32$
- **HBM3 and L2:** 3.35 TB/s; 50 MB of L2 shared by all SMs
- **Unit of Memory Traffic:** 32-byte sector ("crate")

### Three Target Shapes ($Y = XW$, $K = 4,096$, $N = 12,288$, FP32)

| Shape | $M$ (tokens) | Multiply-adds | Operations ($2MNK$) | Where it happens |
| :--- | ---: | ---: | ---: | :--- |
| **Small** | 128 | 6.44 billion | 12.9 GFLOP | Decode step for a batch of 128 users |
| **Medium** | 1,024 | 51.5 billion | 103 GFLOP | Chunk of a long prompt |
| **Large** | 8,192 | 412 billion | 825 GFLOP | Whole 8,192-token prompt at once |

> **Conventions:** $1\text{ GB} = 10^9\text{ bytes}$, $1\text{ MB} = 10^6\text{ bytes}$, $1\text{ KB} = 1,024\text{ bytes}$ for shared memory ($48\text{ KB} = 49,152\text{ bytes}$). One multiply-add = 2 operations ($2MNK$ total). *Share of cuBLAS* $= t_{\text{cuBLAS}} / t_{\text{ours}}$ (50% means twice as slow).

---

# Part A. The ladder on paper (30 points)

> **Rule (Section 2):** Every problem in Part A is marked **✍️ by hand** and must be answered on paper in your own handwriting (photographed/scanned upright and readable). Do each drawing before writing the corresponding kernel.

---

## Problem 1 (element): Your element, kernels 1 to 3 — ✍️ by hand (6 points)

Use your element `(430, 10621)` of the $M = 1,024$ product. Kernel 1 launches a grid of $(M/32, N/32)$ blocks of $32 \times 32$ threads and computes row `blockIdx.x*32 + threadIdx.x`, column `blockIdx.y*32 + threadIdx.y`; kernel 2 swaps the roles, as in Lecture 7. A block's threads are numbered $x + 32y$ and taken 32 at a time into warps.

### (a) (2 points) — ✍️ by hand
For kernels 1 and 2, give the block, the thread $(x, y)$, the warp number inside the block and the lane that compute your element. Draw the block's $32 \times 32$ patch of $Y$ for each kernel, mark your element, and shade the 31 other elements its warp computes.

#### Arithmetic Verification (Python)
```python
def locate_element(out_row, out_col, block_dim=(32, 32), coalesced=False):
    bx_dim, by_dim = block_dim
    x_coord, y_coord = (out_col, out_row) if coalesced else (out_row, out_col)

    block_x, thread_x = divmod(x_coord, bx_dim)
    block_y, thread_y = divmod(y_coord, by_dim)

    tid = thread_x + bx_dim * thread_y
    warp, lane = divmod(tid, 32)

    label = "Kernel 2 (coalesced)" if coalesced else "Kernel 1 (naive)"
    print(
        f"{label} — Y[{out_row}][{out_col}]\n"
        f"  Block (x, y) : ({block_x}, {block_y})\n"
        f"  Thread (x, y): ({thread_x}, {thread_y})\n"
        f"  Thread ID    : {tid}\n"
        f"  Warp / Lane  : warp {warp}, lane {lane}\n"
    )
```

```text
>>> locate_element(430, 10621, coalesced=False)
Kernel 1 (naive) — Y[430][10621]
  Block (x, y) : (13, 331)
  Thread (x, y): (14, 29)
  Thread ID    : 942
  Warp / Lane  : warp 29, lane 14

>>> locate_element(430, 10621, coalesced=True)
Kernel 2 (coalesced) — Y[430][10621]
  Block (x, y) : (331, 13)
  Thread (x, y): (29, 14)
  Thread ID    : 477
  Warp / Lane  : warp 14, lane 29
```

<!-- Add your scanned/photographed handwritten page(s) below -->
![Problem 1(a) Handwritten — Page 1](handwritten/Problem-1a_page1.png)

![Problem 1(a) Handwritten — Page 2](handwritten/Problem-1a_page2.png)

### (b) (2 points) — ✍️ by hand
At step $k = 0$, draw on the byte line the values of $A$ and of $B$ that your element's warp asks for, in each kernel, with the byte distance between neighbouring requests. $A$'s rows are 16,384 bytes apart and $B$'s 49,152. Count the 32-byte sectors of $A$ and of $B$ the warp needs. Does the rectangular shape change the counts from Lecture 7's square case? Why or why not?

![Problem 1(b) Handwritten](handwritten/Problem-1b.png)

**Why the rectangular shape does not change the sector counts (33 vs. 5):**
- **Kernel 1 (`A` strided, `B` broadcast):** Consecutive lanes read consecutive rows of $A$ that are $4K = 16,384\text{ bytes}$ apart ($\ge 32\text{ bytes}$, true for any $K \ge 8$), so every lane still hits a separate 32-byte sector (32 sectors of $A$). Even if $K$ were $12,288$, consecutive requests in $A$ would be $4 \times 12,288 = 49,152\text{ bytes}$ apart and would still require the exact same 32 sectors. All 32 lanes read the same element `B[0][10621]` (1 sector of $B$).
- **Kernel 2 (`A` broadcast, `B` coalesced):** All 32 lanes read the same element `A[430][0]` (1 sector of $A$). For $B$, at $k = 0$ all 32 lanes read 32 consecutive floats along the same row $0$ ($4\text{ bytes}$ apart = $128\text{ bytes}$), so $B$'s row stride ($49,152\text{ bytes}$) is never crossed; because block columns start at a multiple of 32 (32-byte aligned), those 128 bytes always fit in 4 sectors.
- Thus the sector counts depend only on warp stride and 32-byte alignment, not on whether $M = N = K$.

### (c) (2 points) — ✍️ by hand
Kernel 3 copies $32 \times 32$ chunks into shared memory. At each of the three shapes, how many blocks does it launch, how many times is each value of $A$ fetched from global memory over the whole product, and each value of $B$? Add up the bytes fetched for $A$ and for $B$. The two totals come out equal at every shape; explain why, and what would make them differ.

#### Arithmetic Verification (Python)
```python
def kernel3_traffic(M_list=(128, 1024, 8192), K=4096, N=12288, BM=32, BN=32):
    bytes_per_float = 4
    bytes_per_gb = 1e9

    print(f"Tile: BM={BM}, BN={BN} | K={K}, N={N}\n")
    print(f"{'M':>6} {'Grid (m, n)':>14} {'Blocks':>8} {'A fetches':>10} {'B fetches':>10} {'Bytes A (GB)':>14} {'Bytes B (GB)':>14}")
    print("-" * 82)

    for M in M_list:
        m_blocks = M // BM
        n_blocks = N // BN
        total_blocks = m_blocks * n_blocks

        total_elements_in_A = M * K
        total_elements_in_B = K * N

        fetches_per_element_of_A = n_blocks
        fetches_per_element_of_B = m_blocks

        total_bytes_A = total_elements_in_A * fetches_per_element_of_A * bytes_per_float
        total_bytes_B = total_elements_in_B * fetches_per_element_of_B * bytes_per_float

        gb_fetched_A = total_bytes_A / bytes_per_gb
        gb_fetched_B = total_bytes_B / bytes_per_gb

        grid_str = f"({m_blocks}, {n_blocks})"
        print(
            f"{M:>6} {grid_str:>14} {total_blocks:>8,} "
            f"{fetches_per_element_of_A:>10,} {fetches_per_element_of_B:>10,} "
            f"{gb_fetched_A:>11.3f} GB {gb_fetched_B:>11.3f} GB"
        )
```

```text
>>> kernel3_traffic()
Tile: BM=32, BN=32 | K=4096, N=12288

     M    Grid (m, n)   Blocks  A fetches  B fetches   Bytes A (GB)   Bytes B (GB)
----------------------------------------------------------------------------------
   128       (4, 384)    1,536        384          4       0.805 GB       0.805 GB
  1024      (32, 384)   12,288        384         32       6.442 GB       6.442 GB
  8192     (256, 384)   98,304        384        256      51.540 GB      51.540 GB
```

**Why both totals are equal, and what would make them differ:**
- **Equal at every shape:** Total bytes fetched for $A$ is $(M \cdot K) \cdot (N / B_N) \cdot 4 = 4MNK / B_N$, and total bytes fetched for $B$ is $(K \cdot N) \cdot (M / B_M) \cdot 4 = 4MNK / B_M$. Equivalently, at every $K$-step, each block loads a $32 \times 32$ chunk of $A$ and a $32 \times 32$ chunk of $B$. Because Kernel 3 uses a square tile ($B_M = B_N = 32$), the two totals are always identical.
- **What would make them differ:** Using a **non-square block tile ($B_M \neq B_N$)**, in which case $\text{Bytes}_A / \text{Bytes}_B = B_M / B_N$.

**AI use:** Checked arithmetic and beautified the calculations into Python functions (`locate_element` and `kernel3_traffic`).

---

## Problem 2 (one-d): A few elements of a column — ✍️ by hand (6 points)

Kernel 4 on a toy: a tile of $B_M = B_N = 8$, chunks of $B_K = 4$, and $T_M = 2$, so $8 \cdot 8 / 2 = 32$ threads, one warp. Thread $t$ owns column $t \bmod B_N$ of the tile, rows $\lfloor t / B_N \rfloor \cdot T_M$ to $\lfloor t / B_N \rfloor \cdot T_M + T_M - 1$.

### (a) (2 points) — ✍️ by hand
Draw the $8 \times 8$ tile and write in every cell the thread that owns it.

![Problem 2(a) Handwritten](handwritten/Problem-2_page1.png)

### (b) (2 points) — ✍️ by hand
Draw $A$'s chunk ($8 \times 4$) and $B$'s chunk ($4 \times 8$) as kernel 4 stores them in shared memory, row after row, with the address of every cell. Shade what thread 13 reads at step $k = 2$. How many reads of shared memory, and how many multiply-adds?

![Problem 2(b) Handwritten](handwritten/Problem-2_page2.png)

*Note:* At step $k = 2$, thread 13 performs **3 reads of shared memory** (`As[10]`, `As[14]`, `Bs[21]`) and **2 multiply-adds** (`As[10] * Bs[21]` and `As[14] * Bs[21]`).

### (c) (2 points) — ✍️ by hand
For $T_M = 1, 2, 4$ and $8$ in this toy tile, make a table of threads in the block, whole warps, reads of shared memory for each multiply-add, and sums each thread keeps in registers. Which $T_M$ would you expect to run fastest on a real GPU, and what goes wrong at $T_M = 8$?

![Problem 2(c) Handwritten](handwritten/Problem-2_page3.png)

*Clarification on table headers:* Column 3 gives **reads of shared memory per multiply-add** ($(T_M + 1)/T_M$), and Column 4 gives **sums kept in registers per thread** ($T_M$).

**AI use:** Verified calculations with AI.

---

## Problem 3 (outer): Outer products, with numbers — ✍️ by hand (8 points)

Kernel 5 builds each thread's patch from outer products. Take:
$$A = \begin{pmatrix} 1 & 0 & 2 & 1 \\ 3 & 1 & 0 & 2 \\ 0 & 2 & 1 & 1 \\ 2 & 1 & 1 & 0 \end{pmatrix}, \qquad B = \begin{pmatrix} 2 & 1 & 0 & 1 \\ 1 & 0 & 3 & 2 \\ 0 & 2 & 1 & 1 \\ 1 & 1 & 2 & 0 \end{pmatrix}$$
one $4 \times 4$ tile, one chunk of $B_K = 4$, and four threads with $2 \times 2$ patches. Thread $t$ owns rows $\lfloor t/2 \rfloor \cdot 2$ and the next, columns $(t \bmod 2) \cdot 2$ and the next.

### (a) (3 points) — ✍️ by hand
Write the four outer products, column $k$ of $A$ times row $k$ of $B$ for $k = 0$ to $3$, as four $4 \times 4$ grids of numbers, and add them to get $C$. Check $C[2][1]$ as row 2 of $A$ times column 1 of $B$.

![Problem 3(a) Handwritten](handwritten/Problem-3_page1.png)

*Check for $C[2][1]$:* row 2 of $A$ (`[0, 2, 1, 1]`) $\cdot$ column 1 of $B$ (`[1, 0, 2, 1]`) $= 0\cdot 1 + 2\cdot 0 + 1\cdot 2 + 1\cdot 1 = 3$, matching $C[2][1] = 3$.

### (b) (3 points) — ✍️ by hand
For thread 1, write at every step $k$ its registers `a[0..1]` and `b[0..1]` and its four sums after the step. Circle, in your four grids, the numbers its sums collect.

![Problem 3(b) Handwritten](handwritten/Problem-3_page2.png)

*Step-by-step registers & running sums for thread 1 (collecting the top-right $2 \times 2$ corner of each $k$-grid in 3(a)):*
- $k = 0$: `a = [1, 3]`, `b = [0, 1]` $\to$ running sums `[[0, 1], [0, 3]]`
- $k = 1$: `a = [0, 1]`, `b = [3, 2]` $\to$ running sums `[[0, 1], [3, 5]]`
- $k = 2$: `a = [2, 0]`, `b = [1, 1]` $\to$ running sums `[[2, 3], [3, 5]]`
- $k = 3$: `a = [1, 2]`, `b = [2, 0]` $\to$ running sums `[[4, 3], [7, 5]]`

### (c) (2 points) — ✍️ by hand
For patches of $1 \times 1$, $2 \times 2$ and $4 \times 4$ in this tile: threads, reads of shared memory for each multiply-add, and numbers each thread keeps in registers (sums plus `a` plus `b`). Scale the last column up to a $16 \times 16$ patch and compare it with the 255-register limit.

![Problem 3(c) Handwritten](handwritten/Problem-3_page3.png)

*Clarification on table header:* Column 3 gives **reads of shared memory per multiply-add** ($(T_M + T_N)/(T_M \cdot T_N)$).

**AI use:** Verified calculations with AI.

---

## Problem 4 (wide): Sixteen bytes at a time — ✍️ by hand (5 points)

Kernel 6 moves four values with one instruction, and stores $A$'s chunk turned on its side so that a thread's $T_M$ values of $A$ sit side by side. Take a chunk of $A$ with $B_M = 8$ rows and $B_K = 4$ columns.

### (a) (2 points) — ✍️ by hand
Draw the chunk in shared memory both ways: row after row, as kernel 5 stores it ($A[m][k]$ at $m \cdot B_K + k$), and turned on its side, as kernel 6 stores it (at $k \cdot B_M + m$). Write every value's address, in 4-byte words.

![Problem 4(a) Handwritten](handwritten/Problem-4_page1.png)

### (b) (1 point) — ✍️ by hand
A thread owns rows 4 to 7 of the tile ($T_M = 4$). At step $k = 1$, which addresses does it read in each layout? How many 16-byte reads can fetch them in each?

![Problem 4(b) Handwritten](handwritten/Problem-4_page2.png)

### (c) (2 points) — ✍️ by hand
The copy into the turned layout: thread $i$ loads four neighbours of $A$ with one `float4`, from row $\lfloor i / (B_K/4) \rfloor$ and columns $(i \bmod (B_K/4)) \cdot 4$ to $+3$ of the chunk, and stores them one by one down a column of the turned chunk. With $B_M = 64$ and $B_K = 16$, at the first of the four stores, which addresses and which banks do threads 0, 1, 2 and 3 write? How many threads of a warp then write the same bank? Give the general number for $B_K = 4, 8, 16, 32, 64$.

![Problem 4(c) Handwritten](handwritten/Problem-4_page3.png)

**AI use:** Verified calculations with AI.

---

## Problem 5 (warps): The warp's own tile — ✍️ by hand (5 points)

A block tile of $32 \times 64$, with $2 \times 4$ patches: $16 \cdot 16 = 256$ threads, 8 warps.

### (a) (2 points) — ✍️ by hand
If patches are dealt to threads in order, left to right and then down (16 patches to a row of patches), which part of the tile does warp 0 own? Draw it. At one step $k$, how many different values of $A$'s chunk and of $B$'s chunk does warp 0 ask for?

![Problem 5(a) Handwritten](handwritten/Problem-5_page1.png)

### (b) (2 points) — ✍️ by hand
List every rectangle of 32 patches that could be warp 0's region, with its size in elements and the values it asks for at one step, as Lecture 9's table did. Choose the best, and draw the whole tile split into the 8 warp tiles of your choice.

![Problem 5(b) Handwritten](handwritten/Problem-5_page2.png)

### (c) (1 point) — ✍️ by hand
Use $16 \times 16$ warp tiles, numbered across and then down, and inside each, lanes numbered across and then down by patch (4 patches to a row). Which warp, which lane and which sum `acc[i][j]` hold element $(21, 37)$ of the block tile?

![Problem 5(c) Handwritten — Page 1](handwritten/Problem-5_page3.png)

![Problem 5(c) Handwritten — Page 2](handwritten/Problem-5_page4.png)

**AI use:** Verified calculations with AI.

---

# Part B. Build and measure the ladder (15 points)

> Write kernels 2 to 7 in `kernels/`. Run `modal run a2.py::check` until every kernel is right at every shape, then measure. Remember to note for each kernel which parts an AI tool wrote (if any).

---

## Problem 6 (ladder): The ladder at three shapes (10 points)

### (a) (2 points) — Prediction before running
Before you run anything, write down what share of cuBLAS you expect kernels 3, 6 and 7 to reach at $M = 128$ and at $M = 8,192$, with the lectures' sizes, and why the two columns might differ. Compute the FP32 roofline time of each shape from Table 1.

| Kernel | Lectures' sizes | Expected share at $M = 128$ | Expected share at $M = 8,192$ |
| :--- | :--- | :---: | :---: |
| **Kernel 3** | $32 \times 32$ SMEM | ~12–15% | ~10–15% |
| **Kernel 6** | $128 \times 128$, $B_K=8$, $8 \times 8$ | ~30–40% | ~55–65% |
| **Kernel 7** | $128 \times 128$, $B_K=16$, $64 \times 64$ warp | ~35–45% | ~70–80% |

**Why the two columns differ:**
- At **$M = 8,192$**, $128 \times 128$ tiles launch $(8,192/128) \times (12,288/128) = 64 \times 96 = 6,144$ blocks, easily saturating all 132 SMs across many waves (`blk/SM = 2`). Kernel 3 is bottlenecked by 2 SMEM reads per FMA (MIO-throttled), whereas Kernel 6 drops that to $(8+8)/64 = 0.25$ SMEM reads/FMA with `float4` loads, and Kernel 7 adds warp-level tiling (still below 100% of cuBLAS because cuBLAS overlaps loading the next chunk with compute).
- At **$M = 128$**, Kernel 3 ($32 \times 32$) still launches $4 \times 384 = 1,536$ blocks and keeps all 132 SMs busy, so its share stays similar. By contrast, Kernels 6 and 7 ($128 \times 128$) launch only $(128/128) \times (12,288/128) = 96$ blocks on 132 SMs — leaving 36 SMs completely idle and giving active SMs only 1 block instead of 2 (`blk/SM = 2`), while cuBLAS switches to smaller tiles for $M = 128$.

**FP32 Roofline Times (from Table 1: FP32 peak $= 66.9\text{ TFLOP/s}$, HBM3 $= 3.35\text{ TB/s}$, FP32 ridge $= 66.9 / 3.35 \approx 19.97\text{ FLOPs/byte}$):**

Using $\text{FLOPs} = 2MNK$, $\text{Bytes} = 4(MK + KN + MN)$, and $t_{\text{roofline}} = \max(\text{Bytes}/3.35\times 10^{12},\; \text{FLOPs}/66.9\times 10^{12})$:

| Shape | $M$ | FLOPs ($2MNK$) | Bytes ($4(MK+KN+MN)$) | AI (FLOPs/B) | $t_{\text{mem}}$ (µs) | $t_{\text{compute}}$ (µs) | $t_{\text{roofline}}$ (µs) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Small** | 128 | 12.885 GFLOP | 209.72 MB | 61.44 | 62.6 | 192.6 | **192.6 µs** |
| **Medium** | 1,024 | 103.079 GFLOP | 268.44 MB | 384.00 | 80.1 | 1,540.8 | **1,540.8 µs** |
| **Large** | 8,192 | 824.634 GFLOP | 738.20 MB | 1,117.09 | 220.4 | 12,326.4 | **12,326.4 µs** |

All three shapes sit above the FP32 CUDA-core ridge ($19.97\text{ FLOPs/byte}$), so all three are compute-bound on the FP32 roofline.

### (b) (4 points) — Measurement (`modal run a2.py::ladder`)
Give the table of times and shares of cuBLAS, and `plot.py`'s figure. For each shape, which rung gave the biggest step, and why that one?

| Configuration | Regs | Spill | blk/SM | $M = 128$ (µs / % cuBLAS) | $M = 1,024$ (µs / % cuBLAS) | $M = 8,192$ (µs / % cuBLAS) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `k1` (naive) | 32 | 0 | 2 | 26,494.1 µs (1.1%) | 207,497.9 µs (1.0%) | 1,644,536.0 µs (1.0%) |
| `k2` (coalesced) | 32 | 0 | 2 | 2,407.8 µs (11.8%) | 18,459.4 µs (10.7%) | 146,394.1 µs (10.9%) |
| `k3` (SMEM $32\times 32$) | 32 | 0 | 2 | 1,520.3 µs (18.7%) | 11,620.5 µs (17.0%) | 91,994.4 µs (17.4%) |
| `k4_64x64_bk8_tm8` | 56 | 0 | 2 | 1,420.9 µs (20.0%) | 8,183.1 µs (24.1%) | 63,591.7 µs (25.1%) |
| `k5_128x128_bk8_8x8` | 114 | 0 | 2 | 1,199.5 µs (23.7%) | 4,805.2 µs (41.1%) | 37,265.2 µs (42.8%) |
| `k6_128x128_bk8_8x8` | 119 | 0 | 2 | 997.8 µs (28.5%) | 3,640.1 µs (54.2%) | 28,601.8 µs (55.8%) |
| `k7_128x128_bk16_w64x64_it4_8x4` | 184 | 0 | 2 | 819.4 µs (34.7%) | 3,395.2 µs (58.1%) | 27,454.3 µs (58.2%) |
| **cuBLAS (FP32)** | — | — | — | **284.1 µs (100%)** | **1,973.0 µs (100%)** | **15,964.7 µs (100%)** |

![Problem 6(b) Ladder Figure](figures/ladder.png)

**Biggest step at each shape (by percentage-point gain in % of cuBLAS):**
- **$M = 128$:** **`k1 → k2` (+10.7 pp, 11.0× speedup)** — coalescing cuts global memory traffic from 33 sectors/warp down to 5 sectors/warp. (Later rungs `k4`–`k7` are held back at $M = 128$ by launching too few blocks.)
- **$M = 1,024$:** **`k4 → k5` (+17.0 pp, 1.70× speedup)** — switching from 1D tiling (`1.125` SMEM reads/FMA) to 2D $8 \times 8$ outer-product tiling (`0.25` SMEM reads/FMA) breaks the MIO / shared-memory read bottleneck while doubling the block tile to $128 \times 128$. (In multiplicative speedup, `k1 → k2` is also 11.2×.)
- **$M = 8,192$:** **`k4 → k5` (+17.7 pp, 1.71× speedup)** — for the exact same reason: 2D outer-product tiling slashes SMEM reads per FMA by $4.5\times$ (`1.125 → 0.25`) while all 132 SMs stay fully saturated.

### (c) (4 points) — Large tiles at $M = 128$
At $M = 128$ the larger tiles stop paying: compare kernels 5, 6 and 7 there with the other two shapes. Count the blocks each of kernels 3 to 7 launches at each shape and set the counts against 132 SMs and against the blocks an SM can hold (the `blk/SM` column). Explain what you see at $M = 128$.

| Kernel | Tile ($B_M \times B_N$) | `blk/SM` | GPU capacity ($132 \times \text{blk/SM}$) | Blocks at $M = 128$ | Blocks at $M = 1,024$ | Blocks at $M = 8,192$ |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: |
| `k3` | $32 \times 32$ | 2 | 264 | 1,536 (5.8 waves) | 12,288 (46.5 waves) | 98,304 (372.4 waves) |
| `k4` | $64 \times 64$ | 2 | 264 | 384 (1.5 waves) | 3,072 (11.6 waves) | 24,576 (93.1 waves) |
| `k5`, `k6`, `k7` | $128 \times 128$ | 2 | 264 | **96 (0.36 waves)** | 768 (2.9 waves) | 6,144 (23.3 waves) |

**Why `blk/SM = 2` (H100 SM limits: 2,048 threads, 65,536 registers, 228 KB SMEM):**
$$\text{blk/SM} = \min\!\left(\left\lfloor\frac{2,048}{\text{threads}}\right\rfloor,\;\left\lfloor\frac{65,536}{\text{threads}\times\text{regs}}\right\rfloor,\;\left\lfloor\frac{228\text{ KB}}{\text{SMEM}}\right\rfloor\right)$$

| Kernel | Threads | Regs | SMEM | By threads | By regs | By SMEM | `blk/SM` (bottleneck) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `k3` | 1,024 | 32 | 8 KB | 2 | 2 | 28 | **2** (threads / regs) |
| `k4` | 512 | 56 | 4 KB | 4 | 2 (`65536/28672`) | 57 | **2** (registers) |
| `k5` | 256 | 114 | 8 KB | 8 | 2 (`65536/29184`) | 28 | **2** (registers) |
| `k6` | 256 | 119 | 8 KB | 8 | 2 (`65536/30464`) | 28 | **2** (registers) |
| `k7` | 128 | 184 | 16 KB | 16 | 2 (`65536/23552`) | 14 | **2** (registers) |

**What happens at $M = 128$:**
- At $M = 1,024$ and $M = 8,192$, `k5`–`k7` launch 768 and 6,144 blocks — enough to fill all 264 concurrent block slots ($132\text{ SMs} \times 2\text{ blk/SM}$) across multiple waves, reaching **41–43% (`k5`)**, **54–56% (`k6`)**, and **58% (`k7`)** of cuBLAS.
- At $M = 128$, the same $128 \times 128$ tile launches only $(128/128) \times (12,288/128) = \mathbf{96\text{ blocks}}$:
  1. **36 of 132 SMs sit completely idle** ($96/132 = 72.7\%$ SM utilization).
  2. Each of the 96 active SMs runs only **1 block instead of 2** (`blk/SM = 2`), using only **$96 / 264 = 36.4\%$** of the GPU's resident block capacity and cutting warp-level latency hiding in half.
- As a result, `k5` (`23.7%`), `k6` (`28.5%`), and `k7` (`34.7%`) reach roughly half the cuBLAS share they achieve at $M = 1,024$ and $M = 8,192$.

**AI use:** Used AI with my Numba CUDA kernels in `lecture8/my_matmul_kernels.py` as reference to convert and adapt `k2_coalesced.cu` through `k7_warptile.cu` to CUDA C++ following `a2.py`'s rectangular `M, N, K` specification and `-D` macros, and to format the measurement and `blk/SM` tables from my Modal run (`ap-Dt3R7NSG2ebpMYPt2C3EvL`).

---

## Problem 7 (trace): Your element down the ladder — ✍️ by hand (5 points)

Follow your element `(430, 10621)` at $M = 1,024$ through the kernels with the lectures' sizes:
- **Kernel 4:** $64 \times 64$ tile, $B_K = 8$, $T_M = 8$
- **Kernel 6:** $128 \times 128$ tile, $B_K = 8$, $8 \times 8$ patches
- **Kernel 7:** $128 \times 128$ tile, $B_K = 16$, $64 \times 64$ warp tiles, $W_{\text{NITER}} = 4$, $8 \times 4$ patches

### (a) (3 points) — ✍️ by hand
For each, give the block, the thread, its warp and lane, and the sum that holds your element (`acc[i]` or `acc[i][j]`, with the indices as your kernel declares them). Show the index arithmetic.

![Problem 7(a) Handwritten — Page 1](handwritten/Problem-7_page1.png)

![Problem 7(a) Handwritten — Page 2](handwritten/Problem-7_page2.png)

### (b) (2 points) — ✍️ by hand
Draw kernel 7's block tile split into its four warp tiles; then your element's warp tile split into its four $64 \times 16$ sub-tiles; then one sub-tile's 32 patches. Mark your element and shade every patch its thread owns.

![Problem 7(b) Handwritten](handwritten/Problem-7_page3.png)

*Clarification on outer block labels:* Each warp tile (`W0..W3`) is $64 \times 64$, so the full block tile is $B_M = 128 \times B_N = 128$.

**AI use:** Verified calculations with AI.

---

# Part C. One knob at a time (25 points)

> **Rule (Section 2 & 3.1):** For every problem in Part C, the **prediction comes first, by hand on paper**, and only then the measurement. Do not use AI for predictions or explanations.

---

## Problem 8 (tm): How many elements should a thread own? (7 points)

The sweep runs kernel 4 with $T_M = 1, 2, 4, \dots, 64$ in two tiles: $32 \times 32$ with chunks of 32, and $64 \times 64$ with chunks of 8.

### (a) (2 points) — ✍️ by hand, BEFORE running
For the $32 \times 32$ tile, a table of $T_M$, threads and warps in a block, reads of shared memory for each multiply-add, and sums in registers; and a sketch of the time you expect at $M = 1,024$ against $T_M$, with each side of the curve labelled.

![Problem 8(a) Handwritten Prediction](handwritten/Problem-8a_page1.png)

### (b) (1 point) — Measurement (`modal run a2.py::sweep --knob tm`)
Run `modal run a2.py::sweep --knob tm` and give the figure.

![Problem 8(b) TM Sweep](figures/sweep_tm.png)

### (c) (3 points) — Analysis & repeatability
Explain where the minimum is. What makes the left side fall, and what makes the right side rise? Use the `blk/SM` column: how many warps does each quadrant of an SM hold at each $T_M$? Is the minimum at the same $T_M$ for all three shapes? Run the sweep a second time and say whether the differences you are explaining are larger than the difference between your two runs.

#### Measured $32 \times 32$ ($B_K = 32$) Sweep — Run 1 (`ap-yjR1TdwzAoe4LbFaCM5fpy`) vs. Run 2 (`ap-nEx5cyUKxQWhAbYjDficlK`)

| $T_M$ | Threads | Warps/blk | Regs | `blk/SM` | Warps/SM | Warps/quadrant | $M=128$ (R1 / R2) | $M=1,024$ (R1 / R2) | $M=8,192$ (R1 / R2) | R1 vs R2 diff |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,024 | 32 | 32 | 2 | 64 | 16.0 | 1,751.7 / 1,740.9 µs | 13,395.6 / 13,313.8 µs | 106,172.7 / 105,595.5 µs | 0.5–0.6% |
| 2 | 512 | 16 | 40 | 3 | 48 | 12.0 | 1,413.5 / 1,406.5 µs | 10,655.1 / 10,609.7 µs | 81,986.9 / 81,618.1 µs | 0.4–0.5% |
| 4 | 256 | 8 | 32 | 8 | 64 | 16.0 | 854.0 / 850.6 µs | 6,146.7 / 6,103.7 µs | 48,205.4 / 47,876.2 µs | 0.4–0.7% |
| 8 | 128 | 4 | 39 | 12 | 48 | 12.0 | 803.0 / 799.4 µs | **5,319.7 / 5,281.8 µs** | 41,177.4 / 40,919.5 µs | 0.5–0.7% |
| 16 | 64 | 2 | 63 | 16 | 32 | 8.0 | **764.0 / 759.2 µs** | 5,328.2 / 5,301.1 µs | **40,360.7 / 40,141.2 µs** | 0.5–0.6% |
| 32 | 32 | 1 | 72 | 25 | 25 | 6.25 | 1,431.3 / 1,426.7 µs | 8,053.0 / 7,992.1 µs | 60,127.4 / 59,687.4 µs | 0.3–0.8% |

- **Where the minimum is:** At **`TM = 16`** for $M = 128$ (`764 µs`) and $M = 8,192$ (`40.4 ms`), and effectively tied between **`TM = 8` and `TM = 16`** at $M = 1,024$ (`5,320 µs` vs. `5,328 µs` — a `0.16%` difference, smaller than the `~0.6%` run-to-run noise).
- **Why the left side falls ($T_M = 1 \to 16$):** Each doubling of $T_M$ reuses each `Bs` load across more rows, cutting SMEM reads per FMA from `2.0` ($T_M=1$) $\to$ `1.5` ($T_M=2$) $\to$ `1.25` ($T_M=4$) $\to$ `1.125` ($T_M=8$) $\to$ `1.0625` ($T_M=16$), relieving MIO throttling.
- **Why the right side rises ($T_M = 16 \to 32$):** At $T_M = 32$, each block has only **1 warp (32 threads)** and `regs = 72`, so `blk/SM = 25` gives only **25 warps/SM (`6.25` warps/quadrant)** vs. `32–64` warps/SM (`8–16` warps/quadrant) at $T_M \le 16$. Worse, each single-warp block has to load `1,024` floats of `As` and `1,024` floats of `Bs` (64 global loads per thread) with fewer resident warps to hide latency, while SMEM reads/FMA barely improve (`1.0625 → 1.03125`).
- **Repeatability (Run 1 vs. Run 2):** Across all 11 valid configs and all 3 shapes, Run 1 and Run 2 agree within **0.04%–1.23%** (typically ~0.5%). Every major effect we explain (falling `2.3×` from $T_M=1$ to $T_M=16$, rising `+50%` from $T_M=16$ to $T_M=32$) is orders of magnitude larger than run-to-run noise. Only the `TM=8` vs. `TM=16` gap at $M=1,024$ (`0.16–0.37%`) falls within run-to-run noise.

### (d) (1 point) — $64 \times 64$ tile at $T_M = 64$
In the $64 \times 64$ tile the time keeps falling to $T_M = 32$ and then rises. What happens to the registers at $T_M = 64$?

At $T_M = 64$, registers per thread nearly double from **`64` $\to$ `127`** (to hold 64 accumulators plus loop/address state), which **pins `blk/SM` at `8`** while warps/block halve (`4 → 2`) — cutting resident warps/SM in half (`32 → 16`, only **4 warps/quadrant**) and hurting latency hiding ($M = 128$: `1,137 → 1,618 µs`; $M = 1,024$: `7,812 → 7,952 µs`). *(In our `k4_1d.cu`, `64×64` reaches its minimum at `TM = 16` (`6,074 µs`) and registers double at `TM = 64`.)*

**AI use:** Verified calculations in 8(a) with AI; ran `modal run a2.py::sweep --knob all` and `--knob tm` and formatted comparison tables.

---

## Problem 9 (patch): The thread's patch and the register wall (6 points)

The sweep runs kernels 5 and 6 in a $128 \times 128$ tile with chunks of 8 and seven patches, from $4 \times 4$ to $16 \times 16$.

### (a) (2 points) — ✍️ by hand, BEFORE running
For each patch, threads in the block, reads of shared memory for each multiply-add, numbers a thread keeps in registers, and the registers the whole block would need. Predict where the curve turns and where it falls off a cliff.

![Problem 9(a) Handwritten Prediction](handwritten/Problem-9a_page1.png)

*Note on where the curve turns (`8 × 8`):* Going from `4 × 4` to `8 × 8` cuts SMEM reads/FMA in half (`0.50 → 0.25`) while keeping registers/thread modest (`80` data floats, `256` threads = `8` warps/block). Beyond `8 × 8` (`8 × 16`, `16 × 8`), SMEM read savings flatten (`0.25 → 0.1875`) while data registers/thread nearly double (`80 → 152`) and warps/block halve (`8 → 4`), reducing latency-hiding occupancy; at `16 × 16`, `288 > 255` forces local-memory register spills.

### (b) (4 points) — Measurement (`modal run a2.py::sweep --knob patch`)
Run `--knob patch`. Explain the best patch and the cliff using the registers and spilled bytes the harness reports. Compare kernels 5 and 6 at the same patch: what did the 16-byte moves buy at each shape? Explain one result that surprised you.

![Problem 9(b) Patch Sweep](figures/sweep_patch.png)

| Patch ($T_M \times T_N$) | Threads | `k5` Regs / Spill / `b/SM` | `k6` Regs / Spill / `b/SM` | $M=128$ (`k5` vs `k6`) | $M=1,024$ (`k5` vs `k6`) | $M=8,192$ (`k5` vs `k6`) | `k6` speedup (`128 / 1024 / 8192`) |
| :---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: |
| $4 \times 4$ | 1,024 | 64 / 0 / 1 | 64 / 0 / 1 | 1,013 vs 965 µs | 5,883 vs 5,636 µs | 45,853 vs 43,974 µs | 1.05× / 1.04× / 1.04× |
| $4 \times 8$ | 512 | 100 / 0 / 1 | 93 / 0 / 1 | 1,503 vs 1,131 µs | 8,515 vs 6,627 µs | 66,130 vs 51,670 µs | 1.33× / 1.28× / 1.28× |
| $8 \times 4$ | 512 | 112 / 0 / 1 | 95 / 0 / 1 | 1,293 vs 968 µs | 7,280 vs 5,671 µs | 56,517 vs 44,169 µs | 1.34× / 1.28× / 1.28× |
| **$8 \times 8$** | **256** | **114 / 0 / 2** | **119 / 0 / 2** | **1,198 vs 996 µs** | **4,804 vs 3,633 µs** | **37,305 vs 28,623 µs** | **1.20× / 1.32× / 1.30×** |
| $8 \times 16$ | 128 | 164 / 0 / 3 | 185 / 0 / 2 | 1,919 vs 1,593 µs | 6,041 vs 5,699 µs | 51,253 vs 46,640 µs | 1.20× / 1.06× / 1.10× |
| $16 \times 8$ | 128 | 168 / 0 / 3 | 185 / 0 / 2 | 1,652 vs 1,341 µs | 4,391 vs 4,392 µs | 34,294 vs 36,306 µs | 1.23× / 1.00× / 0.94× |
| **$16 \times 16$** | **64** | **255 / 160 B / 4** | **255 / 208 B / 4** | **5,156 vs 3,290 µs** | **12,140 vs 9,312 µs** | **75,335 vs 64,258 µs** | **1.57× / 1.30× / 1.17×** |

- **Best patch (`8 × 8` in `k6`):** Needs only `119` registers/thread (`0` bytes spilled) with `256` threads, fitting **`blk/SM = 2`** (`512` threads = `16` warps/SM) while dropping SMEM reads/FMA to `(8+8)/64 = 0.25`. Reaches **54.7%** (`M = 1,024`) and **56.2%** (`M = 8,192`) of cuBLAS.
- **The cliff (`16 × 16`):** Holding `256` accumulators + `32` `regM`/`regN` = `288` floats exceeds the hardware **255-register limit** per thread. Both `k5` (`255` regs, **`160 B` spilled**) and `k6` (`255` regs, **`208 B` spilled**) spill to local memory (L1/L2), causing latency to blow up **2.5×–3.3×** (`3,633 → 9,312 µs` at $M = 1,024$).
- **What 16-byte (`float4`) moves bought (`k5 → k6`):** At the sweet spot (`8 × 8`), `float4` loads + turned `As` give a **1.20× speedup at $M = 128$** and **1.30–1.32× speedup at $M = 1,024$ and $M = 8,192$** (jumping from `41.4% → 54.7%` and `43.1% → 56.2%` of cuBLAS).
- **Surprising result:** At `16 × 8` ($M = 8,192$), **`k5` (`34,294 µs`) actually beat `k6` (`36,306 µs`)**! Looking at the register column explains why: `k5` used `168` registers and fit **`blk/SM = 3`** (`12` warps/SM), whereas `k6`'s `float4` temporaries bumped register usage to `185`, dropping occupancy to **`blk/SM = 2`** (`8` warps/SM).

**AI use:** Verified calculations in 9(a) with AI; ran `--knob patch` via `a2.py` and formatted the results table.

---

## Problem 10 (tile): The block's tile against the shape (7 points)

The sweep runs kernel 6 with every $B_M \times B_N$ from $32 \times 32$ to $256 \times 256$, chunks of 16, and patches of $4 \times 4$ and $8 \times 8$.

### (a) (2 points) — ✍️ by hand, BEFORE running
Draw the 132 SMs as a grid of $11 \times 12$ boxes, twice, for $M = 128$: once with $128 \times 128$ tiles and once with $64 \times 64$ tiles (both with $8 \times 8$ patches). Write in each box how many blocks that SM starts with, using the `blk/SM` column, and count the SMs that sit idle.

![Problem 10(a) Handwritten SM Grids](handwritten/Problem-10a_page1.png)

### (b) (1 point)
For each tile size, how many multiply-adds does a block do for each value it copies from global memory? (At each step of $k$ it copies $B_M + B_N$ values and does $B_M B_N$ multiply-adds.)

$$\text{FMAs per value copied} = \frac{B_M \cdot B_N}{B_M + B_N}$$

| $B_M \backslash B_N$ | 32 | 64 | 128 | 256 |
| :---: | ---: | ---: | ---: | ---: |
| **32** | 16.0 | 21.3 | 25.6 | 28.4 |
| **64** | 21.3 | 32.0 | 42.7 | 51.2 |
| **128** | 25.6 | 42.7 | 64.0 | 85.3 |
| **256** | 28.4 | 51.2 | 85.3 | 128.0 |

### (c) (3 points) — Measurement (`modal run a2.py::sweep --knob tile`)
Run `--knob tile` and give the three heatmaps. Which tile wins at each shape? Explain why the winner moves, with the two numbers from (a) and (b).

![Problem 10(c) Tile Heatmaps (4x4 patches)](figures/sweep_tile_4x4.png)
![Problem 10(c) Tile Heatmaps (8x8 patches)](figures/sweep_tile_8x8.png)

**Winners per shape (`--knob tile`, $B_K = 16$):**
- **$M = 128$:** **`k6_64x64_bk16_4x4`** — `497.4 µs` (**57.7%** of cuBLAS; `384` blocks, `blk/SM = 4`, `32.0` FMAs/value).
- **$M = 1,024$:** **`k6_64x128_bk16_8x8`** — `3,268.7 µs` (**60.8%** of cuBLAS; `1,536` blocks, `blk/SM = 4`, `42.7` FMAs/value).
- **$M = 8,192$:** **`k6_64x256_bk16_8x8`** — `25,061.6 µs` (**64.1%** of cuBLAS; `6,144` blocks, `blk/SM = 2`, `51.2` FMAs/value).

**Why the winner moves (`64×64 → 64×128 → 64×256`):**
- At **$M = 128$**, keeping all 132 SMs busy dominates: a `128 × 128` tile launches only `96` blocks (**36 SMs sit idle**), whereas `64 × 64` launches **`384` blocks** (0 idle SMs, ~2.9 blocks/SM) even though its global-memory reuse is lower (`32.0` vs. `64.0` FMAs/value).
- As $M$ grows to **$1,024$** and **$8,192$**, even larger tiles launch thousands of blocks (`1,536` for `64×128` at $M=1,024$; `6,144` for `64×256` at $M=8,192$), so SM starvation disappears and **higher global-memory reuse** (`32.0 → 42.7 → 51.2` FMAs/value) + `8×8` register reuse wins.

### (d) (1 point)
One configuration is a disaster at $M = 1,024$ and $8,192$. Which, and why? Count its threads and the registers an SM has for each.

**`k6_256x256_bk16_8x8`** (`28,813 µs` at $M=1,024$ and `192,080 µs` at $M=8,192$ — **~8× slower** than the winners!):
- **Threads per block:** $(256/8) \times (256/8) = 32 \times 32 = \mathbf{1,024\text{ threads}}$.
- **Registers an SM has per thread:** $65,536 / 1,024 = \mathbf{64\text{ registers/thread}}$ max (just to launch 1 block, enforced by `__launch_bounds__(1024)`).
- **Why it spills:** An $8 \times 8$ patch needs **$8 \times 8 + 8 + 8 = 80$ data registers/thread** alone (`80 × 1,024 = 81,920 > 65,536`, and ~`118` regs/thread with loop/pointer overhead). Clamping each thread down to `64` registers forces **`200` bytes/thread of register spilling** to slow local memory on every inner-loop step!

**AI use:** Verified calculations in 10(a) with AI; ran `--knob tile` via `a2.py` and formatted the reuse table and winners.

---

## Problem 11 (bk): The chunk and the warp's tile (5 points)

### (a) (3 points) — Measurement (`modal run a2.py::sweep --knob bk`)
Run `--knob bk`: kernel 6 with $B_K = 4$ to $64$ in a $64 \times 64$ tile ($4 \times 4$ patches) and a $128 \times 128$ tile ($8 \times 8$). In the $64 \times 64$ tile the time falls and then rises. Explain the falling side (count the rounds of copying and the barriers per block). Explain the rising side using your answer to Problem 4(c), or with Nsight Compute's bank-conflict counters. Why does the $128 \times 128$ tile have no $B_K = 64$ point?

![Problem 11(a) BK Sweep](figures/sweep_bk.png)

| Configuration | $K/B_K$ rounds | `__syncthreads()`/blk | Write bank-conflict (4c) | SMEM/blk | $M=128$ | $M=1,024$ | $M=8,192$ |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `k6_64x64_bk4_4x4` | 1,024 | 2,048 | 1-way | 2 KB | 963 µs | 5,900 µs | 45,677 µs |
| `k6_64x64_bk8_4x4` | 512 | 1,024 | 2-way | 4 KB | 649 µs | 4,216 µs | 33,418 µs |
| **`k6_64x64_bk16_4x4`** | **256** | **512** | **4-way** | **8 KB** | **502 µs** | **3,684 µs** | **27,774 µs** |
| `k6_64x64_bk32_4x4` | 128 | 256 | 8-way | 16 KB | 532 µs | 3,876 µs | 30,549 µs |
| `k6_64x64_bk64_4x4` | 64 | 128 | 16-way | 32 KB | 589 µs | 4,546 µs | 35,053 µs |
| `k6_128x128_bk4_8x8` | 1,024 | 2,048 | 1-way | 4 KB | 1,312 µs | 4,367 µs | 34,806 µs |
| `k6_128x128_bk8_8x8` | 512 | 1,024 | 2-way | 8 KB | 996 µs | 3,633 µs | 28,623 µs |
| `k6_128x128_bk16_8x8` | 256 | 512 | 4-way | 16 KB | 952 µs | 3,673 µs | 29,768 µs |
| **`k6_128x128_bk32_8x8`** | **128** | **256** | **8-way** | **32 KB** | **694 µs** | **3,071 µs** | **24,136 µs** |
| `k6_128x128_bk64_8x8` | 64 | 128 | 16-way | **64 KB (> 48 KB!)** | *rejected* | *rejected* | *rejected* |

- **Falling side ($B_K = 4 \to 16$ in `64×64`):** Increasing $B_K$ cuts the number of $K$-loop rounds ($K/B_K = 1,024 \to 512 \to 256$) and `__syncthreads()` barriers per block ($2,048 \to 1,024 \to 512$) by $4\times$, amortizing loop and synchronization overhead and giving each thread more independent `float4` loads per round.
- **Rising side ($B_K = 16 \to 32 \to 64$ in `64×64`):** From Problem 4(c), copying $A$ into the turned SMEM layout produces a **$B_K / 4$-way shared-memory bank conflict** (`4`-way at $B_K=16$ $\to$ **`8`-way** at $B_K=32$ $\to$ **`16`-way** at $B_K=64$), serializing the `As` transpose stores and outweighing the shrinking barrier savings.
- **Why `128×128` has no $B_K = 64$ point:** Static shared memory required is $(128 \times 64 + 64 \times 128) \times 4 = \mathbf{65,536\text{ bytes (64 KB)}}$, which exceeds CUDA's **48 KB (`49,152` bytes)** per-block `__shared__` limit.

### (b) (2 points) — Measurement (`modal run a2.py::sweep --knob warp`)
Run `--knob warp`: kernel 7 in a $128 \times 128$ tile with $8 \times 4$ patches and ten warp-tile shapes. Does the shape of the warp tile matter as much as Problem 5's count of values per step suggests? Use the registers column to explain the outliers.

| Warp tile ($W_M \times W_N$) | `WNITER` | Area ($W_M \cdot W_N$) | Threads | Regs | `blk/SM` | $M=128$ | $M=1,024$ | $M=8,192$ |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `32 × 128` | 1 | 4,096 | 128 | 194 | 2 | 811 µs | 3,198 µs | 25,846 µs |
| **`32 × 128`** | **2** | **4,096** | **128** | **183** | **2** | **778 µs** | **3,160 µs** | **25,490 µs** |
| `32 × 128` | 4 | 4,096 | 128 | 183 | 2 | 819 µs | 3,387 µs | 27,688 µs |
| `64 × 64` | 1 | 4,096 | 128 | 184 | 2 | 820 µs | 3,235 µs | 26,389 µs |
| **`64 × 64`** | **2** | **4,096** | **128** | **184** | **2** | **780 µs** | **3,180 µs** | **25,526 µs** |
| `64 × 64` | 4 | 4,096 | 128 | 184 | 2 | 821 µs | 3,404 µs | 27,466 µs |
| `128 × 32` | 1 | 4,096 | 128 | 184 | 2 | 819 µs | 3,256 µs | 26,346 µs |
| **`128 × 32`** | **2** | **4,096** | **128** | **184** | **2** | **782 µs** | **3,176 µs** | **25,608 µs** |
| `128 × 32` | 4 | 4,096 | 128 | 184 | 2 | 820 µs | 3,453 µs | 27,691 µs |
| `16 × 128` | 1 | 2,048 | 256 | 119 | 2 | 901 µs | 3,896 µs | 30,076 µs |
| `16 × 128` | 2 | 2,048 | 256 | 119 | 2 | 932 µs | 3,644 µs | 29,388 µs |
| `32 × 64` | 1 | 2,048 | 256 | 120 | 2 | 907 µs | 3,855 µs | 29,854 µs |
| `32 × 64` | 2 | 2,048 | 256 | 121 | 2 | 938 µs | 3,667 µs | 29,517 µs |
| `64 × 32` | 1 | 2,048 | 256 | 120 | 2 | 908 µs | 3,882 µs | 30,066 µs |
| `64 × 32` | 2 | 2,048 | 256 | 121 | 2 | 937 µs | 3,619 µs | 29,607 µs |
| `128 × 16` | 1 | 2,048 | 256 | 120 | 2 | 906 µs | 3,895 µs | 30,016 µs |
| `128 × 16` | 2 | 2,048 | 256 | 121 | 2 | 941 µs | 3,609 µs | 29,532 µs |
| `16 × 64` *(outlier)* | 1 | 1,024 | 512 | **103** | **1** | 765 µs | **4,545 µs** | **35,572 µs** |
| `32 × 32` *(outlier)* | 1 | 1,024 | 512 | **103** | **1** | 759 µs | **4,508 µs** | **35,317 µs** |
| `64 × 16` *(outlier)* | 1 | 1,024 | 512 | **103** | **1** | 757 µs | **4,508 µs** | **35,256 µs** |

- **Does aspect ratio matter as much as Problem 5's count suggests?** **No!** Within any fixed warp-tile area and `WNITER`, skinny shapes (`16×128`, `128×16`, `32×128`, `128×32`) run within **~1%** of square shapes (`32×64`, `64×64`), because shared memory on H100 has plenty of bandwidth once `float4` (`LDS.128`) and broadcasts are used.
- **Explaining the outliers with the `regs` column:** The three slowest configs at $M = 1,024$ and $8,192$ (`16×64`, `32×32`, `64×16` at `~35.3 ms` vs. `~25.5 ms`) have `512` threads/block and use **`103` registers/thread** (`512 × 103 = 52,736` registers/block > half of `65,536`), forcing **`blk/SM = 1`** (whereas the `128`-thread configs use `183–184` regs and fit `blk/SM = 2`, and give each thread `4` sub-tiles = `128` outputs for higher register reuse).

**AI use:** Ran `--knob bk` and `--knob warp` via `a2.py` and formatted the measurement tables.

---

# Part D. Autotune (20 points)

---

## Problem 12 (tune): The search and the regret matrix (12 points)

### (a) (3 points) — Search space and pruning rules (`tune.py`)
Write `space()` and `check()` in `tune.py` for kernels 6 and 7. Report the size of your space, how many configurations each rule removed, and how many were timed (keep under ~600). State your register threshold from Problem 9 and why.

- **Search space (`space()`):**
  - `k6`: `BM ∈ {32, 64, 128}`, `BN ∈ {32, 64, 128, 256}`, `BK ∈ {8, 16, 32}`, `TM ∈ {4, 8, 16}`, `TN ∈ {4, 8, 16}` → `324` configs
  - `k7`: `BM ∈ {64, 128}`, `BN ∈ {64, 128}`, `BK ∈ {8, 16, 32}`, `WM ∈ {32, 64}`, `WN ∈ {32, 64}`, `WNITER ∈ {1, 2, 4}`, `TM ∈ {4, 8}`, `TN ∈ {4, 8}` → `576` configs
  - **Total space:** **`900` configurations** (`0` missed hard rules in `a2.py`).
- **Register threshold (from Problem 9):** In Problem 9, `8×16` / `16×8` patches hold `128 + 24 = 152` data floats/thread (`acc + regM + regN`), compiling to `185` actual registers with **`0` bytes spilled**, whereas `16×16` holds `288` floats/thread and hits the `255`-register wall with **`208` bytes spilled**. Setting `reg_data <= 160` (plus a per-SM `__launch_bounds__` check `nt * (reg_data + 32) <= 65,536` from Problem 10(d)) cleanly keeps every spill-free patch up to `8×16`/`16×8` and rejects the spilling cliff.
- **Pruning breakdown (`check()`):**
  - `warp`: removed **`204`**
  - `registers`: removed **`54`**
  - `threads`: removed **`48`**
  - `sm registers`: removed **`6`**
  - **Total removed:** **`312`** → **Timed:** **`588` configurations** (`252` `k6` + `336` `k7`, 242.4 s GPU time).

### (b) (3 points) — Top 5 per shape (`modal run a2.py::tune`)
For each shape, give the five fastest configurations with their sizes, threads, registers, blocks and blocks per SM.

#### $M = 128$ (Small)
| Rank | Kernel | Sizes | Threads | Regs | Blocks | blk/SM | Time (µs) | TFLOP/s | % cuBLAS |
| :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `k6` | `32x128, BK=32, 4x4` | 256 | 63 | 384 | 4 | **482.6** | 26.70 | **59.2%** |
| 2 | `k6` | `64x64, BK=16, 4x4` | 256 | 64 | 384 | 4 | 501.2 | 25.71 | 57.0% |
| 3 | `k7` | `64x64, BK=32, w32x32, it=1, 4x4` | 128 | 74 | 384 | 6 | 510.2 | 25.25 | 56.0% |
| 4 | `k7` | `64x64, BK=32, w32x32, it=1, 8x4` | 128 | 74 | 384 | 6 | 511.1 | 25.21 | 55.9% |
| 5 | `k6` | `32x64, BK=32, 4x4` | 128 | 55 | 768 | 9 | 512.7 | 25.13 | 55.7% |

#### $M = 1,024$ (Medium)
| Rank | Kernel | Sizes | Threads | Regs | Blocks | blk/SM | Time (µs) | TFLOP/s | % cuBLAS |
| :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `k7` | `64x128, BK=32, w32x64, it=2, 4x4` | 128 | 121 | 1,536 | 4 | **2,987.6** | 34.50 | **66.1%** |
| 2 | `k7` | `64x128, BK=32, w64x32, it=2, 4x4` | 128 | 121 | 1,536 | 4 | 2,988.2 | 34.50 | 66.1% |
| 3 | `k7` | `64x128, BK=32, w32x64, it=2, 8x4` | 128 | 121 | 1,536 | 4 | 2,989.2 | 34.48 | 66.1% |
| 4 | `k7` | `64x128, BK=32, w64x32, it=1, 8x8` | 128 | 121 | 1,536 | 4 | 2,991.5 | 34.46 | 66.0% |
| 5 | `k7` | `64x128, BK=32, w64x32, it=2, 8x4` | 128 | 121 | 1,536 | 4 | 2,993.4 | 34.44 | 66.0% |

#### $M = 8,192$ (Large)
| Rank | Kernel | Sizes | Threads | Regs | Blocks | blk/SM | Time (µs) | TFLOP/s | % cuBLAS |
| :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `k7` | `64x128, BK=32, w32x64, it=2, 4x4` | 128 | 121 | 12,288 | 4 | **22,951.5** | 35.93 | **69.7%** |
| 2 | `k7` | `64x128, BK=32, w32x64, it=2, 8x4` | 128 | 121 | 12,288 | 4 | 22,961.7 | 35.91 | 69.6% |
| 3 | `k7` | `64x128, BK=32, w64x32, it=2, 8x4` | 128 | 121 | 12,288 | 4 | 22,966.8 | 35.91 | 69.6% |
| 4 | `k7` | `64x128, BK=32, w64x32, it=2, 4x4` | 128 | 121 | 12,288 | 4 | 22,973.4 | 35.90 | 69.6% |
| 5 | `k7` | `64x128, BK=32, w64x32, it=1, 4x8` | 128 | 121 | 12,288 | 4 | 22,994.0 | 35.86 | 69.5% |

### (c) (4 points) — The regret matrix
Give the $3 \times 3$ regret matrix (`plot.py` prints it from your tune results). Which single configuration has the best worst case over the three shapes, and how much does it lose at each? What does the matrix say about how a library such as cuBLAS should ship a matrix product?

| Winner at | Configuration | $M = 128$ (% of best) | $M = 1,024$ (% of best) | $M = 8,192$ (% of best) |
| :--- | :--- | ---: | ---: | ---: |
| **$M = 128$** | `k6_32x128_bk32_4x4` | **100.0%** | 83.3% | 81.3% |
| **$M = 1,024$** | `k7_64x128_bk32_w32x64_it2_4x4` | 69.9% | **100.0%** | **100.0%** |
| **$M = 8,192$** | `k7_64x128_bk32_w32x64_it2_4x4` | 69.9% | **100.0%** | **100.0%** |

![Problem 12 Every Configuration: M = 128 vs M = 8,192](figures/tune.png)

- **Best single configuration (minimax / best worst case):** **`k6_64x64_bk32_8x4`**, reaching **91.8%** of best at $M = 128$ (**8.2% lost**), **90.9%** at $M = 1,024$ (**9.1% lost**), and **92.4%** at $M = 8,192$ (**7.6% lost**).
- **Cost of forcing a single winner:** Running the $M = 8,192$ champion at $M = 128$ loses **30.1%** (`69.9%` of best); running the $M = 128$ champion at $M = 8,192$ loses **18.7%** (`81.3%` of best); and even the best compromise leaves **8–9% on the table at every shape**.
- **Implication for cuBLAS:** A production BLAS library cannot ship one compiled GEMM kernel — it must ship a **family of tile configurations** (small-`BM` high-parallelism kernels for decode, larger-tile high-reuse kernels for prefill) and use a **shape-aware heuristic dispatcher** at runtime to pick the right kernel for each `(M, N, K)`.

### (d) (2 points) — Why $M = 128$'s winner is not $M = 8,192$'s winner
Explain, with numbers, why the winner at $M = 128$ is not the winner at $M = 8,192$. Use blocks against SMs, multiply-adds per value copied, registers and blocks per SM.

| Metric | $M = 128$ winner (`k6_32x128_bk32_4x4`) | $M = 8,192$ winner (`k7_64x128_bk32_w32x64_it2_4x4`) |
| :--- | :---: | :---: |
| Block tile ($B_M \times B_N$) | $32 \times 128$ | $64 \times 128$ |
| Blocks at $M = 128$ (vs. 132 SMs) | **384** (~2.91 blocks/SM, 0 idle SMs) | **192** (72 SMs get 1 blk, 60 get 2 — uneven waves!) |
| Blocks at $M = 8,192$ (vs. 132 SMs) | 24,576 | **12,288** (23.3 full waves) |
| FMAs per value copied ($\frac{B_M B_N}{B_M + B_N}$) | `25.6` | **`42.7`** (**1.67× higher** global reuse!) |
| Outputs per thread / SMEM reads per FMA | `16` (`0.50` reads/FMA) | **`64`** (`0.25` reads/FMA — **2× fewer**!) |
| Threads / Regs / `blk/SM` | `256` / `63` / `4` (`32` warps/SM) | `128` / `121` / `4` (`16` warps/SM) |

At **$M = 128$**, `64×128` launches only `192` blocks across `132` SMs (`192/528 = 0.36` of one full wave; 72 SMs run 1 block while 60 run 2, creating a 2× tail imbalance), whereas `32×128` doubles parallelism to **`384` blocks** with `256` threads/block (`32` warps/SM at `63` regs) to hide HBM latency. At **$M = 8,192$**, both saturate all 132 SMs across dozens of waves, so **`64×128`'s 1.67× higher global-memory reuse (`42.7` vs `25.6`) and 2× fewer SMEM reads/FMA (`0.25` vs `0.50`)** win decisively (`69.7%` vs `56.6%`).

**AI use:** AI helped write `tune.py`'s `space()` and `check()` rules and formatted the top-5 and regret tables from my Modal run (`ap-IrKkQUENesZgPVGFoWxrgv`).

---

## Problem 13 (champion): Your champion — ✍️ by hand (8 points)

Put your three winners in `best.json` and run `modal run a2.py::final`.

### (a) (2 points) — Final results (`modal run a2.py::final`)
Give the table `final` prints: time, TFLOP/s and share of cuBLAS at each shape, and the geometric mean of the three shares. Say how far each moved from its time in Problem 12.

| Shape ($M$) | Champion configuration | Final time (µs) | TFLOP/s | cuBLAS (µs) | Share of cuBLAS | Change vs. Problem 12 |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **128** | `k6_32x128_bk32_4x4` | 486.1 | 26.50 | 284.5 | **58.5%** | +3.5 µs (+0.73%) |
| **1,024** | `k7_64x128_bk32_w32x64_it2_4x4` | 3,010.7 | 34.24 | 1,972.9 | **65.5%** | +23.1 µs (+0.77%) |
| **8,192** | `k7_64x128_bk32_w32x64_it2_4x4` | 23,139.3 | 35.64 | 15,978.6 | **69.1%** | +187.8 µs (+0.82%) |

- **Geometric mean of the three shares:** $(58.5 \times 65.5 \times 69.1)^{1/3} = \mathbf{64.2\%}$ (run `ap-J43J7eWZlS7roPKsCA9vDz`).
- All three champions moved by **less than 0.85%** from their Problem 12 autotune times on fresh random inputs and longer timing batches, confirming negligible overfitting/noise.

### (b) (6 points) — ✍️ by hand: Configuration card of your $M = 1,024$ champion
Draw its block tile split into warp tiles (or, for kernel 6, into thread patches), one warp tile split into sub-tiles, and one lane's patches. Beside the drawing, compute:
- threads in a block
- shared memory per block
- blocks an SM can hold as limited by threads, registers (measured), and shared memory, and the minimum vs. the harness's `blk/SM`
- blocks in the grid and how many rounds the 132 SMs need to run them all
- reads of shared memory per multiply-add
- multiply-adds per value copied from global memory
- location of your element `C[430][10621]`: block, warp, lane, and sum.

![Problem 13(b) Handwritten Configuration Card — Page 1 (Diagram & Element Location)](handwritten/Problem-13b_page1.png)

![Problem 13(b) Handwritten Configuration Card — Page 2 (Calculations)](handwritten/Problem-13b_page2.png)

**AI use:** Verified calculations with AI.

---

# Part E. Explain the gap (10 points)

## Problem 14 (gap): What is left (10 points)

Take the shape at which your champion is furthest from cuBLAS. Write a memo of at most one page that:
1. States a hypothesis about where the remaining time goes;
2. Describes one experiment of your own that tests it;
3. Gives its result;
4. Says what you would need to close the gap (whether or not this assignment allows it).

### Memo

**Target shape:** $M = 128$ (Small — decode batch), where our champion `k6_32x128_bk32_4x4` is furthest from cuBLAS.  
**Champion vs. cuBLAS:** `486.1 µs` (`26.50 TFLOP/s`, **58.5%** of cuBLAS) vs. cuBLAS `284.5 µs` (`45.29 TFLOP/s`) — a **`~202 µs` gap**.

#### Hypothesis
Our $M = 128$ champion uses $B_K = 32$ and $B_M = 32$, which introduces an **8-way shared-memory write bank conflict** when transposing $A$ into `As` (Problem 4(c)). However, because our kernel has **no software pipelining / double buffering**, every one of the $4,096 / 32 = 128$ $K$-rounds must stall at `__syncthreads()` waiting for global-memory loads to finish before FMA compute begins. We hypothesize that **exposed HBM/L2 load latency — not SMEM bank conflicts — accounts for the majority of the `~202 µs` gap**.

#### Experiment
On the H100 (`ap-3hIAhiUWGsOcxVMn2C7TBx`, `fc-01M9MD8XP88XD4SQHZG4DATGX7`), we timed three controlled variants of `k6_32x128_bk32_4x4` at $M = 128$ alongside cuBLAS:
1. **Baseline (`AS_PAD = 0`):** exact champion (`As` stride = `32`, 8-way transpose write conflict).
2. **Padded `As` (`AS_PAD = 4`):** pads `As` stride from `32 → 36` floats (preserving 16-byte `float4` alignment while shifting consecutive transpose stores by 4 banks → **0 write bank conflicts**).
3. **Compute-only (`AS_PAD = 4`, no HBM loads inside the $K$-loop):** loads `As`/`Bs` once at `bk = 0`, then executes all 128 rounds of SMEM reads, FMAs, and `__syncthreads()` — isolating pure SMEM+compute time from exposed HBM load latency.

#### Result

| Variant (`M = 128`) | Time (µs) | TFLOP/s | % of cuBLAS | Delta vs. baseline | Share of `204.3 µs` gap |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **cuBLAS FP32** | **286.3** | **45.00** | **100.0%** | — | — |
| **1. Baseline (`pad=0`)** | 490.6 | 26.27 | 58.4% | — | 100.0% (`204.3 µs`) |
| **2. Padded `As` (`pad=4`, 0 write conflicts)** | 477.3 | 26.99 | 60.0% | **−13.3 µs** | **6.5%** (bank conflicts) |
| **3. Compute-only (`pad=4`, no HBM in loop)** | 349.7 | 36.84 | 81.9% | **−127.6 µs** | **62.5%** (exposed HBM wait) |
| *Remaining gap (`compute-only − cuBLAS`)* | *+63.4* | — | — | — | **31.0%** (SMEM/FMA & wave tail) |

Eliminating the 8-way SMEM write bank conflict saves only **`13.3 µs` (`6.5%` of the gap)**, confirming our hypothesis: **`127.6 µs` (`62.5%` of the gap)** is directly exposed HBM/L2 load latency waiting at barriers, and the remaining **`63.4 µs` (`31.0%`)** comes from SMEM-to-register overhead (`0.50` reads/FMA in `4×4` patches) and mild wave imbalance (`384` blocks across `132` SMs: 120 SMs run 3 blocks while 12 run 2).

#### What is needed to close the gap
1. **Asynchronous multi-stage double buffering (`cp.async` / TMA, not allowed here):** Overlapping the global-to-SMEM load of chunk $k+1$ with the FMA compute of chunk $k$ hides the **`127.6 µs` (`62.5%`)** exposed HBM stall.
2. **Split-$K$ (not allowed here):** At small $M = 128$, splitting $K = 4,096$ across multiple blocks multiplies parallelism so larger, higher-reuse tiles (`64×128` with `0.25` SMEM reads/FMA) can still fill all 132 SMs evenly without wave-tail loss.
3. **Shared-memory padding/swizzling (allowed):** Padding `As` by `+4` floats recovers **`13.3 µs`** (`58.4% → 60.0%`) for free.

**AI use:** Ran the 3-variant Modal experiment (`ap-3hIAhiUWGsOcxVMn2C7TBx`) and formatted the decomposition table.

---

# Bonus (up to 10 points)

## Bonus B1 (leaderboard): The leaderboard (up to 5 points)
- **Geometric mean of the three shares of cuBLAS (`final`, `ap-J43J7eWZlS7roPKsCA9vDz`):** **64.2%** (`58.5%`, `65.5%`, `69.1%`)

## Bonus B2 (smart): Search with fewer measurements (up to 5 points)
- *Not attempted.*

**AI use:** None (bonus not attempted).

---

# Appendix: Modal Run Summaries & IDs

> Paste the full printed summary of every run below, including its `app` ID (`ap-...`) and `run` ID (`fc-...`).

### 1. `modal run a2.py::check`
- **App ID:** `ap-hehO5uy0DTTbbXkaPEl1Pg`
- **Run ID:** `fc-01M9M75GFR1BD1XJ8J1JSM59HY`
- **Saved JSON:** `results/check.json`
```text
NVIDIA H100 80GB HBM3 (132 SMs, driver 620.70.06), app ap-hehO5uy0DTTbbXkaPEl1Pg, run fc-01M9M75GFR1BD1XJ8J1JSM59HY, 2026-12-12 04:11:26 UTC, 5.5 s on the GPU
cuBLAS FP32, M=  128:      286.1 us  45.03 TFLOP/s  rel err 6.2e-07
cuBLAS FP32, M= 1024:     1987.4 us  51.87 TFLOP/s  rel err 2.8e-06
cuBLAS FP32, M= 8192:    16080.5 us  51.28 TFLOP/s  rel err 3.1e-06

[1/7] k1                                       regs  32 spill    0 blk/SM  2 | M=128: right | M=1024: right | M=8192: right
[2/7] k2                                       regs  32 spill    0 blk/SM  2 | M=128: right | M=1024: right | M=8192: right
[3/7] k3                                       regs  32 spill    0 blk/SM  2 | M=128: right | M=1024: right | M=8192: right
[4/7] k4_64x64_bk8_tm8                         regs  56 spill    0 blk/SM  2 | M=128: right | M=1024: right | M=8192: right
[5/7] k5_128x128_bk8_8x8                       regs 114 spill    0 blk/SM  2 | M=128: right | M=1024: right | M=8192: right
[6/7] k6_128x128_bk8_8x8                       regs 119 spill    0 blk/SM  2 | M=128: right | M=1024: right | M=8192: right
[7/7] k7_128x128_bk16_w64x64_it4_8x4           regs 184 spill    0 blk/SM  2 | M=128: right | M=1024: right | M=8192: right
```

### 2. `modal run a2.py::ladder` (Problem 6)
- **App ID:** `ap-Dt3R7NSG2ebpMYPt2C3EvL`
- **Run ID:** `fc-01M9M9XQHF7HXEZ3T2Y144F9SF`
- **Saved JSON:** `results/ladder.json`
```text
NVIDIA H100 80GB HBM3 (132 SMs, driver 620.70.10), app ap-Dt3R7NSG2ebpMYPt2C3EvL, run fc-01M9M9XQHF7HXEZ3T2Y144F9SF, 2026-12-12 04:59:37 UTC, 18.3 s on the GPU
cuBLAS FP32, M=  128:      284.1 us  45.35 TFLOP/s  rel err 6.2e-07
cuBLAS FP32, M= 1024:     1973.0 us  52.24 TFLOP/s  rel err 2.8e-06
cuBLAS FP32, M= 8192:    15964.7 us  51.65 TFLOP/s  rel err 3.1e-06

configuration                              regs spill b/SM               M=128              M=1024              M=8192
k1                                           32     0    2    26494.1 us    1%   207497.9 us    1%  1644536.0 us    1%
k2                                           32     0    2     2407.8 us   12%    18459.4 us   11%   146394.1 us   11%
k3                                           32     0    2     1520.3 us   19%    11620.5 us   17%    91994.4 us   17%
k4_64x64_bk8_tm8                             56     0    2     1421.0 us   20%     8183.1 us   24%    63591.7 us   25%
k5_128x128_bk8_8x8                          114     0    2     1199.5 us   24%     4805.1 us   41%    37265.2 us   43%
k6_128x128_bk8_8x8                          119     0    2      997.8 us   28%     3640.1 us   54%    28601.8 us   56%
k7_128x128_bk16_w64x64_it4_8x4              184     0    2      819.4 us   35%     3395.2 us   58%    27454.3 us   58%
cuBLAS (FP32)                                                  284.1 us  100%     1973.0 us  100%    15964.7 us  100%
```

### 3. `modal run a2.py::sweep --knob all` (Problems 8–11 — Run 1) & `--knob tm` (Problem 8 — Run 2)
- **All sweeps (`--knob all`, Run 1) App ID:** `ap-yjR1TdwzAoe4LbFaCM5fpy` | **Run ID:** `fc-01M9MCSG9G3PVCRCAQYKY014TF` (`results/sweep_all.json`, 43.4 s GPU)
- **Second `tm` sweep (`--knob tm`, Run 2) App ID:** `ap-nEx5cyUKxQWhAbYjDficlK` | **Run ID:** `fc-01M9MCVEGX3KQ8AYBASRQZGS9K` (`results/sweep_tm.json`, 10.1 s GPU)
```text
--knob all: NVIDIA H100 80GB HBM3 (132 SMs, driver 620.70.06), app ap-yjR1TdwzAoe4LbFaCM5fpy, run fc-01M9MCSG9G3PVCRCAQYKY014TF, 2026-12-12 05:49:43 UTC, 43.4 s on the GPU
cuBLAS FP32, M=  128:      286.8 us  44.93 TFLOP/s  rel err 6.2e-07
cuBLAS FP32, M= 1024:     1987.7 us  51.86 TFLOP/s  rel err 2.8e-06
cuBLAS FP32, M= 8192:    16074.6 us  51.30 TFLOP/s  rel err 3.1e-06
(100 configurations compiled in 5 s; 82 timed across tm, patch, tile, bk, warp; 18 rejected by hard rules)

--knob tm (Run 2): NVIDIA H100 80GB HBM3 (132 SMs, driver 620.70.06), app ap-nEx5cyUKxQWhAbYjDficlK, run fc-01M9MCVEGX3KQ8AYBASRQZGS9K, 2026-12-12 05:50:47 UTC, 10.1 s on the GPU
cuBLAS FP32, M=  128:      285.3 us  45.16 TFLOP/s  rel err 6.2e-07
cuBLAS FP32, M= 1024:     1975.3 us  52.18 TFLOP/s  rel err 2.8e-06
cuBLAS FP32, M= 8192:    16002.0 us  51.53 TFLOP/s  rel err 3.1e-06
k4_32x32_bk32_tm1     regs  32 spill 0 b/SM  2 | M=128: 1740.9 us (16%) | M=1024: 13313.8 us (15%) | M=8192: 105595.5 us (15%)
k4_32x32_bk32_tm2     regs  40 spill 0 b/SM  3 | M=128: 1406.5 us (20%) | M=1024: 10609.7 us (19%) | M=8192:  81618.1 us (20%)
k4_32x32_bk32_tm4     regs  32 spill 0 b/SM  8 | M=128:  850.6 us (34%) | M=1024:  6103.7 us (32%) | M=8192:  47876.2 us (33%)
k4_32x32_bk32_tm8     regs  39 spill 0 b/SM 12 | M=128:  799.4 us (36%) | M=1024:  5281.8 us (37%) | M=8192:  40919.5 us (39%)
k4_32x32_bk32_tm16    regs  63 spill 0 b/SM 16 | M=128:  759.2 us (38%) | M=1024:  5301.1 us (37%) | M=8192:  40141.2 us (40%)
k4_32x32_bk32_tm32    regs  72 spill 0 b/SM 25 | M=128: 1426.7 us (20%) | M=1024:  7992.1 us (25%) | M=8192:  59687.4 us (27%)
k4_64x64_bk8_tm4      regs  56 spill 0 b/SM  1 | M=128: 2092.0 us (14%) | M=1024: 16403.7 us (12%) | M=8192: 125648.9 us (13%)
k4_64x64_bk8_tm8      regs  56 spill 0 b/SM  2 | M=128: 1414.8 us (20%) | M=1024:  8153.2 us (24%) | M=8192:  63323.7 us (25%)
k4_64x64_bk8_tm16     regs  64 spill 0 b/SM  4 | M=128:  960.6 us (30%) | M=1024:  6071.2 us (32%) | M=8192:  46857.6 us (34%)
k4_64x64_bk8_tm32     regs  64 spill 0 b/SM  8 | M=128: 1133.9 us (25%) | M=1024:  7765.1 us (25%) | M=8192:  58561.4 us (27%)
k4_64x64_bk8_tm64     regs 127 spill 0 b/SM  8 | M=128: 1598.3 us (18%) | M=1024:  7930.6 us (25%) | M=8192:  58640.1 us (27%)
```

### 7. `modal run a2.py::tune` (Problem 12)
- **App ID:** `ap-IrKkQUENesZgPVGFoWxrgv` | **Run ID:** `fc-01M9MCXW54TA94BJYD94N46NQE` (`results/tune.json`, 242.4 s GPU)
```text
space(): 900 configurations (900 different); your check() removed 312: warp 204, registers 54, threads 48, sm registers 6
timing 588 configurations at M = [128, 1024, 8192]
NVIDIA H100 80GB HBM3 (132 SMs, driver 620.70.10), app ap-IrKkQUENesZgPVGFoWxrgv, run fc-01M9MCXW54TA94BJYD94N46NQE, 2026-12-12 05:52:05 UTC, 242.4 s on the GPU
cuBLAS FP32, M=  128:      285.7 us  45.10 TFLOP/s  rel err 6.2e-07
cuBLAS FP32, M= 1024:     1975.5 us  52.18 TFLOP/s  rel err 2.8e-06
cuBLAS FP32, M= 8192:    15988.2 us  51.58 TFLOP/s  rel err 3.1e-06

Regret matrix (% of column's best):
  M=128  winner k6_32x128_bk32_4x4             : M=128 100.0%, M=1024  83.3%, M=8192  81.3%
  M=1024 winner k7_64x128_bk32_w32x64_it2_4x4  : M=128  69.9%, M=1024 100.0%, M=8192 100.0%
  M=8192 winner k7_64x128_bk32_w32x64_it2_4x4  : M=128  69.9%, M=1024 100.0%, M=8192 100.0%
  Best single config (minimax): k6_64x64_bk32_8x4: M=128 91.8%, M=1024 90.9%, M=8192 92.4%
```

### 8. `modal run a2.py::final` (Problem 13)
- **App ID:** `ap-J43J7eWZlS7roPKsCA9vDz` | **Run ID:** `fc-01M9MD6050XMSRX90E7YRFPV2A` (`results/final.json`, 9.1 s GPU)
```text
NVIDIA H100 80GB HBM3 (132 SMs, driver 620.70.10), app ap-J43J7eWZlS7roPKsCA9vDz, run fc-01M9MD6050XMSRX90E7YRFPV2A, 2026-12-12 05:56:32 UTC, 9.1 s on the GPU
cuBLAS FP32, M=  128:      284.5 us  45.29 TFLOP/s  rel err 5.6e-07
cuBLAS FP32, M= 1024:     1972.9 us  52.25 TFLOP/s  rel err 2.6e-06
cuBLAS FP32, M= 8192:    15978.6 us  51.61 TFLOP/s  rel err 3.0e-06

     M  your configuration                                   time  TFLOP/s     cuBLAS  share
   128  k6_32x128_bk32_4x4                               486.1 us    26.50   284.5 us  58.5%
  1024  k7_64x128_bk32_w32x64_it2_4x4                   3010.7 us    34.24  1972.9 us  65.5%
  8192  k7_64x128_bk32_w32x64_it2_4x4                  23139.3 us    35.64 15978.6 us  69.1%
Geometric mean of the three shares: 64.2%
```

### 9. Problem 14 Experiment (`p14_gap_exp.py` on Modal)
- **App ID:** `ap-3hIAhiUWGsOcxVMn2C7TBx` | **Run ID:** `fc-01M9MD8XP88XD4SQHZG4DATGX7`
```text
Run ID: fc-01M9MD8XP88XD4SQHZG4DATGX7 | 2026-12-12 05:58:09 UTC
cuBLAS FP32 (M=128): 286.3 us (45.00 TFLOP/s)
baseline (pad=0, 8-way write conflict)            :   490.6 us ( 58.4% cuBLAS, 26.27 TF/s, err=3.0e-06)
padded As (pad=4, 16B aligned, 0 write conflict)  :   477.3 us ( 60.0% cuBLAS, 26.99 TF/s, err=3.0e-06)
compute-only (pad=4, no HBM loads in K-loop)      :   349.7 us ( 81.9% cuBLAS, 36.84 TF/s, err=nan)
```
