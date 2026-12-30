# Assignment 1: Rooflines, Arithmetic Intensity and the Memory Hierarchy

**Author:** Karthik Balasubramanian  
**Course:** AI Kernel Engineering Workshop (Vizuara)  
**Date:** November 2026  
**Target Hardware:** NVIDIA H100 SXM (80GB HBM3, 132 SMs)  
**Target Model:** Qwen3-8B (Dense Transformer, 36 layers, $d = 4,096$)  

---

## Hardware & Model Constants (Tables 1 & 2)

### Table 1: NVIDIA H100 SXM (from Lectures 1, 3, and 5)
- **Streaming Multiprocessors (SMs):** 132
- **FP32 Lanes (CUDA Cores):** 128 per SM ($4 \text{ quadrants} \times 32$) = 16,896 cores total
- **CUDA Core Clock:** 1.98 GHz
- **FP32 Peak Compute (CUDA Cores):**
  $$132 \times 128 \times 2 \text{ ops/FMA} \times 1.98 \times 10^9 \approx 67.0 \text{ TFLOP/s}$$
- **Tensor Cores:** 4 per SM; each finishes 512 BF16 multiply-adds (1,024 operations) per clock tick (dense)
- **Tensor Core Clock:** 1.83 GHz (quoted peak)
- **BF16 Tensor Core Peak Compute (Dense):**
  $$132 \times 4 \times 1,024 \times 1.83 \times 10^9 \approx 989.4 \text{ TFLOP/s} \quad (\approx 990 \text{ TFLOP/s})$$
- **HBM3 Bandwidth:** 3.35 TB/s (80 GB capacity)
- **L2 Cache:** 50 MiB (52.4 MB), shared by all SMs
- **Per SM SRAM / Registers:** 65,536 32-bit registers (256 KB); 256 KB shared memory / L1; up to 2,048 threads (64 warps) in at most 32 blocks
- **Memory Latencies (alone):** Shared Memory ~52 ticks; L1 ~62 ticks; L2 ~320 ticks; HBM ~800 ticks
- **Memory Traffic Unit:** 32-byte sector ("crate")
- **Shared Memory:** 32 banks, delivering one 4-byte word per tick
- **Empty Kernel Launch Overhead:** ~2.0 µs

### Table 2: Qwen3-8B
- **Hidden Size ($d$):** 4,096
- **Transformer Blocks ($L$):** 36
- **Attention:** Grouped-Query Attention (GQA) with 32 Query heads, 8 Key-Value heads, head dimension $d_{\text{head}} = 128$
  - Query vector: $32 \times 128 = 4,096$
  - Key / Value vector: $8 \times 128 = 1,024$
- **MLP:** SwiGLU with gate, up, and down projections; intermediate size $d_{\text{mlp}} = 12,288$
- **Vocabulary:** 151,936 (separate input and output projection matrices)
- **Total Weights:** ~8.19 billion parameters in BF16 (2 bytes each) $\approx 16.38\text{ GB}$
- **Norms:** RMSNorm before attention, before MLP; per-head RMSNorm on $q$ and $k$ (QK-norm)
- **Positions:** RoPE with base 1,000,000

---

# Part A. The roofline on paper (30 points)

Lecture 1 ended on a recipe: count the operations, count the bytes, divide, compare with the ridge, and predict the time as the longer of the memory time and the compute time. Then measure, and explain the gap. Part A applies the recipe on paper. Part D measures.

## Problem 1 (ridge): Two ceilings, two ridges (6 points)

### (a) (2 points)
Using Table 1, compute the H100’s peak for dense BF16 on the tensor cores and for FP32 on the CUDA cores, each as a product of its parts. Then compute the two ridge points against HBM.  
*Deliverable: two peaks and two ridges, each with its product written out.*

#### 1. Dense BF16 Peak (Tensor Cores)
$$\begin{aligned}
\text{Peak}_{\text{BF16}} &= 132 \text{ SMs} \times 4 \text{ Tensor Cores/SM} \times 1,024 \text{ ops/tick} \times 1.83 \times 10^9 \text{ ticks/s} \\
&= 989.42976 \text{ TFLOP/s} \approx 989.43 \text{ TFLOP/s}
\end{aligned}$$

```python
>>> num_SMs = 132
>>> num_tensor_cores_per_sm = 4
>>> num_operations_per_tick = 1024
>>> total_clock_ticks_per_second = (1.83 * 10**9)
>>> num_flops_per_second = num_SMs * num_tensor_cores_per_sm * num_operations_per_tick * total_clock_ticks_per_second
>>> num_flops_per_second
989429760000000.0
>>> num_tera_flops_per_second = num_flops_per_second / (10**12)
>>> num_tera_flops_per_second
989.42976
# this is peak operations for dense BF16 operations on the tensor cores in a GPU: ~989.43 TFLOP/s
```

#### 2. FP32 Peak (CUDA Cores)
Each FP32 Fused Multiply-Add (FMA: $a \times b + c$) counts as 2 operations (1 multiply + 1 add).
$$\begin{aligned}
\text{Peak}_{\text{FP32}} &= 132 \text{ SMs} \times 4 \text{ quadrants/SM} \times 32 \text{ lanes/quadrant} \\
&\quad \times 2 \text{ ops/tick} \times 1.98 \times 10^9 \text{ ticks/s} \\
&= 66.90816 \text{ TFLOP/s} \approx 66.91 \text{ TFLOP/s}
\end{aligned}$$

```python
>>> num_SMs = 132
>>> num_quadrants_per_SM = 4
>>> num_active_lanes_per_quadrant = 32
>>> num_total_active_lanes = num_SMs * num_quadrants_per_SM * num_active_lanes_per_quadrant
>>> num_total_active_lanes
16896
>>> # one active lane does one multiply-add operation per tick
>>> # that is two operations
>>> num_operations_per_lane_per_tick = 2
>>> clocks_per_second = (1.98 * (10**9))
>>> total_flops_per_second = num_total_active_lanes * num_operations_per_lane_per_tick * clocks_per_second
>>> total_flops_per_second
66908160000000.0
>>> total_tera_flops_per_second = (total_flops_per_second / (10 **12))
>>> total_tera_flops_per_second
66.90816
>>> # peak FP32 floating point operations per second in cuda core is 66.908 Tera Flops / Second
```

#### 3. Ridge Points Against HBM ($3.35 \text{ TB/s} = 3.35 \times 10^{12} \text{ bytes/s}$)
$$\text{Ridge Point} = \frac{\text{Peak Compute (FLOP/s)}}{\text{Memory Bandwidth (Bytes/s)}}$$

- **Dense BF16 Ridge (Tensor Cores):**
  $$\text{Ridge}_{\text{BF16}} = \frac{989.42976 \times 10^{12} \text{ FLOP/s}}{3.35 \times 10^{12} \text{ bytes/s}} = \frac{989.42976}{3.35} \approx 295.35 \text{ FLOPs/byte}$$

- **FP32 Ridge (CUDA Cores):**
  $$\text{Ridge}_{\text{FP32}} = \frac{66.90816 \times 10^{12} \text{ FLOP/s}}{3.35 \times 10^{12} \text{ bytes/s}} = \frac{66.90816}{3.35} \approx 19.97 \text{ FLOPs/byte}$$

```python
>>> hbm_bandwidth_tb_s = 3.35
>>> bf16_ridge = 989.42976 / hbm_bandwidth_tb_s
>>> bf16_ridge
295.3521671641791
>>> fp32_ridge = 66.90816 / hbm_bandwidth_tb_s
>>> fp32_ridge
19.972585074626867
```

---

### (b) (2 points)
An A100 (80 GB, SXM) has 108 SMs. Each SM has 64 FP32 lanes and 4 tensor cores, and each tensor core finishes 256 BF16 multiply-adds per tick. Both run at 1.41 GHz, and its HBM2e delivers 2.04 TB/s. Compute its two peaks and its two ridges.  
*Deliverable: the same four numbers for the A100.*

#### 1. Dense BF16 Peak (Tensor Cores)
Each Tensor Core finishes 256 multiply-adds (FMA) per tick, where each multiply-add counts as 2 operations ($256 \times 2 = 512 \text{ ops/tick}$).
$$\begin{aligned}
\text{Peak}_{\text{BF16, A100}} &= 108 \text{ SMs} \times 4 \text{ Tensor Cores/SM} \times (256 \times 2) \text{ ops/tick} \times 1.41 \times 10^9 \text{ ticks/s} \\
&= 311.86944 \text{ TFLOP/s} \approx 311.87 \text{ TFLOP/s}
\end{aligned}$$

```python
>>> # 1. Dense BF16 Peak (Tensor Cores)
>>> num_SMs = 108
>>> num_tensor_cores_per_sm = 4
>>> # 256 multiply-adds per tick = 512 operations per tick
>>> num_operations_per_tick_in_tensor_core = 256 * 2
>>> num_clock_ticks_per_second = 1.41 * 10**9
>>> bf16_flops = num_SMs * num_tensor_cores_per_sm * num_operations_per_tick_in_tensor_core * num_clock_ticks_per_second
>>> bf16_tflops = bf16_flops / (10**12)
>>> bf16_tflops
311.86944
# Peak A100 BF16: ~311.87 TFLOP/s (datasheet quoted as 312 TFLOP/s)
```

#### 2. FP32 Peak (CUDA Cores)
Each SM has 64 FP32 lanes (16 lanes across 4 quadrants). Each lane completes 1 FMA (2 operations) per tick.
$$\begin{aligned}
\text{Peak}_{\text{FP32, A100}} &= 108 \text{ SMs} \times 64 \text{ FP32 lanes/SM} \times 2 \text{ ops/tick} \times 1.41 \times 10^9 \text{ ticks/s} \\
&= 19.49184 \text{ TFLOP/s} \approx 19.49 \text{ TFLOP/s}
\end{aligned}$$

```python
>>> # 2. FP32 Peak (CUDA Cores)
>>> num_fp32_lanes_per_sm = 64  # total per SM (16 per quadrant)
>>> total_lanes = num_SMs * num_fp32_lanes_per_sm
>>> total_lanes
6912
>>> fp32_flops = total_lanes * 2 * num_clock_ticks_per_second  # 2 ops per FMA
>>> fp32_tflops = fp32_flops / (10**12)
>>> fp32_tflops
19.49184
# Peak A100 FP32: ~19.49 TFLOP/s (datasheet quoted as 19.5 TFLOP/s)
```

#### 3. Ridge Points Against HBM2e ($2.04 \text{ TB/s} = 2.04 \times 10^{12} \text{ bytes/s}$)

- **Dense BF16 Ridge (Tensor Cores):**
  $$\text{Ridge}_{\text{BF16, A100}} = \frac{311.86944 \times 10^{12} \text{ FLOP/s}}{2.04 \times 10^{12} \text{ bytes/s}} = \frac{311.86944}{2.04} \approx 152.88 \text{ FLOPs/byte}$$

- **FP32 Ridge (CUDA Cores):**
  $$\text{Ridge}_{\text{FP32, A100}} = \frac{19.49184 \times 10^{12} \text{ FLOP/s}}{2.04 \times 10^{12} \text{ bytes/s}} = \frac{19.49184}{2.04} \approx 9.55 \text{ FLOPs/byte}$$

```python
>>> # 3. Ridges against HBM2e (2.04 TB/s)
>>> hbm_bandwidth = 2.04
>>> bf16_ridge = bf16_tflops / hbm_bandwidth
>>> bf16_ridge
152.87717647058823
# BF16 Ridge: ~152.88 FLOPs/byte

>>> fp32_ridge = fp32_tflops / hbm_bandwidth
>>> fp32_ridge
9.554823529411765
# FP32 Ridge: ~9.55 FLOPs/byte
```

---

### (c) (2 points)
From the A100 to the H100, by what factor did the BF16 peak grow, and by what factor the bandwidth? A kernel whose arithmetic intensity equals the A100’s BF16 ridge runs on the H100: what fraction of the H100’s BF16 peak can it reach at best? In two sentences, what does this trend mean for the work of a kernel engineer?  
*Deliverable: two factors, one fraction and two sentences.*

#### 1. Growth Factors
- **BF16 Peak Compute Growth Factor:**
  $$\frac{\text{H100 BF16 Peak}}{\text{A100 BF16 Peak}} = \frac{989.42976 \text{ TFLOP/s}}{311.86944 \text{ TFLOP/s}} \approx 3.17\times$$

- **Memory Bandwidth Growth Factor:**
  $$\frac{\text{H100 HBM Bandwidth}}{\text{A100 HBM Bandwidth}} = \frac{3.35 \text{ TB/s}}{2.04 \text{ TB/s}} \approx 1.64\times$$

#### 2. Fraction of H100’s BF16 Peak Reached
A kernel with arithmetic intensity equal to the A100's BF16 ridge ($I = 152.88 \text{ FLOPs/byte}$) is **memory-bound** on the H100 (since the H100 ridge is $295.35 \text{ FLOPs/byte}$).
The maximum performance it can reach on the H100 is:
$$\text{Attainable Performance} = I \times \text{Bandwidth}_{\text{H100}} = 152.877 \text{ FLOPs/byte} \times 3.35 \text{ TB/s} \approx 512.14 \text{ TFLOP/s}$$

As a fraction of the H100's BF16 peak ($989.43 \text{ TFLOP/s}$):
$$\text{Fraction} = \frac{512.14 \text{ TFLOP/s}}{989.43 \text{ TFLOP/s}} = \frac{\text{Ridge}_{\text{A100}}}{\text{Ridge}_{\text{H100}}} = \frac{152.877}{295.352} \approx 0.518 \quad (51.8\%)$$

```python
>>> # Factors and fraction calculation
>>> bf_16_growth_from_A100_to_H100 = 989.42976 / 311.86944
>>> bf_16_growth_from_A100_to_H100
3.1725768321513

>>> bandwidth_growth_from_A100_to_H100 = 3.35 / 2.04
>>> bandwidth_growth_from_A100_to_H100
1.642156862745098

>>> arithmetic_intensity_of_BF16_in_H100 = 295.3521671641791
>>> arithmetic_intensity_of_BF16_in_A100 = 152.87717647058823
>>> fraction_of_H100_peak_A100_reaches = arithmetic_intensity_of_BF16_in_A100 / arithmetic_intensity_of_BF16_in_H100
>>> fraction_of_H100_peak_A100_reaches
0.5176098009993864
```

#### 3. What this trend means for a kernel engineer
Because compute grew nearly twice as fast as memory bandwidth, kernels become more memory-bound on newer GPUs. This means a kernel engineer must focus more on keeping data on-chip and reducing memory traffic rather than squeezing out more arithmetic.

**AI use:** Checked factor calculations and fractions using Python REPL; formatted formulas in LaTeX and drafted concise explanation for generational hardware trends.

---

## Problem 2 (intensity): Arithmetic intensity of six operations (10 points)

| Operation | Type | Size |
| :--- | :--- | :--- |
| **1. Vector add, $c = a + b$ (Lecture 4’s vecadd)** | FP32 | $n = 2^{28}$ elements |
| **2. ReLU, $y = \max(x, 0)$** | BF16 | $n = 2^{28}$ elements |
| **3. Softmax of every row** | FP32 | an $8,192 \times 8,192$ matrix |
| **4. GEMV, $y = xW$ (Qwen3-8B’s up projection, one token)** | BF16 | $x: 1 \times 4,096$, $W: 4,096 \times 12,288$ |
| **5. GEMM, $C = AB$** | BF16 | all three $4,096 \times 4,096$ |
| **6. Transpose** | FP32 | an $8,192 \times 8,192$ matrix |

Count ReLU as one operation per element, and softmax as five per element (maximum, subtract, exponential, add, divide), with each row read once and written once.

### (a) (6 points)
For each operation find the operations, the bytes, the arithmetic intensity, which roof applies (tensor cores or CUDA cores), whether it is memory-bound or compute-bound, and the predicted time on the H100. For the transpose, say what you can and cannot compute.  
*Deliverable: one table, with a row for each operation.*

#### Hardware Reference Ceilings (from Problem 1)
- **HBM3 Bandwidth:** $3.35 \text{ TB/s} = 3.35 \times 10^{12} \text{ bytes/s}$
- **CUDA Cores (FP32 Peak):** $66.91 \text{ TFLOP/s} = 66.90816 \times 10^{12} \text{ FLOP/s}$ (Ridge: $19.97 \text{ FLOPs/byte}$)
- **Tensor Cores (BF16 Dense Peak):** $989.43 \text{ TFLOP/s} = 989.42976 \times 10^{12} \text{ FLOP/s}$ (Ridge: $295.35 \text{ FLOPs/byte}$)

#### Summary Table

| Operation | Prec. | Operations (FLOPs) | Bytes Moved (HBM) | AI (FLOPs/B) | Roof | Bound | $t_{\text{pred}}$ (H100) |
|:------------------| :---: |-----------------:|------------------:|------------:|:------:|:-------:|---------------:|
| **1. Vector add** ($c = a + b$) | FP32 | 268,435,456 | 3,221,225,472 | 0.0833 | CUDA | **Memory** | **0.9616 ms** |
| **2. ReLU** ($y = \max(x, 0)$) | BF16 | 268,435,456 | 1,073,741,824 | 0.2500 | CUDA | **Memory** | **0.3205 ms** |
| **3. Softmax** (row-wise) | FP32 | 335,544,320 | 536,870,912 | 0.6250 | CUDA | **Memory** | **0.1603 ms** |
| **4. GEMV** ($y = xW$) | BF16 | 100,663,296 | 100,696,064 | 0.9997 | Tensor | **Memory** | **0.0301 ms** |
| **5. GEMM** ($C = AB$) | BF16 | 137,438,953,472 | 100,663,296 | 1,365.33 | Tensor | **Compute** | **0.1389 ms** |
| **6. Transpose** | FP32 | 0 | 536,870,912 | 0.0000 | CUDA | **Memory** | **0.1603 ms** |

---

#### Derivations and Notes for Table 2(a)

1. **Which Roof Applies?**
   - **Tensor Cores:** Specialized exclusively for low-precision matrix multiplications. They run **GEMV (4)** and **GEMM (5)** in BF16.
   - **CUDA Cores:** General-purpose ALUs that execute all elementwise math and FP32 operations. They run **Vector add (1)**, **ReLU (2)** (comparison/max is not a matrix multiply, so it cannot run on Tensor Cores despite being BF16), **Softmax (3)**, and **Transpose (6)**.

2. **Memory vs. Compute Bound:**
   - For CUDA Cores, Ridge $= 19.97 \text{ FLOPs/byte}$. Since Vector add ($0.0833$), ReLU ($0.25$), and Softmax ($0.625$) are all $\ll 19.97$, they are strictly **memory-bound**.
   - For Tensor Cores, Ridge $= 295.35 \text{ FLOPs/byte}$.
     - GEMV ($I \approx 1.000 \ll 295.35$) has zero weight reuse and is strictly **memory-bound**.
     - GEMM ($I \approx 1,365.33 \gg 295.35$) reuses weights across all $4,096$ tokens and is strictly **compute-bound**.
   - Time formula: $t_{\text{pred}} = \max\left(\frac{\text{Bytes}}{3.35 \times 10^{12}}, \frac{\text{FLOPs}}{\text{Peak FLOP/s}}\right)$.

3. **What can and cannot be computed for Transpose:**
   - **Can compute:** Total memory traffic moved across HBM ($536,870,912 \text{ bytes}$ for reading and writing an $8,192 \times 8,192$ FP32 matrix) and the minimum memory-bound time on HBM ($t_{\text{memory}} = \frac{536,870,912}{3.35 \times 10^{12}} \approx 0.1603\text{ ms}$).
   - **Cannot compute:** A meaningful arithmetic intensity ($0 \text{ ops} / \text{Bytes} = 0$) or a compute-bound ceiling, because transpose performs zero floating-point arithmetic.

---

### (b) (2 points)
Put the five operations that do arithmetic on one roofline, each under the roof that applies. Where would the transpose go, and how would you judge whether a transpose kernel is a good one?  
*Deliverable: a roofline with five labelled dots, and two sentences.*

#### Roofline Diagram

![Problem 2(b) Roofline](figures/fig_prob2_roofline.png)

- **Tensor Cores (BF16):** Peak $= 989.43 \text{ TFLOP/s}$, Ridge $= 295.35 \text{ FLOPs/byte}$
  - **GEMV:** $I \approx 1.000 \text{ FLOPs/byte} \implies$ sits on the slanted memory-bound slope at $3.35 \text{ TFLOP/s}$.
  - **GEMM:** $I \approx 1,365.33 \text{ FLOPs/byte} \implies$ sits on the flat compute-bound ceiling at $989.43 \text{ TFLOP/s}$.
- **CUDA Cores (FP32):** Peak $= 66.91 \text{ TFLOP/s}$, Ridge $= 19.97 \text{ FLOPs/byte}$
  - **Vector add:** $I \approx 0.0833 \text{ FLOPs/byte} \implies$ sits on the slanted memory-bound slope at $0.279 \text{ TFLOP/s}$.
  - **ReLU:** $I = 0.2500 \text{ FLOPs/byte} \implies$ sits on the slanted memory-bound slope at $0.838 \text{ TFLOP/s}$.
  - **Softmax:** $I = 0.6250 \text{ FLOPs/byte} \implies$ sits on the slanted memory-bound slope at $2.094 \text{ TFLOP/s}$.

#### Where does Transpose go, and how is it judged?
Transpose cannot be plotted on an arithmetic roofline diagram because it performs zero arithmetic operations ($I = 0 \text{ FLOPs/byte}$, which maps to $-\infty$ on a logarithmic intensity axis), making it a pure memory-movement kernel. A transpose kernel is judged instead by how close its achieved memory bandwidth comes to the HBM bandwidth ceiling (or a pure memory copy `dst.copy_(src)`), which in turn depends on whether it achieves coalesced global memory reads/writes and avoids shared memory bank conflicts.

---

### (c) (2 points)
Same arithmetic, different bytes.

#### 1. Softmax
A softmax kernel reads each row from HBM three times (once for the maximum, once for the sum of exponentials, once to normalise) and writes it once. What are its intensity and its predicted time? What lets a kernel read each row only once, and why does a row of 8,192 FP32 numbers make that easy?

- **Operations:**
  $$\text{Operations} = 5 \times 8,192 \times 8,192 = 335,544,320 \text{ FLOPs}$$
- **Memory Traffic:**
  $$\text{Bytes} = (\underbrace{3 \times 4 \times 8,192^2}_{\text{3 reads from HBM}}) + (\underbrace{4 \times 8,192^2}_{\text{1 write to HBM}}) = 16 \times 8,192^2 = 1,073,741,824 \text{ bytes} \ (1 \text{ GiB})$$
- **Arithmetic Intensity ($I$):**
  $$I = \frac{5 \times 8,192^2}{16 \times 8,192^2} = \frac{5}{16} = \mathbf{0.3125 \text{ FLOPs/byte}}$$
  *(Exactly half the intensity of the single-read kernel).*
- **Predicted Time on H100 ($t_{\text{pred}}$):**
  Since $I = 0.3125 \ll 19.97 \text{ FLOPs/byte}$ (CUDA ridge), it is strictly memory-bound:
  $$t_{\text{pred}} = \frac{1,073,741,824 \text{ bytes}}{3.35 \times 10^{12} \text{ bytes/s}} \approx \mathbf{0.3205 \text{ ms}} \ (320.5\ \mu\text{s})$$
  *(Takes $2\times$ longer than the $0.1603\text{ ms}$ single-read kernel).*

```python
>>> # Softmax (3 reads + 1 write)
>>> softmax_total_bytes_v2 = 4 * (4 * 8192 * 8192)  # 1,073,741,824 bytes
>>> softmax_total_operations = 5 * 8192 * 8192       # 335,544,320 ops
>>> softmax_arithmetic_intensity_v2 = softmax_total_operations / softmax_total_bytes_v2
>>> softmax_arithmetic_intensity_v2
0.3125
>>> peak_bandwidth = 3.35 * (10**12)
>>> peak_compute_flops_cuda = 66.90816 * (10**12)
>>> predicted_softmax_time_in_h100_in_seconds_v2 = max(softmax_total_bytes_v2 / peak_bandwidth, softmax_total_operations / peak_compute_flops_cuda)
>>> predicted_softmax_time_in_h100_in_seconds_v2
0.00032051994746268655  # ~0.3205 ms (320.5 us)
```

- **What lets a kernel read each row only once, and why is 8,192 FP32 numbers easy?**
  Storing the row in fast on-chip memory (**Shared Memory / Registers**) after reading it once from HBM allows threads to find the maximum, compute exponentials, sum them, and normalize without touching slow HBM again until writing the final output. This is easy for a row of 8,192 FP32 numbers because its size is only $8,192 \times 4\text{ bytes} = \mathbf{32\text{ KB}}$, which easily fits inside an SM's **256 KB of shared memory / SRAM**.

---

#### 2. GEMM without Reuse
A GEMM kernel fetches both operands of every multiply-add from HBM, with no reuse at all. What are its bytes, its intensity and its predicted time, and how many times slower is it than your answer in (a)? In one sentence, what does a good GEMM kernel do that this one does not?  
*Deliverable: two short answers with their arithmetic.*

- **Arithmetic and Bytes Moved:**
  - **Why $4,096^3$ multiply-adds?** Computing a single output element $C[i, j]$ is a dot product between row $i$ of matrix $A$ and column $j$ of matrix $B$, which requires $4,096$ multiply-adds ($\sum_{k=0}^{4095} A[i, k] \times B[k, j]$). Since output matrix $C$ has $4,096 \times 4,096$ elements, the entire matrix multiplication performs:
    $$\text{Total Multiply-Adds} = 4,096 \times 4,096 \times 4,096 = 4,096^3$$
    With each multiply-add counting as $2$ operations (1 multiply + 1 add), total operations are:
    $$\text{Operations} = 2 \times 4,096^3 = 137,438,953,472 \text{ FLOPs}$$
  - **Memory Traffic:** In this un-tiled kernel with **no reuse at all**, both operands ($A[i, k]$ and $B[k, j]$) are freshly fetched from HBM for **every single one** of the $4,096^3$ multiply-adds. In BF16, each operand is $2\text{ bytes}$ ($2 \times 2 = 4\text{ bytes}$ read per multiply-add). The final output matrix $C$ is written once ($2 \times 4,096^2\text{ bytes}$).
    $$\begin{aligned}
    \text{Bytes} &= (\underbrace{4 \times 4,096^3}_{\text{input reads without reuse}}) + (\underbrace{2 \times 4,096^2}_{\text{output writes}}) \\
    &= 274,877,906,944 + 33,554,432 = \mathbf{274,911,461,376 \text{ bytes}} \ (\approx 274.91 \text{ GB})
    \end{aligned}$$
    *(Notice this moves $2,731\times$ more bytes from HBM than the $100.66\text{ MB}$ moved by a good GEMM kernel).*
- **Arithmetic Intensity ($I$):**
  $$I = \frac{137,438,953,472}{274,911,461,376} \approx \mathbf{0.4999 \approx 0.5000 \text{ FLOPs/byte}}$$
  *(Down from $1,365.33 \text{ FLOPs/byte}$ in Part a).*
- **Predicted Time on H100 ($t_{\text{pred}}$):**
  According to the roofline model, time is the maximum of memory time and compute time:
  $$t_{\text{memory}} = \frac{274,911,461,376 \text{ bytes}}{3.35 \times 10^{12} \text{ bytes/s}} \approx 0.08206 \text{ s} \ (82.06 \text{ ms})$$
  $$t_{\text{compute}} = \frac{137,438,953,472 \text{ FLOPs}}{989.42976 \times 10^{12} \text{ FLOP/s}} \approx 0.0001389 \text{ s} \ (0.1389 \text{ ms})$$
  $$t_{\text{pred}} = \max(t_{\text{memory}}, \, t_{\text{compute}}) = \mathbf{0.08206 \text{ s}} = \mathbf{82.06 \text{ ms}}$$
  *(Because $I \approx 0.5 \ll 295.35 \text{ FLOPs/byte}$, GEMM collapses from compute-bound to strictly memory-bound).*
- **Comparison with Part (a):**
  $$\text{Slowdown Factor} = \frac{t_{\text{pred, v2}}}{t_{\text{pred, v1}}} = \frac{82.063 \text{ ms}}{0.1389 \text{ ms}} \approx \mathbf{591\times \text{ slower}}$$

```python
>>> # GEMM without reuse
>>> gemm_total_operations = 2 * 4096 * 4096 * 4096
>>> gemm_input_bytes_v2 = (2 * 4096 * 4096 * 4096) * 2  # 2 operands * 2 bytes * 4096^3
>>> gemm_output_bytes_v2 = 2 * 4096 * 4096
>>> gemm_total_bytes_v2 = gemm_input_bytes_v2 + gemm_output_bytes_v2
>>> gemm_total_bytes_v2
274911461376
>>> gemm_arithmetic_intensity_v2 = gemm_total_operations / gemm_total_bytes_v2
>>> gemm_arithmetic_intensity_v2
0.4999389722934212
>>> peak_bandwidth = 3.35 * (10**12)
>>> peak_compute_flops = 989.42976 * (10**12)
>>> predicted_gemm_time_in_h100_in_seconds_v2 = max(gemm_total_bytes_v2 / peak_bandwidth, gemm_total_operations / peak_compute_flops)
>>> predicted_gemm_time_in_h100_in_seconds_v2
0.08206312279880597  # ~82.06 ms
>>> predicted_time_increase_factor = predicted_gemm_time_in_h100_in_seconds_v2 / (gemm_total_operations / peak_compute_flops)
>>> predicted_time_increase_factor
590.7764417910448  # ~591x slower
```

- **What a good GEMM kernel does that this one does not:**  
  A good GEMM kernel tiles matrix inputs into fast on-chip shared memory and registers, reusing each loaded element thousands of times across parallel multiply-adds instead of re-fetching operands from slow HBM for every individual operation.

**AI use:** Checked arithmetic and factor slowdowns in Python REPL for unfused softmax and un-tiled GEMM; formatted equations and explanations in LaTeX.

---

## Problem 3 (napkin): The napkin audit of Qwen3-8B (14 points)

Lecture 1 left you a napkin audit of a 7B model. Here it is in full, for Qwen3-8B (Table 2), one transformer block at a time. Split a block’s work into four families:
- **(i)** the attention projections: Q, K, V and O;
- **(ii)** attention itself: the scores $QK^\top$, the softmax and the weighted sum $PV$, against the KV cache;
- **(iii)** the MLP: the gate, up and down projections;
- **(iv)** the elementwise operations and norms: two RMSNorms, QK-norm on $q$ and $k$, RoPE on $q$ and $k$, $\text{SiLU}(\text{gate}) \times \text{up}$, and two residual adds.

Treat Q, K and V as one matmul with a $4,096 \times 6,144$ weight, and gate and up as one with a $4,096 \times 24,576$ weight, as serving engines do; O and down are matmuls of their own. Each matmul reads its input and its weights once and writes its output once. In family (ii), count 5 operations per score for the softmax, and use 4,096 keys at decode. For family (iv), use these operations per output element: RMSNorm 4, QK-norm 4, RoPE 3, $\text{SiLU}(\text{gate}) \times \text{up}$ 5, residual add 1. Treat each of these as its own kernel that reads its inputs from HBM and writes its output to HBM, and leave out the norms’ small weight vectors and RoPE’s tables. Compare family (iv) with the CUDA-core roof and the other three with the tensor-core roof.

There are two phases:
- **Decode:** one new token for one user, with 4,096 earlier tokens in the KV cache.
- **Prefill:** a prompt of 2,048 tokens for one user. Attention is causal, so count $S^2 / 2$ query-key pairs, and it is computed the way FlashAttention does it: the $S \times S$ scores never reach HBM.

### (a) (6 points)
For each family in each phase, find the operations, the bytes, the arithmetic intensity, the bound and the predicted time for one block. Put the eight dots on one roofline.  
*Deliverable: two tables (decode and prefill) and one roofline with eight labelled dots.*

Using H100 SXM ceilings from Problem 1 ($\text{BW} = 3.35\text{ TB/s}$, Tensor Core peak $= 989.43\text{ TFLOP/s}$, ridge $= 295.35\text{ FLOPs/B}$; CUDA Core peak $= 66.91\text{ TFLOP/s}$, ridge $= 19.97\text{ FLOPs/B}$) and `plot_prob3.py`:

#### Table 3(a)-1: One-Block Prefill ($S = 2,048$ tokens, causal, FlashAttention)

| Family | Operations (FLOPs) | Bytes (HBM) | AI (FLOPs/B) | Roof & Bound | Time ($\mu\text{s}$) |
|----------------------------------------|-------------------:|----------------:|-------------:|:----------------:|-----------:|
| **(i) Attn projections (QKV + O)** | 171,798,691,840 | 159,383,552 | 1,077.895 | Tensor — **Compute** | 173.634 |
| **(ii) Attention ($QK^\top$, softmax, $PV$)** | 34,695,282,688 | 41,943,040 | 827.200 | Tensor — **Compute** | 35.066 |
| **(iii) MLP (gate+up + down)** | 618,475,290,624 | 486,539,264 | 1,271.172 | Tensor — **Compute** | 625.082 |
| **(iv) Elementwise & norms** | 283,115,520 | 402,653,184 | 0.703 | CUDA — **Memory** | 120.195 |
| **Total (1 block)** | **825,252,380,672** | **1,090,519,040** | — | **Mixed** | **953.977** |

#### Table 3(a)-2: One-Block Decode ($S = 1$ new token, $4,096$ keys in KV cache)

| Family | Operations (FLOPs) | Bytes (HBM) | AI (FLOPs/B) | Roof & Bound | Time ($\mu\text{s}$) |
|----------------------------------|-------------------:|----------------:|-------------:|:----------------:|-----------:|
| **(i) Attn projections (QKV + O)** | 83,886,080 | 83,922,944 | 1.000 | Tensor — **Memory** | 25.052 |
| **(ii) Attention ($QK^\top$, softmax, $PV$)** | 67,764,224 | 16,793,600 | 4.035 | Tensor — **Memory** | 5.013 |
| **(iii) MLP (gate+up + down)** | 301,989,888 | 302,080,000 | 1.000 | Tensor — **Memory** | 90.173 |
| **(iv) Elementwise & norms** | 138,240 | 196,608 | 0.703 | CUDA — **Memory** | 0.059 |
| **Total (1 block, Decode)** | **453,778,432** | **402,993,152** | — | **All Memory-bound** | **120.296** |

*Notes on key formulas:*
- **Matmul families (i) & (iii):** $\text{Ops}(M, K, N) = 2MKN$ and $\text{Bytes}(M, K, N) = 2(MK + KN + MN)$ in BF16.
- **Family (ii) (Attention):** $517\text{ ops/score}$ ($256$ for $QK^\top$, $5$ for softmax, $256$ for $PV$) across $32$ query heads. Prefill counts $S^2/2$ causal pairs and keeps $S \times S$ scores in SRAM (reading $Q, K, V$ and writing $O_{\text{ctx}}$ once); Decode reads $1$ query and $4,096$ KV-cache tokens ($8$ KV heads $\times 128 = 1,024$ width).
- **Family (iv) (Elementwise & norms):** Per token: $2\times\text{RMSNorm}$ ($4,096\times 4$ ops; $2\times 4,096$ read+write), QK-norm ($5,120\times 4$ ops; read+write $q,k$), RoPE ($5,120\times 3$ ops; read+write $q,k$), $\text{SiLU}(\text{gate})\times\text{up}$ ($12,288\times 5$ ops; $2$ reads + $1$ write of $12,288$), and $2\times\text{residual add}$ ($4,096\times 1$ ops; $2$ reads + $1$ write of $4,096$).

```python
# Self-documenting Python model for one Qwen3-8B block (see plot_prob3.py)
BF16_BYTES = 2
HBM_BW = 3.35e12
PEAK_TENSOR = 989.43e12
PEAK_CUDA = 66.91e12

def matmul_ops(M, K, N):
    return 2 * M * K * N

def matmul_bytes(M, K, N):
    input_read = BF16_BYTES * M * K
    weight_read = BF16_BYTES * K * N
    output_write = BF16_BYTES * M * N
    return input_read + weight_read + output_write

def family1_attn_proj(S):
    """Family (i): fused QKV projection + O projection."""
    qkv_ops = matmul_ops(S, 4096, 6144)
    o_ops   = matmul_ops(S, 4096, 4096)
    qkv_bytes = matmul_bytes(S, 4096, 6144)
    o_bytes   = matmul_bytes(S, 4096, 4096)
    return qkv_ops + o_ops, qkv_bytes + o_bytes

def family2_flash_attn(S, kv_len, causal=False):
    """Family (ii): QK^T + softmax (5 ops/score) + PV; FlashAttention keeps SxS scores in SRAM."""
    num_q_heads, head_dim = 32, 128
    d_q, d_kv = 4096, 1024

    # Operations: count S^2/2 causal pairs in prefill, or S * kv_len in decode
    scores_per_head = (S * S) // 2 if causal else (S * kv_len)
    total_scores = num_q_heads * scores_per_head
    qk_ops = total_scores * (2 * head_dim)
    softmax_ops = total_scores * 5
    pv_ops = total_scores * (2 * head_dim)
    total_ops = qk_ops + softmax_ops + pv_ops

    # HBM Bytes: read Q, read K, read V, write context_vec (0 bytes for SxS scores)
    q_read_bytes   = BF16_BYTES * S * d_q
    k_read_bytes   = BF16_BYTES * kv_len * d_kv
    v_read_bytes   = BF16_BYTES * kv_len * d_kv
    out_write_bytes = BF16_BYTES * S * d_q
    total_bytes = q_read_bytes + k_read_bytes + v_read_bytes + out_write_bytes
    return total_ops, total_bytes

def family3_mlp(S):
    """Family (iii): fused gate+up projection + down projection."""
    gate_up_ops = matmul_ops(S, 4096, 24576)
    down_ops    = matmul_ops(S, 12288, 4096)
    gate_up_bytes = matmul_bytes(S, 4096, 24576)
    down_bytes    = matmul_bytes(S, 12288, 4096)
    return gate_up_ops + down_ops, gate_up_bytes + down_bytes

def family4_elementwise(S):
    """Family (iv): 2 RMSNorms, QK-norm, RoPE, SiLU(gate)*up, and 2 residual adds."""
    # Operations
    rmsnorm_ops  = 2 * (S * 4096 * 4)
    qknorm_ops   = S * (4096 + 1024) * 4
    rope_ops     = S * (4096 + 1024) * 3
    swiglu_ops   = S * 12288 * 5
    residual_ops = 2 * (S * 4096 * 1)
    total_ops = rmsnorm_ops + qknorm_ops + rope_ops + swiglu_ops + residual_ops

    # HBM Bytes (each kernel reads its own inputs and writes its own output)
    rmsnorm_bytes  = 2 * BF16_BYTES * (S * 4096 + S * 4096)           # 1 read + 1 write
    qknorm_bytes   = BF16_BYTES * (2 * (S * 4096 + S * 1024))         # read q,k + write q,k
    rope_bytes     = BF16_BYTES * (2 * (S * 4096 + S * 1024))         # read q,k + write q,k
    swiglu_bytes   = BF16_BYTES * (S * 12288 + S * 12288 + S * 12288) # read gate, up + write out
    residual_bytes = 2 * BF16_BYTES * (S * 4096 + S * 4096 + S * 4096)# 2 reads + 1 write
    total_bytes = rmsnorm_bytes + qknorm_bytes + rope_bytes + swiglu_bytes + residual_bytes
    return total_ops, total_bytes

def block_audit(S, kv_len, causal=False, bw=HBM_BW, peak_tensor=PEAK_TENSOR, peak_cuda=PEAK_CUDA):
    families = [
        ("i",   *family1_attn_proj(S),                 peak_tensor),
        ("ii",  *family2_flash_attn(S, kv_len, causal), peak_tensor),
        ("iii", *family3_mlp(S),                       peak_tensor),
        ("iv",  *family4_elementwise(S),               peak_cuda),
    ]
    return {
        name: (ops, byt, ops / byt, max(byt / bw, ops / peak) * 1e6)
        for name, ops, byt, peak in families
    }
```

![Problem 3(a): Qwen3-8B One-Block Audit on H100 SXM Dual Roofline](figures/fig_prob3_roofline.png)

---

### (b) (3 points)
Decode, the whole model. Add up one token’s predicted time through all 36 blocks and the output layer ($4,096 \times 151,936$ weights, read in full for every token). What bound on tokens per second does that give? Redo it with 128 tokens of context, close to Lecture 1’s measurement, and compare with the 149 tokens a second measured there. What fraction of your bound did vLLM reach? Name the three causes that you think cost the most of the rest.  
*Deliverable: two bounds, one fraction, and three causes in a sentence each.*

```python
def decode_model_bound(kv_len, n_blocks=36, bw=3.35e12, peak_tensor=989.43e12):
    """Returns (blocks_ms, lm_head_ms, total_ms, tokens_per_sec) for 1 decode token."""
    res = block_audit(1, kv_len, causal=False, bw=bw, peak_tensor=peak_tensor)
    t_blocks_s = n_blocks * sum(v[3] for v in res.values()) * 1e-6
    ops_out = matmul_ops(1, 4096, 151936)
    bytes_out = matmul_bytes(1, 4096, 151936)
    t_out_s = max(bytes_out / bw, ops_out / peak_tensor)
    t_total_s = t_blocks_s + t_out_s
    return t_blocks_s * 1e3, t_out_s * 1e3, t_total_s * 1e3, 1.0 / t_total_s
```

- **Output layer (`lm_head`, $1 \times 4,096$ times $4,096 \times 151,936$):**
  $$\text{Ops}_{\text{out}} = 2 \times 1 \times 4,096 \times 151,936 = 1,244,659,712 \text{ FLOPs}$$
  $$\text{Bytes}_{\text{out}} = 2 \times (4,096 + 4,096 \times 151,936 + 151,936) = 1,244,971,776 \text{ B} \approx 1.245 \text{ GB}$$
  $$t_{\text{out}} = \frac{1,244,971,776}{3.35 \times 10^{12}} \approx 0.3716 \text{ ms}$$
- **Bound 1 (4,096-token context):**
  $$t_{\text{total}}(4,096) = 36 \times 120.296\ \mu\text{s} + 0.3716\text{ ms} = 4.3307\text{ ms} + 0.3716\text{ ms} = 4.7023\text{ ms}$$
  $$\text{Bound}(4,096) = \frac{1}{4.7023 \times 10^{-3}\text{ s}} \approx \mathbf{212.66\text{ tokens/s}}$$
- **Bound 2 (128-token context):**
  At $kv\_len = 128$, each block's Attention reads $2 \times (4096 + 128\times 1024 + 128\times 1024 + 4096) = 540,672\text{ B}$ ($0.1614\ \mu\text{s}$), reducing one block to $115.445\ \mu\text{s}$:
  $$t_{\text{total}}(128) = 36 \times 115.445\ \mu\text{s} + 0.3716\text{ ms} = 4.1560\text{ ms} + 0.3716\text{ ms} = 4.5276\text{ ms}$$
  $$\text{Bound}(128) = \frac{1}{4.5276 \times 10^{-3}\text{ s}} \approx \mathbf{220.87\text{ tokens/s}}$$
- **Fraction reached by vLLM:**
  $$\frac{149\text{ tokens/s}}{220.87\text{ tokens/s}} \approx \mathbf{67.46\%} \quad (\approx 0.675)$$
- **Three main causes for the remaining ~32.5% gap:**
  1. **Kernel launch and scheduling overhead:** Launching many small kernels across all 36 blocks (~2.0 µs per launch), along with Python and vLLM scheduling work, adds fixed latency between GPU operations.
  2. **Achievable HBM bandwidth below the 3.35 TB/s peak:** Real decode kernels fall short of the theoretical 3.35 TB/s HBM ceiling because small batch-1 reads cannot keep enough bytes in flight to saturate the memory bus.
  3. **Extra unmodeled work:** Auxiliary data left out of our paper audit—such as norm weight vectors, RoPE tables, KV-cache lookups, and final token sampling—adds extra memory traffic and stalls.

---

### (c) (2 points)
Prefill. What share of a block’s predicted time goes to family (iv), and what share of its operations? What does the difference tell you about where kernel work pays off?  
*Deliverable: two percentages and two sentences.*

```python
def prefill_family4_shares():
    pref = block_audit(2048, 2048, causal=True)
    tot_ops = sum(v[0] for v in pref.values())
    tot_time = sum(v[3] for v in pref.values())
    return (pref["iv"][3] / tot_time) * 100, (pref["iv"][0] / tot_ops) * 100
```

- **Share of predicted time:** $\frac{120.195\ \mu\text{s}}{953.977\ \mu\text{s}} \approx \mathbf{12.60\%}$
- **Share of operations:** $\frac{283,115,520}{825,252,380,672} \approx \mathbf{0.0343\%}$
- **Interpretation:** Even though family (iv) accounts for only $0.034\%$ of the block's arithmetic operations, it consumes $12.60\%$ of the total prefill runtime because every unfused elementwise and norm kernel is severely memory-bound ($0.703\text{ FLOPs/B}$) and repeatedly round-trips large activation tensors to and from HBM. Consequently, **kernel fusion**—folding norms, RoPE, residual adds, and $\text{SiLU}(\text{gate})\times\text{up}$ into adjacent matmuls or single fused kernels to eliminate intermediate HBM traffic—pays off far more than micro-optimizing their already negligible FLOP counts.

---

### (d) (3 points)
Raising operations per byte. Lecture 1 named three levers: more users in a batch, lower precision, and the kernel itself. Now $B$ users decode together, each with 4,096 tokens of context.
1. Write the arithmetic intensity of the up projection ($B \times 4,096$ times $4,096 \times 12,288$) as a function of $B$, and find the smallest $B$ that reaches the BF16 ridge.
2. What happens to the intensity of family (ii) as $B$ grows, and why? At what $B$ does reading the users’ KV caches take longer than reading the block’s weights?
3. Redo (1) with the weights stored in 8 bits, and then in 4 bits, while the activations and the arithmetic stay in BF16.  
*Deliverable: three short answers with their arithmetic.*

```python
import math

def up_proj_intensity(B, weight_bytes=2.0):
    """Arithmetic intensity of (B x 4096) @ (4096 x 12288) with BF16 activations."""
    ops = 2 * B * 4096 * 12288
    byt = 2 * B * (4096 + 12288) + weight_bytes * (4096 * 12288)
    return ops / byt

def min_batch_for_ridge(weight_bytes=2.0, ridge=989.43 / 3.35):
    """Smallest integer batch size B reaching the BF16 Tensor Core ridge."""
    denom = 2 * 4096 * 12288 - ridge * 2 * (4096 + 12288)
    return math.ceil((ridge * weight_bytes * 4096 * 12288) / denom)
```

1. **Up projection intensity as a function of $B$, and smallest $B$ to reach BF16 ridge ($295.35\text{ FLOPs/B}$):**
   $$I(B) = \frac{2 \cdot B \cdot 4,096 \cdot 12,288}{2 \cdot (B \cdot 4,096 + 4,096 \cdot 12,288 + B \cdot 12,288)} = \frac{3,072\,B}{B + 3,072}$$
   Setting $I(B) \ge 295.35$:
   $$3,072\,B \ge 295.35\,(B + 3,072) \implies B \ge \frac{295.35 \times 3,072}{3,072 - 295.35} \approx 326.77 \implies \mathbf{B = 327}$$

2. **Family (ii) intensity as $B$ grows, and KV-cache vs. weight crossover:**
   - **Intensity:** Family (ii)'s arithmetic intensity stays **constant at $\approx 4.035\text{ FLOPs/B}$** regardless of $B$, because each user has an independent $4,096$-token KV cache (no KV weights are shared across users), so both operations and HBM bytes scale linearly with $B$.
   - **KV-cache vs. weight crossover:** One block's BF16 weights total:
     $$W_{\text{block}} = 2 \times (4096\cdot 6144 + 4096\cdot 4096 + 4096\cdot 24576 + 12288\cdot 4096) = 385,875,968\text{ B} \ (\approx 385.88\text{ MB})$$
     One user's $4,096$-token KV cache ($K$ and $V$, width $1,024$, BF16) is:
     $$\text{KV}_{\text{user}} = 2 \times (4,096 \times 1,024 + 4,096 \times 1,024) = 16,777,216\text{ B} \ (\approx 16.78\text{ MB})$$
     Since both are read at $3.35\text{ TB/s}$, KV-cache reads exceed weight reads when $16,777,216\,B > 385,875,968 \implies B > 23.0$, i.e. starting at **$\mathbf{B = 24}$ users** (at $B = 23$ they are exactly equal).

3. **Up projection with 8-bit and 4-bit weights (BF16 activations & arithmetic):**
   - **8-bit weights ($1\text{ B/elem}$):**
     $$I_8(B) = \frac{2 \cdot B \cdot 4,096 \cdot 12,288}{32,768\,B + 50,331,648} = \frac{3,072\,B}{B + 1,536} \ge 295.35 \implies B \ge 163.38 \implies \mathbf{B = 164}$$
   - **4-bit weights ($0.5\text{ B/elem}$):**
     $$I_4(B) = \frac{2 \cdot B \cdot 4,096 \cdot 12,288}{32,768\,B + 25,165,824} = \frac{3,072\,B}{B + 768} \ge 295.35 \implies B \ge 81.69 \implies \mathbf{B = 82}$$

**AI use:** Anthropic Claude / Gemini assisted with verifying arithmetic, generating the Problem 3(a) dual roofline plot (`plot_prob3.py`), and structuring reusable Python audit functions for parts (a)–(d).

---

# Part B. The memory hierarchy on paper (15 points)

Lecture 5 followed one pixel of the dog from HBM to a lane and back. Two of its facts run through Part B. Memory answers in 32-byte sectors, never in single bytes. And a load takes hundreds of ticks to come back, so a kernel keeps the memory busy only if it has enough loads on their way at once.

## Problem 4 (sectors): Sectors, coalescing and banks (8 points)

### (a) (4 points)
For each warp-wide load below, how many 32-byte sectors does the warp touch, how many bytes does memory move, and what fraction of them does the program use? Thread $i$ is lane $i$ of the warp, and every array starts on a 128-byte boundary.
1. `float a[i]`
2. `float a[2*i]`
3. `float a[32*i]`
4. `a[i]`, with $a$ in BF16
5. `float a[i+1]`
6. `uchar4` pixels of the 1,024-wide dog, read by one warp of Lecture 3’s $16 \times 16$ blocks: lanes 0 to 15 read 16 neighbouring pixels of one row, and lanes 16 to 31 the 16 pixels below them. The block’s first column is a multiple of 16.
7. `float A[i][c]`, with $A$ row-major and $8,192 \times 8,192$: one column
8. `uint4 p[i]`: 16 bytes for each thread  
*Deliverable: a table with three numbers for each of the eight loads.*

#### Analysis and Methodology
A GPU memory controller accesses global memory in aligned **32-byte sectors**. For a single warp of 32 threads ($i \in [0, 31]$):
$$\text{Bytes Moved} = (\text{Number of Unique 32-Byte Sectors Touched}) \times 32\text{ bytes}$$
$$\text{Bytes Used} = 32 \times \text{element\_bytes}$$
$$\text{Fraction Used} = \frac{\text{Bytes Used}}{\text{Bytes Moved}}$$

Every array is aligned to a 128-byte boundary (byte offset 0 mod 128). The sector index for any byte address $B$ is $\lfloor B / 32 \rfloor$.

#### Deliverable Table

| # | Access Pattern | Elem | Sectors | Moved | Used | Fraction Used | Notes |
|---|----------------|-----:|--------:|------:|-----:|:-------------:|-------|
| **1** | `float a[i]` | 4 B | **4** | **128 B** | **128 B** | **1.0 (100%)** | Bytes `[0, 127]` span sectors 0–3 (coalesced). |
| **2** | `float a[2*i]` | 4 B | **8** | **256 B** | **128 B** | **0.5 (50%)** | Offsets $8i \in [0, 248]$: 4 threads/sector across 8 sectors. |
| **3** | `float a[32*i]` | 4 B | **32** | **1,024 B** | **128 B** | **0.125 (12.5%)** | Offsets $128i$: 1 thread per sector (stride = 4 sectors). |
| **4** | `a[i]` (BF16) | 2 B | **2** | **64 B** | **64 B** | **1.0 (100%)** | Bytes `[0, 63]` span sectors 0–1 (coalesced). |
| **5** | `float a[i+1]` | 4 B | **5** | **160 B** | **128 B** | **0.8 (80%)** | Bytes `[4, 131]` straddle 5 sectors (0–4). |
| **6** | `uchar4` dog ($16 \times 16$) | 4 B | **4** | **128 B** | **128 B** | **1.0 (100%)** | Lanes 0–15: 64 B on row $y$ (2 sec); 16–31: row $y+1$ (2 sec). |
| **7** | `float A[i][c]` ($8192^2$ col) | 4 B | **32** | **1,024 B** | **128 B** | **0.125 (12.5%)** | 32,768 B stride between threads: 32 distinct sectors. |
| **8** | `uint4 p[i]` | 16 B | **16** | **512 B** | **512 B** | **1.0 (100%)** | Bytes `[0, 511]`: 2 threads (32 B)/sector across 16 sectors. |

```python
# Verification script for Problem 4(a)
def analyze_load(indices, elem_bytes):
    sectors = set()
    for idx in indices:
        start_byte = idx * elem_bytes
        end_byte = start_byte + elem_bytes - 1
        sectors.add(start_byte // 32)
        sectors.add(end_byte // 32)
    num_sectors = len(sectors)
    num_bytes_moved = num_sectors * 32
    num_bytes_used = 32 * elem_bytes
    fraction_used = num_bytes_used / num_bytes_moved
    return num_sectors, num_bytes_moved, fraction_used

# 1. float a[i]
assert analyze_load(range(32), 4) == (4, 128, 1.0)
# 2. float a[2*i]
assert analyze_load([2 * i for i in range(32)], 4) == (8, 256, 0.5)
# 3. float a[32*i]
assert analyze_load([32 * i for i in range(32)], 4) == (32, 1024, 0.125)
# 4. a[i] BF16
assert analyze_load(range(32), 2) == (2, 64, 1.0)
# 5. float a[i+1]
assert analyze_load([i + 1 for i in range(32)], 4) == (5, 160, 0.8)
# 6. uchar4 dog pixels
assert analyze_load(list(range(16)) + [1024 + i for i in range(16)], 4) == (4, 128, 1.0)
# 7. float A[i][c] column
assert analyze_load([i * 8192 for i in range(32)], 4) == (32, 1024, 0.125)
# 8. uint4 p[i]
assert analyze_load(range(32), 16) == (16, 512, 1.0)
```

---

### (b) (4 points)
Shared memory has 32 banks, and the 4-byte word at index $w$ lives in bank $w \bmod 32$. A warp’s read takes as many passes (ticks at the banks) as the largest number of different words it needs from one bank. How many passes does each read take?
1. `float tile[32][32]; thread i reads tile[i][c]`
2. `float tile[32][33]; thread i reads tile[i][c]`
3. `float tile[32][34]; thread i reads tile[i][c]`
4. `float tile[32][32]; thread i reads tile[c][i]`

Lecture 6’s transpose removes its bank conflicts by padding its tile. Explain why one extra column is enough, and why two extra columns would be worse.  
*Deliverable: four numbers and two sentences.*

#### Methodology & Simulation Script
A warp has 32 threads (`tid` $\in [0, 31]$) and shared memory has 32 banks (`bank_id` $\in [0, 31]$). In row-major layout, each 4-byte float lives at flat word index `flat_word_idx = (row * num_cols) + col`, mapping to `bank_id = flat_word_idx % 32`. A bank can only serve one 4-byte word per clock cycle, so the number of passes equals the maximum number of requests queued at any single bank (`max(Counter(bank_requests))`).

```python
from collections import Counter

def count_bank_passes(num_cols, is_reading_column=True, fixed_idx=0, num_banks=32):
    """
    Computes the number of passes (bank conflicts) for a 32-thread warp
    accessing a 2D shared memory tile with pitch/columns `num_cols`.
    """
    bank_requests = []
    for tid in range(32):
        if is_reading_column:
            row, col = tid, fixed_idx       # thread tid reads tile[tid][c]
        else:
            row, col = fixed_idx, tid       # thread tid reads tile[c][tid]
            
        flat_word_idx = (row * num_cols) + col
        bank_id = flat_word_idx % num_banks
        bank_requests.append(bank_id)
        
    bank_counts = Counter(bank_requests)
    return max(bank_counts.values())

assert count_bank_passes(num_cols=32, is_reading_column=True) == 32   # (1) 32 passes
assert count_bank_passes(num_cols=33, is_reading_column=True) == 1    # (2) 1 pass
assert count_bank_passes(num_cols=34, is_reading_column=True) == 2    # (3) 2 passes
assert count_bank_passes(num_cols=32, is_reading_column=False) == 1   # (4) 1 pass
```

#### Deliverable: Four Numbers (Referenced to Code)

1. `float tile[32][32]; thread i reads tile[i][c]`: **32 passes**
   * Simulated by `count_bank_passes(num_cols=32, is_reading_column=True)`.
   * Evaluates `flat_word_idx = tid * 32 + c` $\implies$ `bank_id = (tid * 32 + c) % 32 = c % 32`. All 32 threads map to the exact same bank $c$, fully serializing across **32 passes**.

2. `float tile[32][33]; thread i reads tile[i][c]`: **1 pass**
   * Simulated by `count_bank_passes(num_cols=33, is_reading_column=True)`.
   * Evaluates `flat_word_idx = tid * 33 + c` $\implies$ `bank_id = (tid + c) % 32`. Each thread $0 \dots 31$ receives a distinct bank ID $[0, 31]$, completing with zero conflicts in **1 pass**.

3. `float tile[32][34]; thread i reads tile[i][c]`: **2 passes**
   * Simulated by `count_bank_passes(num_cols=34, is_reading_column=True)`.
   * Evaluates `flat_word_idx = tid * 34 + c` $\implies$ `bank_id = (2 * tid + c) % 32`. Bank assignments advance by 2 and repeat after 16 threads (threads `tid` and `tid + 16` collide), requiring **2 passes**.

4. `float tile[32][32]; thread i reads tile[c][i]`: **1 pass**
   * Simulated by `count_bank_passes(num_cols=32, is_reading_column=False)`.
   * Evaluates `flat_word_idx = c * 32 + tid` $\implies$ `bank_id = (c * 32 + tid) % 32 = tid % 32`. Threads access 32 consecutive banks across row $c$ in parallel, completing in **1 pass**.

#### Deliverable: Tile Padding Explanation (Two Sentences)
One extra column is enough because a stride of 33 shifts each successive row's `bank_id` by $+1$ bank $(\text{bank\_id} \equiv \text{tid} + c \pmod{32})$, and since $\gcd(33, 32) = 1$, all 32 threads in the column read map to 32 distinct banks with zero bank conflicts (1 pass). Two extra columns would be worse because a stride of 34 shifts `bank_id` by $+2$ banks per row $(\text{bank\_id} \equiv 2 \times \text{tid} + c \pmod{32})$, and since $\gcd(34, 32) = 2$, threads cycle through only 16 unique banks, causing a 2-way bank conflict that requires 2 passes.

**AI use:** Anthropic Claude / Gemini assisted with structuring the Python bank conflict model and aligning the written derivations directly with the simulation code.

---

## Problem 5 (inflight): Bytes in flight (7 points)

Lecture 5 ended with a challenge. Its grayscale kernel reads one 4-byte pixel per thread and keeps 2,048 threads on every SM, yet on 64 dogs (50,331,648 pixels) it took $164.7\ \mu\text{s}$: $1.53\text{ TB/s}$, counting 4 bytes read and 1 byte written per pixel, under half of $3.35\text{ TB/s}$. A version that reads 16 bytes (4 pixels) per thread took $84.2\ \mu\text{s}$: $2.99\text{ TB/s}$. Little’s law explains the difference. To sustain a bandwidth $W$ when each request takes a time $T$ to come back, $W \times T$ bytes must be on their way at every moment.

### (a) (2 points)
Take $T = 800$ ticks at 1.98 GHz. How many bytes must be in flight across the whole H100 to reach 3.35 TB/s, and how many on each SM?  
*Deliverable: two numbers with their arithmetic.*

```python
HBM_BW = 3.35e12       # B/s
CLOCK_HZ = 1.98e9      # ticks/s
NUM_SMS = 132
THREADS_PER_SM = 2048

def ticks_to_seconds(ticks, clock_hz=CLOCK_HZ):
    return ticks / clock_hz

def bytes_in_flight(bandwidth_bps, latency_s):
    return bandwidth_bps * latency_s

t_800 = ticks_to_seconds(800)                        # 4.0404e-7 s (404.04 ns)
gpu_bytes_5a = bytes_in_flight(HBM_BW, t_800)        # 1,353,535.35 B
sm_bytes_5a = gpu_bytes_5a / NUM_SMS                 # 10,254.06 B
```

1. **Latency in seconds:**
   $$T = \frac{800\text{ ticks}}{1.98 \times 10^9\text{ ticks/s}} \approx 4.0404 \times 10^{-7}\text{ s} \ (0.40404\ \mu\text{s})$$
2. **Whole H100 bytes in flight:**
   $$\text{Bytes}_{\text{H100}} = W \times T = (3.35 \times 10^{12}\text{ B/s}) \times 4.0404 \times 10^{-7}\text{ s} \approx \mathbf{1,353,535\text{ B}} \ (\approx 1.354\text{ MB})$$
3. **Per-SM bytes in flight ($132$ SMs):**
   $$\text{Bytes}_{\text{SM}} = \frac{1,353,535.35\text{ B}}{132} \approx \mathbf{10,254\text{ B}} \ (\approx 10.25\text{ KB})$$

---

### (b) (2 points)
At most how many bytes can the one-pixel kernel have in flight on an SM, and what read bandwidth does Little’s law then allow with $T = 800$ ticks? Its measured read bandwidth (4 of every 5 bytes) is lower. What latency $T$ does Little’s law imply from the measurement? Give two reasons why it is longer than 800 ticks.  
*Deliverable: three numbers and two reasons.*

```python
sm_max_1px = THREADS_PER_SM * 4                      # 8,192 B/SM
gpu_max_1px = NUM_SMS * sm_max_1px                   # 1,081,344 B
w_read_allowed = gpu_max_1px / t_800                 # 2.676e12 B/s (2.68 TB/s)

w_read_measured = (4 / 5) * 1.53e12                  # 1.224e12 B/s (1.224 TB/s)
t_implied = gpu_max_1px / w_read_measured            # 8.8345e-7 s (0.8835 us)
ticks_implied = t_implied * CLOCK_HZ                 # 1,749.2 ticks
```

1. **Max bytes in flight on an SM (one-pixel kernel):**
   $$2,048\text{ threads/SM} \times 4\text{ B/thread} = \mathbf{8,192\text{ B/SM}} \quad (132 \times 8,192 = 1,081,344\text{ B GPU-wide})$$
2. **Read bandwidth allowed by Little’s law with $T = 800$ ticks ($0.40404\ \mu\text{s}$):**
   $$W_{\text{read, allowed}} = \frac{1,081,344\text{ B}}{4.0404 \times 10^{-7}\text{ s}} \approx \mathbf{2.676\text{ TB/s}} \ (\approx 2.68\text{ TB/s})$$
3. **Implied latency $T$ from the measured read bandwidth:**
   $$W_{\text{read, measured}} = \frac{4}{5} \times 1.53\text{ TB/s} = 1.224\text{ TB/s}$$
   $$T_{\text{implied}} = \frac{1,081,344\text{ B}}{1.224 \times 10^{12}\text{ B/s}} \approx \mathbf{0.8835\ \mu\text{s}} \quad (\approx \mathbf{1,749\text{ ticks}}\text{ at } 1.98\text{ GHz})$$
4. **Two reasons why the implied latency is longer than 800 ticks:**
   - **L2 and HBM contention under full-chip load:** Table 1’s 800 ticks is the *unloaded* ("alone") HBM latency; when all 132 SMs simultaneously issue loads and 1-byte stores, they compete for the same L2 cache and HBM memory controllers, creating queueing delays.
   - **Kernel launch and execution overhead:** The measured $164.7\ \mu\text{s}$ total runtime includes kernel launch overhead (~$2.0\ \mu\text{s}$), address and grayscale arithmetic, register writes, and block-scheduling tail effects, all of which lengthen the effective latency implied by Little’s law.

---

### (c) (2 points)
Only loads are in flight in this sense: a thread does not wait for its stores. With the latency you found in (b), how many bytes of loads must each of the 2,048 threads on an SM have in flight for the kernel to reach 90% of 3.35 TB/s, counting its reads and writes in that 90% as the lecture did? Does the 16-byte kernel’s result agree?  
*Deliverable: one number and one sentence.*

```python
w_tot_90 = 0.90 * HBM_BW                             # 3.015 TB/s total
w_read_90 = (4 / 5) * w_tot_90                       # 2.412 TB/s read
load_bytes_per_thread = bytes_in_flight(w_read_90, t_implied) / (NUM_SMS * THREADS_PER_SM)  # 7.882 B
```

- **Required load bytes in flight per thread:**
  $$W_{\text{read, 90\%}} = \frac{4}{5} \times (0.90 \times 3.35\text{ TB/s}) = 2.412\text{ TB/s}$$
  $$\text{Load bytes/thread} = \frac{2.412 \times 10^{12}\text{ B/s} \times 8.8345 \times 10^{-7}\text{ s}}{132 \times 2,048} \approx \mathbf{7.88\text{ bytes/thread}}$$
- **Agreement with the 16-byte kernel:** Yes, the 16-byte kernel puts $16\text{ B}$ per thread in flight—more than double the $7.88\text{ B}$ threshold—and indeed achieves $2.99\text{ TB/s}$ ($\approx 89.3\%$ of $3.35\text{ TB/s}$, right at the $90\%$ target).

---

### (d) (1 point)
Name two ways, other than wider loads, to put more bytes in flight. Problem 9 measures one of them.  
*Deliverable: two ways, in a sentence each.*

1. **Unrolling multiple independent loads per thread (instruction-level parallelism):** Each thread issues several independent loads into separate registers before consuming their values, keeping multiple requests in flight per thread at once (measured in Problem 9).
2. **Increasing active thread occupancy per SM:** Launching with a block size and register/shared-memory footprint that allows more resident warps per SM (up to the 2,048-thread hardware limit) puts more independent threads' loads in flight simultaneously.

**AI use:** Anthropic Claude / Gemini assisted with structuring the Little's law Python calculations and verifying unit conversions between ticks, microseconds, and TB/s.

---

# Part C. RoPE through the memory hierarchy (15 points)

Qwen3-8B tells each query and key vector where its token sits by rotating it. Split a head vector $x$ of 128 numbers into two halves. For each pair $(x_i, x_{i+64})$ with $i < 64$, at position $p$, with angle $\theta_{p,i} = p \cdot 1,000,000^{-2i/128}$:
$$x'_i = x_i \cos \theta_{p,i} - x_{i+64} \sin \theta_{p,i}, \quad x'_{i+64} = x_{i+64} \cos \theta_{p,i} + x_i \sin \theta_{p,i}$$
The cosines and sines are computed once into tables indexed by position and pair. RoPE runs on $q$ (32 heads) and $k$ (8 heads) in each of the 36 blocks, for every token. It has almost no arithmetic, which is why it is a good way to see the memory hierarchy at work: nearly all of its cost is in moving bytes and launching kernels.

Setup: Prefill of $S = 4,096$ tokens. $q$ has shape $[S, 32, 128]$ and $k$ has shape $[S, 8, 128]$, both in BF16 and stored token by token: all heads of token 0, then all heads of token 1, and so on. The fused kernel reads its angles from two tables, `cos` and `sin`, each of shape $[S, 64]$ in FP32.

## Problem 6 (rope): RoPE on paper (15 points)

### (a) (3 points)
A fused kernel reads $q$ and $k$ once, rotates each pair in registers and writes the results back in place. Count its operations, its bytes ($q$ and $k$ each read once and written once, and both tables read once), its arithmetic intensity and the roof that applies. Predict its time.  
*Deliverable: operations, bytes, intensity, the roof, and a predicted time.*

---

### (b) (3 points)
Hugging Face’s Llama and Qwen3 code writes RoPE as
```python
q * cos + rotate_half(q) * sin # where
rotate_half(x) = cat(-x[..., 64:], x[..., :64])
```
with `cos` and `sin` of shape $[S, 1, 128]$ in BF16. In eager PyTorch every operator is its own kernel, which reads its inputs from HBM and writes its result to HBM. List the kernels this launches for $q$ and the bytes each one moves (the tables come from L2, so leave them out). Do the same for $k$. Predict the total time. How many times more bytes of $q$ and $k$ traffic does it move than the fused kernel of (a), leaving the tables out of both?  
*Deliverable: the kernels with their bytes, a total, a predicted time and the factor.*

---

### (c) (4 points)
Where the tables live.
1. How large are the two tables together at $S = 4,096$, and at $S = 131,072$?
2. The fused kernel can hand out its work in two orders (Figure 4). Token-major: neighbouring threads take the 40 heads of one token, then move to the next token. Head-major: they take one head through all $S$ tokens, then move to the next head. In each order, how many bytes does the kernel read or write ($q$, $k$ and table rows together) between two uses of the same row of the tables?
3. Which level of the hierarchy serves the second use, in each order, at $S = 4,096$ and at $S = 131,072$?
4. Predict the HBM traffic and the time of both orders at $S = 131,072$. Which order would you ship?  
*Deliverable: four short answers with their arithmetic.*

---

### (d) (3 points)
Decode. Now $S = 1$: a single new token.
1. How many bytes does the fused kernel move, and what time does the roofline predict? What did Lecture 3’s empty kernel take, and what really bounds this one?
2. Every generated token of Qwen3-8B runs RoPE in all 36 blocks, and eager PyTorch launches 10 kernels for it in each block. At about 2 µs a launch, how long is that per token, and what share of the 6.7 ms per token that Lecture 1 measured (149 tokens a second)?
3. Name two ways a serving engine removes most of this cost.  
*Deliverable: three short answers.*

---

### (e) (2 points)
The cheapest RoPE.
1. If the kernel of the QKV projection applied RoPE to $q$ and $k$ just before writing them out, how many extra HBM bytes and extra launches would RoPE cost?
2. Instead of reading the tables, a kernel can compute each cosine and sine from $p$ and $i$. Suppose that costs 20 operations per pair. What is the new arithmetic intensity, and does RoPE become compute-bound? Say which roof you compared against, and why that one.  
*Deliverable: two short answers.*

**AI use:** none

---

# Part D. Measure it on an H100 (30 points)

Each problem below is one command (Section 4), and each asks you to set what you measure against what you predicted in Parts A to C. Use the medians that `a1.py` prints and say which run they come from. When you change a `TUNE` setting, say what you changed.

## Problem 7 (ceilings): Your H100’s ceilings, and its L2 (6 points)

`modal run a1.py::ceilings` times `dst.copy_(src)` for buffers from 1 MiB to 4 GiB in two ways. **Warm:** many copies back to back, so the L2 keeps both buffers if they fit. **Cold:** the L2 is flushed before each copy. It also times square BF16 matrix multiplications from 1,024 to 16,384, and a kernel that does nothing but FP32 multiply-adds.

### (a) (3 points)
Plot copy speed against buffer size (`plot.py` draws it).
1. For which buffer sizes does the warm copy beat HBM’s 3.35 TB/s, and how does that range relate to the 50 MB L2?
2. Why do the smallest buffers fall far below 3 TB/s, warm or cold?
3. What fraction of 3.35 TB/s do the largest buffers reach?  
*Deliverable: the figure and three short answers.*

![Problem 7 copy speed against buffer size (Run 1)](figures/p7_copy_run1.png)

*(Figure above uses Run 1, `results/ceilings_run1.json`, `fc-01M7DQD5B6M9W46ASRJYEQ9B8W`.)*

1. **Warm copies beating `3.35 TB/s` and relation to the 50 MiB L2:** Warm copies exceed `3.35 TB/s` at **`12 MiB` (`3.97 TB/s`) and `16 MiB` (`3.73 TB/s`)**. Because `dst.copy_(src)` keeps **both** `src` and `dst` resident in L2 (`2 * buffer_size`), `12–16 MiB` (`24–32 MiB` working set) fits inside the 50 MiB L2, whereas `20 MiB` (`40 MiB`, ~80% of L2) starts spilling back to HBM due to set-associative conflicts, dirty writebacks, and H100's split 25+25 MiB L2 slices.
2. **Why the smallest buffers (`1–4 MiB`) fall far below `3 TB/s`:** Transferring `1–4 MiB` takes under ~1 us at memory speed, so the timing is dominated by a fixed `~4.95 us` per-launch overhead (`warm_us` stays nearly flat at `4.95–4.99 us` across `1–4 MiB`). On top of that, `1–2 MiB` puts too few concurrent thread blocks and bytes in flight across all 132 SMs to hide HBM latency and reach steady state.
3. **Fraction of `3.35 TB/s` reached by the largest buffers (`4096 MiB`):** Cold copy reaches `3.027 TB/s`, which is **`3.0274 / 3.35 = 0.9037`** (**90.4%**) of datasheet HBM3 bandwidth.

---

### (b) (2 points)
Report your measured ceilings: the HBM bandwidth (the cold copy of the largest buffer), the best BF16 matmul and the FP32 kernel, each as a fraction of the datasheet, and your two measured ridges. Why is the $1,024 \times 1,024$ matmul so far below the larger ones? Count its output tiles if each SM works on 128 by 128 outputs at a time, and compare with the 132 SMs.  
*Deliverable: a small table and two sentences.*

| Ceiling / Ridge (Run 1, `fc-01M7DQD5...`) | Measured | Datasheet | Fraction of Datasheet |
| :--- | :---: | :---: | :---: |
| HBM bandwidth (`4 GiB` cold copy) | `3.027 TB/s` | `3.35 TB/s` | `0.904` (**90.4%**) |
| Best BF16 matmul (`8192^3`) | `799.79 TFLOP/s` | `989.43 TFLOP/s` | `0.808` (**80.8%**) |
| FP32 CUDA-core FMA (`fma_peak`) | `62.02 TFLOP/s` | `66.91 TFLOP/s` | `0.927` (**92.7%**) |
| **BF16 Tensor Core ridge** (`799.79 / 3.027`) | **`264.2 FLOP/B`** | `295.4 FLOP/B` | `0.894` |
| **FP32 CUDA Core ridge** (`62.02 / 3.027`) | **`20.49 FLOP/B`** | `19.97 FLOP/B` | `1.026` |

A $1,024 \times 1,024$ output matrix split into $128 \times 128$ tiles has only $(1024 / 128)^2 = 8 \times 8 = 64$ output tiles, so on a 132-SM H100 more than half the SMs (`132 - 64 = 68` SMs) sit completely idle with only a single wave of work. In addition, the `11.0 us` runtime is short enough that kernel launch/epilogue overhead noticeably reduces effective throughput compared to `8192^3` (`4,096` tiles, ~31 waves per SM).

---

### (c) (1 point)
Run ceilings a second time. Which numbers moved, and by how much? To how many significant figures would you trust each one?  
*Deliverable: two sentences.*

Between Run 1 (`fc-01M7DQD5B6M9W46ASRJYEQ9B8W`, [p7_copy_run1.png](figures/p7_copy_run1.png)) and Run 2 (`fc-01M7DQPVQ979462M7NB2Q39ND6`, [p7_copy_run2.png](figures/p7_copy_run2.png)), small warm copies (`1–8 MiB`) jumped by **`+16.7%` to `+29.1%`** (pushing `8 MiB` above `3.35 TB/s` at `3.73 TB/s` and lifting the `12 MiB` L2 peak from `3.97` to `4.22 TB/s`, `+6.3%`), `1024^3` and `16384^3` matmuls moved **`+5.5%`** and **`+6.3%`**, `8192^3` matmul dropped **`-2.1%`** (to `783.07 TFLOP/s`, shifting the Tensor ridge from `264.2` to `258.8 FLOP/B`), `fp32_fma` moved **`+1.0%`** (`62.02` to `62.67 TFLOP/s`), and large cold copies (`1–4 GiB`) barely budged (**`0.0%` to `0.1%`** at `3.00–3.03 TB/s`). Consequently, large cold HBM copies are trustworthy to **~3 significant figures**, mid-sized matmuls and FP32 FMA to **~2 significant figures**, and small microsecond-scale warm copies (`1–8 MiB`) to **~1 significant figure** due to launch-overhead jitter and GPU clock/thermal variation.

**AI use:** Checked Run 1 vs. Run 2 differences and ceiling/ridge arithmetic in Python; formatted tables and explanations.

---

## Problem 8 (batch): Trace the roofline and choose a batch size (8 points)

`modal run a1.py::roofline` times $Y = XW$ in BF16, where $W$ is Qwen3-8B’s up projection ($4,096 \times 12,288$) and $X$ holds $M$ tokens ($M \times 4,096$), for $M = 1, 2, 4, \dots, 8,192$, and for a finer sweep set by `FINE_TOKENS`.

### (a) (3 points)
Write the arithmetic intensity of this matmul as a function of $M$, and complete `arithmetic_intensity()` in `plot.py` with it. Place your points on your measured roofline (`plot.py` draws it once the function returns a number). Which points sit under the slanted roof, which near the flat one, and where does the turn happen?  
*Deliverable: the formula, the figure and two sentences.*

For $Y = XW$ in BF16 ($2$ bytes/element) with $K = 4,096$ and $N = 12,288$, each matmul performs $2MKN$ FLOPs and moves $2(MK + KN + MN)$ bytes when each matrix is read or written once:

$$\mathrm{AI}(M) = \frac{2MKN}{2(MK + KN + MN)} = \frac{M \cdot 4,096 \cdot 12,288}{M \cdot 4,096 + 4,096 \cdot 12,288 + M \cdot 12,288} = \frac{50,331,648\,M}{16,384\,M + 50,331,648} \text{ FLOP/B}$$

![Problem 8 roofline](figures/p8_roofline.png)

On the measured roofline (`fc-01M7E2Y1H79W2FKAEGAV5C5WTV`, measured BF16 ridge `~258.8 FLOP/B` in `plot.py`), **$M = 1$ through $M = 272$** ($\mathrm{AI} = 1.00$ to $249.9\text{ FLOP/B}$) sit under the slanted memory-bound roof, **$M = 288\text{–}512$** sit in the knee/transition region, and **$M = 1,024, 2,048, 4,096, 8,192$** (`743.3–792.6 TFLOP/s`) sit against the flat compute-bound roof. The turn happens right between **$M = 272$ and $M = 288$** ($\mathrm{AI} = 249.9$ to $263.3\text{ FLOP/B}$), where arithmetic intensity crosses the measured BF16 ridge (and around $M = 320\text{–}336$ relative to the `295.4 FLOP/B` datasheet ridge).

---

### (b) (2 points)
Look at the times from $M = 1$ to $M = 256$. What does it cost to put 256 tokens through this layer instead of 1? Explain it with the roofline, and say what it means for a server with many users.  
*Deliverable: one ratio and three sentences.*

- **Latency ratio ($M = 256$ vs. $M = 1$):** `50.11 us / 48.83 us = 1.026x` (**`+2.6%`**).

Running 256 tokens through this layer instead of 1 costs practically **zero extra time** (`1.28 us`, or `+2.6%`). On the roofline, both $M = 1$ ($\mathrm{AI} = 1.00\text{ FLOP/B}$) and $M = 256$ ($\mathrm{AI} = 236.3\text{ FLOP/B}$) sit under the slanted memory-bound roof, so almost the entire `~49–50 us` is spent streaming the `96 MiB` (`100.66 MB`) weight matrix $W$ from HBM while the Tensor Cores have idle capacity to absorb all 256 tokens' math for free. For a serving engine with many concurrent users, batching up to ~256 decode tokens together yields **~256x higher throughput** at essentially the **same per-token latency**, cutting compute cost per token by over two orders of magnitude.

---

### (c) (2 points)
With the fine sweep (change `FINE_TOKENS` if you like), find $M^*$, the smallest batch size whose time is at least 10% above the time at $M = 1$. Compare it with the turn your measured roofline predicts and with Problem 3(d)(i). Is the time always larger for a larger batch? If you find a batch size that runs slower than a larger one, give a reason this can happen and say what a serving engine should do about it.  
*Deliverable: $M^*$, one prediction, and three or four sentences.*

![Problem 8(c) fine sweep of batch sizes](figures/p8_fine.png)

- **$M^* = 288$** (`54.98 us`, which is `+12.6%` above $M = 1$'s `48.83 us` and crosses `1.10 * 48.83 = 53.72 us`; `M = 272` is `50.83 us`, `+4.1%`).
- **Measured roofline prediction:** Solving $\mathrm{AI}(M) = 258.8\text{ FLOP/B}$ (the measured BF16 ridge) predicts the turn at **`M ≈ 283` tokens**.

The measured $M^* = 288$ matches the measured roofline's `~283`-token ridge prediction almost exactly, and occurs slightly earlier than Problem 3(d)(i)'s `~328`-token estimate because the measured Tensor Core ceiling (`~783–800 TFLOP/s`) is ~80% of the `989.4 TFLOP/s` datasheet peak. Runtime is **not** always larger for a larger batch: for example, `M = 416` (`79.58 us`) runs slower than `M = 432` (`67.28 us`) and even slower than `M = 512` (`75.44 us`), and `M = 320` (`64.90 us`) runs slower than `M = 336` (`56.93 us`). This happens because awkward batch dimensions that do not divide cleanly into cuBLAS's tile shapes (e.g., `64` or `128`) suffer tile/wave quantization—leaving partial tiles or an extra wave across the 132 SMs—or trigger a less optimal kernel heuristic. A serving engine should **pad** awkward batch sizes up to the nearest fast tile/bucket size (or snap to profiled CUDA Graph batch buckets) so it never pays higher latency for fewer real tokens.

---

### (d) (1 point)
At $M = 1$, what fraction of the H100’s BF16 datasheet peak does the matmul reach, and what fraction of your measured copy bandwidth? Relate the first to Lecture 1’s 0.23%.  
*Deliverable: two fractions and one sentence.*

- **Fraction of H100 BF16 datasheet peak (`989.43 TFLOP/s`):** `2.061 / 989.43 = 0.00208` (**`0.21%`**).
- **Fraction of measured copy bandwidth (`3.026 TB/s`):** At $M = 1$, moving `100.70 MB` in `48.83 us` achieves `2.062 TB/s`, which is `2.062 / 3.026 = 0.681` (**`68.1%`**) of measured HBM copy bandwidth (`68.1%` vs. Run 1's `3.027 TB/s`).

Both this `0.21%` and Lecture 1's `0.23%` reflect the exact same memory-wall bottleneck at $\mathrm{AI} \approx 1\text{ FLOP/B}$: because each byte loaded from $W$ only supports ~1 multiply-add (`2` FLOPs per 2-byte weight), an H100 with `~3 TB/s` HBM bandwidth and `~989 TFLOP/s` Tensor Cores is capped at `~2–3 TFLOP/s` (`~0.2%` of peak) during single-token decode.

**AI use:** Checked arithmetic intensity ratios and `M*` / ridge predictions in Python; formatted equations and explanations.

---

## Problem 9 (coalesce): Coalescing and bytes in flight, measured (8 points)

`modal run a1.py::memory` runs two experiments.

### (a) (4 points)
**Strided reads.** The kernel copies $2^{24}$ floats: thread $i$ reads `src[i*stride]` and writes `dst[i]`.
1. From your sector counts in Problem 4, predict the useful bandwidth for each stride (8 bytes per float: the read and the write), assuming memory moves bytes at the speed your stride-1 run reached.
2. Plot your prediction against the measurement (`plot.py` draws it once you complete `strided_prediction()`).
3. For which strides does the measurement beat your prediction, and for which does it fall below it? Give a cause for each; Problem 5 and Lecture 5’s film on memory rows will help.  
*Deliverable: the figure, and a cause for each side of the prediction.*

![Problem 9(a) strided reads](figures/p9_strided.png)

| `stride` | `time (us)` | `useful TB/s` | `pred TB/s` | `moved B/float` | `total TB/s` (useful + wasted) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `62.9` | `2.14` | `2.14` | `8` | `2.14` |
| `2` | `81.0` | `1.66` | `1.42` | `12` | `2.49` |
| `4` | `117.7` | `1.14` | `0.85` | `20` | `2.85` |
| `8` | `205.8` | `0.65` | `0.47` | `36` | `2.93` |
| `16` | `384.5` | `0.35` | `0.47` | `36` | `1.57` |
| `32` | `583.2` | `0.23` | `0.47` | `36` | `1.04` |

- **Prediction (`strided_prediction` in `plot.py`):** Each float has `8` useful bytes (`4 B` read + `4 B` written), while memory moves `4 + min(32, 4 * stride)` bytes (`8, 12, 20, 36, 36, 36 B/float`). Scaling the `stride = 1` speed (`2.14 TB/s`) by `8 / moved` predicts **`2.14, 1.42, 0.85, 0.47, 0.47, 0.47 TB/s`**.
- **Beats prediction (`stride = 2, 4, 8`):** `stride = 1` (`2.14 TB/s`) does not put enough bytes in flight to saturate HBM (Problem 5). Strides `2, 4, 8` pull 2x–8x more bytes per load while staying within nearby L2 lines and open DRAM rows, lifting total HBM bandwidth to `2.49–2.93 TB/s` and raising useful TB/s above the prediction.
- **Falls below prediction (`stride = 16, 32`):** At `64 B` and `128 B` between neighboring reads (`2–4 KB` per warp), warps lose spatial locality and trigger **DRAM row-buffer misses** (having to open new HBM rows) plus L2/TLB misses, dropping total HBM bandwidth to `1.57` and `1.04 TB/s`.

---

### (b) (4 points)
**Bytes in flight.** The run times Lecture 5’s grayscale on 64 dogs with `VEC` pixels per load and `ILP` independent loads per thread, for four block sizes.
1. Which configuration is fastest, and how close does it come to your copy bandwidth from Problem 7?
2. Plot TB/s against the bytes each thread loads at once ($4 \times \text{VEC} \times \text{ILP}$) and explain the shape with Problem 5. Does it matter whether the bytes come from wider loads or from more loads?
3. From your $\text{VEC} = 1, \text{ILP} = 1$ result with 256 threads a block, what loaded latency does Little’s law imply on your GPU, in nanoseconds and in ticks?
4. With 4 bytes a thread the block size changes the speed, and with 16 or more it hardly does. Why?  
*Deliverable: the figure and four short answers.*

![Problem 9(b) grayscale bytes in flight](figures/p9_gray.png)

1. **Fastest configuration & comparison to Problem 7:** **`VEC = 4, ILP = 1, block = 128`** (`91.2 us`, **`2.76 TB/s`**, tied with `VEC = 2, ILP = 2, block = 128` at `91.3 us` / `2.76 TB/s`), which reaches **`2.76 / 3.027 = 91.2%`** of Problem 7's measured HBM copy bandwidth (`91.2%` vs. Run 2's `3.026 TB/s`).
2. **Shape & `VEC` vs. `ILP`:** Bandwidth rises steeply from `1.04–1.68 TB/s` (`4 B/thread`) to `2.02–2.45 TB/s` (`8 B/thread`) and plateaus at **`~2.72–2.76 TB/s`** from **`16 B/thread`** (`VEC * ILP = 4`) onward because Problem 5's Little's Law threshold (`~8–16 B/thread` at full SM occupancy) is crossed and HBM bandwidth is saturated. At fixed `bytes/thread`, wider loads (`VEC`) and more independent loads (`ILP`) give nearly identical speed (`2.45` vs. `2.39 TB/s` at `8 B`; `2.76`, `2.76`, `2.72 TB/s` at `16 B`), showing that total bytes in flight per thread is what matters.
3. **Little's Law loaded latency (`VEC = 1, ILP = 1, block = 256` -> `1.675 TB/s`):** With `2,048` threads/SM × `4 B/thread` = `8,192 B/SM` in flight and per-SM bandwidth `1.6752 TB/s / 132 = 12.69 GB/s`, Little's Law gives a loaded latency of `8,192 B / 12.69 GB/s =` **`645.5 ns`**, or **`1,278 ticks`** at `1,980 MHz`.
4. **Why block size matters at `4 B/thread` but not at `>= 16 B/thread`:** At `4 B/thread`, HBM is not full yet (`1.04–1.68 TB/s`), so block-scheduling efficiency shows up directly (`128` launches twice as many small 4-warp blocks and pays extra dispatch overhead; `256` hits the `1.68 TB/s` sweet spot; `512–1024` drop to `1.58–1.44 TB/s` because an SM holds only 2–4 large blocks and waits longer between refills). At `>= 16 B/thread`, every block size puts `>= 32 KB/SM` in flight and saturates HBM (`~2.72–2.76 TB/s`), hiding those scheduling differences behind the memory wall.

**AI use:** Checked `strided_prediction` scaling and Little's law latency arithmetic in Python; formatted table and explanations.

---

## Problem 10 (rope_measured): RoPE, measured (8 points)

`modal run a1.py::rope` applies RoPE to Qwen3-8B’s $q$ and $k$ for $S$ from 1 to 131,072 tokens in four ways: a plain copy of the same bytes (a speed limit, not RoPE), eager PyTorch as Hugging Face writes it, `torch.compile` of the same function, and a fused CUDA kernel. It also times the CUDA kernel in both orders of Problem 6(c) with 1 to 8 pairs per thread, and calls each version back to back at small $S$ to show what a program pays per call.

### (a) (3 points)
At $S = 4,096$, compute each version’s achieved bandwidth twice: with the minimum bytes from Problem 6(a), and with the bytes that version really moves (Problem 6(b) for eager; take the minimum for `torch.compile` and the CUDA kernel). Compare each with the copy. Where did your Problem 6 predictions hold, and where not?  
*Deliverable: a table and three sentences.*

---

### (b) (2 points)
Plot time against $S$ for the four versions (`plot.py`). Below which $S$ does the time stop falling, and what sets that floor? Now read the back-to-back table at $S = 1, 16$ and $128$: what does a program pay per call for each version, and how much of that is the GPU’s own work? Compare with Problem 6(d).  
*Deliverable: the figure and three sentences.*

---

### (c) (2 points)
**The order test.** Explain the token-major and head-major times at $S = 4,096$ and $S = 131,072$ with your answer to Problem 6(c). Which number of pairs per thread is fastest, and why (Problem 5)?  
*Deliverable: two short explanations.*

---

### (d) (1 point)
A teammate says: “RoPE is less than 0.01% of Qwen3-8B’s operations, so it cannot matter.” Reply in at most three sentences, using your measurements: when are they right, and when are they wrong?  
*Deliverable: three sentences.*

**AI use:** none

---

# Part E. Explain the gap (10 points)

## Problem 11 (gap): One gap, one experiment (10 points)

Pick the largest disagreement between a prediction you made in Parts A to C and a measurement you took in Part D, judged by the ratio, not the difference. Write it up in at most one page:
1. The prediction, with its arithmetic;
2. The measurement, and how it was taken;
3. At least two hypotheses that could explain the gap;
4. One experiment of your own that tells them apart: change a `TUNE` setting, a size or a few lines of `a1.py`, run it, and report the result;
5. Your conclusion, and how sure you are of it.

We grade the reasoning, not the size of the gap: 2 points for stating the prediction and the measurement clearly, 2 for specific hypotheses that an experiment could tell apart, 4 for the experiment (does it separate the hypotheses, is it measured properly, is its result reported as it came out), and 2 for a conclusion that claims no more than the evidence shows. A careful test that rules out your favourite hypothesis earns more than a confident story with no test.  
*Deliverable: one page, with the extra run’s printout in your appendix.*

1. **Prediction (Problem 4a + Problem 9a):** In `strided_copy`, each thread reads `src[i * stride]` (`4 B`) and writes `dst[i]` (`4 B`, coalesced), for `8` useful bytes/float. At `stride = 32` (`128 B` between neighboring reads), each `32`-thread warp touches `32` distinct `32 B` read sectors (`32 B/float`) plus `4` write sectors (`4 B/float`), moving `36` bytes/float—the exact same sector count as `stride = 8`. Scaling the `stride = 1` speed (`2.14 TB/s`) by `8 / 36` predicts **`2.14 * 8 / 36 = 0.47 TB/s`** useful bandwidth.
2. **Measurement (`memory.json`, `fc-01M7ER3HA8GJ3FBJZMVM1XJ011`):** Timing `16,777,216` floats (`583.2 us`, median of 30 L2-flushed runs via CUDA events) gave **`0.23 TB/s`** useful bandwidth (`1.04 TB/s` total HBM traffic). That is a **`0.47 / 0.23 = 2.04x` gap** below the sector model (and `2.83x` slower than `stride = 8` at `205.8 us` / `0.65 TB/s`).
3. **Two competing hypotheses:**
   - **H1 (Off-chip HBM DRAM row-buffer misses):** At `stride = 8`, a warp spans `1 KB` and streams inside open HBM DRAM rows (`2.93 TB/s` total); at `stride = 32`, a warp spans `4 KB`, crossing DRAM row boundaries and paying precharge/activate penalties off-chip.
   - **H2 (On-chip SM / L2 tag / warp-scheduling serialization):** Issuing 32 scattered `128 B`-aligned loads per warp stalls SM load/store queues or L2 cache-tag lookups regardless of whether the data comes from L2 or HBM.
4. **Experiment (`modal run a1.py::gap`, `fc-01M7EZ2NVB7T3XQ23WQB85GYPG`):** Added `gap_gpu()` in `a1.py` with two tests:
   - *Part A (HBM cold sweep, `n = 4,194,304` floats, `stride = 1..128`):* Checks whether bandwidth keeps falling past `stride = 32` as warp spans reach `8–16 KB`: `stride = 8`: `60.8 us` (`0.55` useful / `2.48` total TB/s), `stride = 16`: `105.5 us` (`0.32 / 1.43 TB/s`), `stride = 32`: `155.4 us` (`0.22 / 0.97 TB/s`), `stride = 64`: `166.5 us` (`0.20 / 0.91 TB/s`), `stride = 128`: `169.3 us` (`0.20 / 0.89 TB/s`).
   - *Part B (L2-fit A/B control test, `n = 262,144` floats, `src + dst <= 33 MiB < 50 MiB` L2):* Keeps the kernel, blocks, and buffers identical while turning HBM off and on for `stride = 8` vs. `stride = 32`:
     - **Warm (`burst_us`, stays in L2, bypasses HBM):** `stride = 8` took **`7.00 us`** (`0.30 TB/s`); `stride = 32` took **`6.84 us`** (`0.31 TB/s`).
     - **Cold (`time_us`, L2 flushed, forced to HBM):** `stride = 8` took **`9.89 us`** (`0.21 TB/s`); `stride = 32` took **`18.50 us`** (`0.11 TB/s`, **`1.87x` slower**).
5. **Conclusion:** When both buffers stay warm in L2, `stride = 32` (`6.84 us`) is just as fast as `stride = 8` (`7.00 us`), **ruling out H2** (on-chip SM/L2 tag serialization). Flushing L2 on the exact same `33 MiB` buffers immediately reproduces a `1.87x` slowdown (`9.89 -> 18.50 us`), and in HBM the drop largely plateaus once warps span `>= 4 KB` (`stride = 32..128` at `0.97..0.89 TB/s` total). I am confident the `2.04x` gap is an off-chip HBM memory-controller penalty (consistent with DRAM row-buffer misses and TLB/page spread), though this test alone does not separate DRAM row misses from TLB misses.

**AI use:** Helped with coding the `gap_gpu` function.

---

# Bonus (up to 10 points)

## Bonus B1 (second_gpu): A second GPU (up to 5 points)
Set `GPU = "L4"` (or `"A100-80GB"`) near the top of `a1.py` and run `ceilings` and `roofline` again; `a1.py` saves those runs next to your H100 results (for example `results/ceilings_L4.json`), so nothing is overwritten. An L4 costs far less an hour than an H100; check Modal’s pricing page first. Draw both measured rooflines on one figure yourself (`fig_roofline` in `plot.py` is a starting point). Where did the ridge move, and what does that mean for which kernels are memory-bound on each GPU? Use the GPU’s own datasheet numbers, and say where you found them.  
*Deliverable: one figure and a short paragraph.*

---

## Bonus B2 (profile): Check one prediction with a profiler (up to 5 points)
Check one prediction from Parts B or C against a profiler’s count. For example, count the kernels that eager and compiled RoPE launch with `torch.profiler` and compare with Problem 6(b); or, if you can run Nsight Compute as in Lecture 6, compare the sectors per request of one stride in Problem 9(a) with your Problem 4 count. Show the command, the counter’s value and your prediction.  
*Deliverable: the command, the profiler’s output and two sentences.*

---

# Appendix: Modal Run Summaries

### Run 1: `modal run a1.py::ceilings` (Run 1)
- **App ID:** `ap-sxB3CMSTJO0Rk42EdyHbWl`
- **Run ID:** `fc-01M7DQD5B6M9W46ASRJYEQ9B8W`
- **Timestamp:** `2026-11-14 19:09:11 UTC`

```text
NVIDIA H100 80GB HBM3 (132 SMs, L2 50 MiB, max SM clock 1980 MHz, driver 610.57.04)
app ap-sxB3CMSTJO0Rk42EdyHbWl, run fc-01M7DQD5B6M9W46ASRJYEQ9B8W, 2026-11-14 19:09:11 UTC

copy: dst.copy_(src), counting the bytes read and the bytes written
  warm: copies back to back, so the L2 keeps both buffers if they fit; cold: L2 flushed before each copy
      buffer   warm TB/s   cold TB/s
       1 MiB        0.42        0.31
       2 MiB        0.85        0.56
       4 MiB        1.68        0.94
       8 MiB        3.20        1.41
      12 MiB        3.97        1.69
      16 MiB        3.73        1.88
      20 MiB        3.04        2.04
      24 MiB        2.72        2.16
      32 MiB        2.56        2.32
      48 MiB        2.65        2.54
      64 MiB        2.69        2.62
     128 MiB        2.84        2.82
     256 MiB        2.94        2.93
     512 MiB        2.96        2.95
       1 GiB        3.00        3.00
       2 GiB        3.02        3.02
       4 GiB        3.03        3.03
matmul: torch.matmul in bf16 (tensor cores)
    1024 x 1024 x 1024         11.0 us     195.1 TFLOP/s
    2048 x 2048 x 2048         29.7 us     578.2 TFLOP/s
    4096 x 4096 x 4096        178.4 us     770.6 TFLOP/s
    8192 x 8192 x 8192       1374.8 us     799.8 TFLOP/s
   16384 x 16384 x 16384      12441.6 us     707.0 TFLOP/s
fp32 multiply-adds (CUDA cores): 62.0 TFLOP/s
```

### Run 2: `modal run a1.py::ceilings` (Run 2)
- **App ID:** `ap-jW6FvKQo0W4MTcOIeJJnwS`
- **Run ID:** `fc-01M7DQPVQ979462M7NB2Q39ND6`
- **Timestamp:** `2026-11-14 19:14:27 UTC`

```text
NVIDIA H100 80GB HBM3 (132 SMs, L2 50 MiB, max SM clock 1980 MHz, driver 610.57.04)
app ap-jW6FvKQo0W4MTcOIeJJnwS, run fc-01M7DQPVQ979462M7NB2Q39ND6, 2026-11-14 19:14:27 UTC

copy: dst.copy_(src), counting the bytes read and the bytes written
  warm: copies back to back, so the L2 keeps both buffers if they fit; cold: L2 flushed before each copy
      buffer   warm TB/s   cold TB/s
       1 MiB        0.53        0.33
       2 MiB        1.09        0.58
       4 MiB        2.10        0.98
       8 MiB        3.73        1.46
      12 MiB        4.22        1.73
      16 MiB        3.93        1.92
      20 MiB        3.09        2.07
      24 MiB        2.79        2.19
      32 MiB        2.61        2.35
      48 MiB        2.71        2.56
      64 MiB        2.77        2.63
     128 MiB        2.89        2.83
     256 MiB        2.98        2.93
     512 MiB        2.98        2.96
       1 GiB        3.01        3.00
       2 GiB        3.02        3.02
       4 GiB        3.03        3.03
matmul: torch.matmul in bf16 (tensor cores)
    1024 x 1024 x 1024         10.4 us     205.9 TFLOP/s
    2048 x 2048 x 2048         29.6 us     581.3 TFLOP/s
    4096 x 4096 x 4096        179.3 us     766.7 TFLOP/s
    8192 x 8192 x 8192       1404.1 us     783.1 TFLOP/s
   16384 x 16384 x 16384      11701.4 us     751.7 TFLOP/s
fp32 multiply-adds (CUDA cores): 62.7 TFLOP/s
```


### Problem 8 (`roofline`)
- **App ID:** `ap-JCnPVSrtzVDz9UhjHcXFNR`
- **Run ID:** `fc-01M7E2Y1H79W2FKAEGAV5C5WTV`
- **Saved JSON:** `results/roofline.json`

```text
NVIDIA H100 80GB HBM3 (132 SMs, L2 50 MiB, max SM clock 1980 MHz, driver 610.57.04)
app ap-JCnPVSrtzVDz9UhjHcXFNR, run fc-01M7E2Y1H79W2FKAEGAV5C5WTV, 2026-11-14 22:30:38 UTC

Y = X @ W with W of 4096 x 12288 in bf16, X of M x 4096
      M    time (us)    TFLOP/s
      1        48.83        2.1
      2        48.16        4.2
      4        48.50        8.3
      8        48.29       16.7
     16        47.90       33.6
     32        48.94       65.8
     64        47.60      135.3
    128        48.85      263.8
    256        50.11      514.2
    272        50.83      538.6
    288        54.98      527.3
    304        55.70      549.4
    320        64.90      496.4
    336        56.93      594.1
    352        65.68      539.5
    368        68.37      541.8
    384        66.88      578.0
    400        61.66      653.0
    416        79.58      526.2
    432        67.28      646.4
    448        74.27      607.2
    464        74.45      627.4
    480        74.82      645.8
    496        75.25      663.5
    512        75.44      683.2
   1024       138.67      743.3
   2048       263.78      781.6
   4096       520.19      792.6
   8192      1044.80      789.3
```


### Problem 9 (`memory`)
- **App ID:** `ap-mn1AsShg6x3jzUZGmdWzte`
- **Run ID:** `fc-01M7ER3HA8GJ3FBJZMVM1XJ011`
- **Saved JSON:** `results/memory.json`

```text
NVIDIA H100 80GB HBM3 (132 SMs, L2 50 MiB, max SM clock 1980 MHz, driver 610.57.04)
app ap-mn1AsShg6x3jzUZGmdWzte, run fc-01M7ER3HA8GJ3FBJZMVM1XJ011, 2026-11-15 04:40:37 UTC

strided copy of 16,777,216 floats: dst[i] = src[i * stride]
  stride   time (us)   useful TB/s   total TB/s
       1        62.9          2.14         2.14
       2        81.0          1.66         2.49
       4       117.7          1.14         2.85
       8       205.8          0.65         2.93
      16       384.5          0.35         1.57
      32       583.2          0.23         1.04
grayscale of 50,331,648 pixels (64 dogs): 4 bytes in, 1 byte out per pixel
  VEC ILP block  bytes/thread   time (us)    TB/s
    1   1   128             4       241.8    1.04
    1   1   256             4       150.2    1.68
    1   1   512             4       159.9    1.57
    1   1  1024             4       175.2    1.44
    1   2   128             8       124.8    2.02
    1   2   256             8       105.4    2.39
    1   2   512             8       109.1    2.31
    1   2  1024             8       115.5    2.18
    1   4   128            16        92.4    2.72
    1   4   256            16        92.5    2.72
    1   4   512            16        92.9    2.71
    1   4  1024            16        94.6    2.66
    2   1   128             8       124.7    2.02
    2   1   256             8       102.8    2.45
    2   1   512             8       107.6    2.34
    2   1  1024             8       115.1    2.19
    2   2   128            16        91.3    2.76
    2   2   256            16        91.6    2.75
    2   2   512            16        92.2    2.73
    2   2  1024            16        94.8    2.66
    2   4   128            32        91.9    2.74
    2   4   256            32        92.0    2.74
    2   4   512            32        91.9    2.74
    2   4  1024            32        92.0    2.74
    4   1   128            16        91.2    2.76
    4   1   256            16        91.4    2.75
    4   1   512            16        93.8    2.68
    4   1  1024            16        95.7    2.63
    4   2   128            32        91.5    2.75
    4   2   256            32        91.6    2.75
    4   2   512            32        91.6    2.75
    4   2  1024            32        91.5    2.75
    4   4   128            64        91.8    2.74
    4   4   256            64        91.7    2.74
    4   4   512            64        91.9    2.74
    4   4  1024            64        92.0    2.73
```


### Problem 11 (`gap`)
- **App ID:** `ap-XTxOrCjoLmfI2662oxHWRj`
- **Run ID:** `fc-01M7EZ2NVB7T3XQ23WQB85GYPG`
- **Saved JSON:** `results/gap.json`

```text
NVIDIA H100 80GB HBM3 (132 SMs, L2 50 MiB, max SM clock 1980 MHz, driver 610.57.04)
app ap-XTxOrCjoLmfI2662oxHWRj, run fc-01M7EZ2NVB7T3XQ23WQB85GYPG, 2026-11-15 06:42:29 UTC

HBM cold sweep (n = 4,194,304 floats):
  stride   time (us)   useful TB/s   total TB/s
       1        20.1          1.67         1.67
       8        60.8          0.55         2.48
      16       105.5          0.32         1.43
      32       155.4          0.22         0.97
      64       166.5          0.20         0.91
     128       169.3          0.20         0.89
L2-fit comparison (n = 262,144 floats; src+dst <= 33 MiB < 50 MiB L2):
  stride  8: warm   7.00 us (0.30 TB/s) | cold   9.89 us (0.21 TB/s)
  stride 32: warm   6.84 us (0.31 TB/s) | cold  18.50 us (0.11 TB/s)
```

