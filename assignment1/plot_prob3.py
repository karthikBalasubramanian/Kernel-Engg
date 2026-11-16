"""Compute Problem 3(a) tables and plot the 8 dots on the H100 dual roofline."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
FIGURES.mkdir(exist_ok=True)

# Hardware specs (H100 SXM from Table 1 & Problem 1)
bw = 3.35                 # TB/s = 3.35e12 B/s
peak_cuda = 66.91         # TFLOP/s = 66.91e12 FLOP/s
ridge_cuda = peak_cuda / bw       # ~19.97 FLOPs/byte
peak_tensor = 989.43      # TFLOP/s = 989.43e12 FLOP/s
ridge_tensor = peak_tensor / bw   # ~295.35 FLOPs/byte

# Qwen3-8B block dimensions (Table 2)
d = 4096
n_q_heads = 32
n_kv_heads = 8
head_dim = 128
d_kv = n_kv_heads * head_dim      # 1024
d_mlp = 12288

def matmul_ops(M, K, N):
    return 2 * M * K * N

def matmul_bytes(M, K, N):
    return 2 * (M * K + K * N + M * N)

def compute_phase(phase_name, S, kv_len, causal):
    # Family (i): Attention projections (fused QKV + O)
    ops_1 = matmul_ops(S, d, d + 2 * d_kv) + matmul_ops(S, d, d)
    bytes_1 = matmul_bytes(S, d, d + 2 * d_kv) + matmul_bytes(S, d, d)

    # Family (ii): Attention itself (QK^T, softmax=5, PV), FlashAttention (scores stay in SRAM)
    pairs_per_head = (S * S) // 2 if causal else (S * kv_len)
    ops_per_pair = 2 * head_dim + 5 + 2 * head_dim  # 517
    ops_2 = n_q_heads * pairs_per_head * ops_per_pair
    bytes_2 = 2 * (S * d + kv_len * d_kv + kv_len * d_kv + S * d)

    # Family (iii): MLP (fused gate+up + down)
    ops_3 = matmul_ops(S, d, 2 * d_mlp) + matmul_ops(S, d_mlp, d)
    bytes_3 = matmul_bytes(S, d, 2 * d_mlp) + matmul_bytes(S, d_mlp, d)

    # Family (iv): Elementwise & norms (2x RMSNorm, QK-norm, RoPE, SiLU*up, 2x residual add)
    ops_4_per_tok = (
        2 * d * 4 +            # 2 RMSNorms (4 ops/elem)
        (d + d_kv) * 4 +       # QK-norm on q and k (4 ops/elem)
        (d + d_kv) * 3 +       # RoPE on q and k (3 ops/elem)
        d_mlp * 5 +            # SiLU(gate) * up (5 ops/elem)
        2 * d * 1              # 2 residual adds (1 op/elem)
    )
    bytes_4_per_tok = 2 * (
        2 * (d + d) +          # 2 RMSNorms: read d, write d
        2 * (d + d_kv) +       # QK-norm: read q,k, write q,k
        2 * (d + d_kv) +       # RoPE: read q,k, write q,k
        (2 * d_mlp + d_mlp) +  # SiLU(gate)*up: read gate, up, write out
        2 * (2 * d + d)        # 2 residual adds: read 2 inputs, write 1 output
    )
    ops_4 = S * ops_4_per_tok
    bytes_4 = S * bytes_4_per_tok

    rows = [
        ("(i) Attn proj (QKV+O)", ops_1, bytes_1, "tensor"),
        ("(ii) Attention (Flash)", ops_2, bytes_2, "tensor"),
        ("(iii) MLP (gate+up+down)", ops_3, bytes_3, "tensor"),
        ("(iv) Elementwise & norms", ops_4, bytes_4, "cuda"),
    ]

    print(f"\n=== {phase_name} (S={S}, kv_len={kv_len}, causal={causal}) ===")
    total_ops = 0
    total_bytes = 0
    total_time_us = 0.0
    results = []
    for name, ops, byt, roof in rows:
        ai = ops / byt
        peak = peak_tensor if roof == "tensor" else peak_cuda
        ridge = ridge_tensor if roof == "tensor" else ridge_cuda
        bound = "Compute" if ai >= ridge else "Memory"
        t_mem_us = (byt / (bw * 1e12)) * 1e6
        t_cmp_us = (ops / (peak * 1e12)) * 1e6
        t_us = max(t_mem_us, t_cmp_us)
        perf_tflops = min(ai * bw, peak)
        total_ops += ops
        total_bytes += byt
        total_time_us += t_us
        results.append((name, ops, byt, ai, roof, bound, t_us, perf_tflops))
        print(f"{name:26s} | ops={ops:15,d} | bytes={byt:12,d} | AI={ai:8.3f} | {bound:7s} ({roof}) | t={t_us:8.3f} us | perf={perf_tflops:7.3f} TF/s")
    print(f"{'TOTAL':26s} | ops={total_ops:15,d} | bytes={total_bytes:12,d} | t={total_time_us:8.3f} us")
    return results

decode_res = compute_phase("Decode", S=1, kv_len=4096, causal=False)
prefill_res = compute_phase("Prefill", S=2048, kv_len=2048, causal=True)

# --- Plot Dual Roofline with 8 Dots ---
I = np.logspace(-1.2, 4, 1000)
roof_cuda = np.minimum(I * bw, peak_cuda)
roof_tensor = np.minimum(I * bw, peak_tensor)

fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=200)

# Plot roofs
ax.plot(I, roof_tensor, color="#1f77b4", lw=2.3, label=f"Tensor Cores (BF16): Peak {peak_tensor:.2f} TFLOP/s, Ridge {ridge_tensor:.2f}")
ax.plot(I, roof_cuda, color="#ff7f0e", lw=2.3, ls="--", label=f"CUDA Cores (FP32): Peak {peak_cuda:.2f} TFLOP/s, Ridge {ridge_cuda:.2f}")

# Ridge vertical lines
ax.axvline(ridge_cuda, color="#ff7f0e", ls=":", alpha=0.65, lw=1.2)
ax.axvline(ridge_tensor, color="#1f77b4", ls=":", alpha=0.65, lw=1.2)

# Memory Wall & Compute Wall annotations
ax.text(
    4.5, 4.5 * bw * 1.55,
    "Memory Wall\n(Slope = 3.35 TB/s HBM3)",
    fontsize=8.5, fontweight="bold", color="#333333", rotation=36,
    ha="center", va="bottom"
)
ax.text(
    2200, peak_tensor * 1.18,
    "Tensor Compute Wall (989.43 TFLOP/s)",
    fontsize=8.5, fontweight="bold", color="#1f77b4", ha="center"
)
ax.text(
    2200, peak_cuda * 1.18,
    "CUDA Compute Wall (66.91 TFLOP/s)",
    fontsize=8.5, fontweight="bold", color="#ff7f0e", ha="center"
)

# Ridge X-axis callouts (placed above the legend)
ax.annotate(
    f"CUDA Ridge\n{ridge_cuda:.2f} FLOPs/B",
    xy=(ridge_cuda, 0.14),
    xytext=(ridge_cuda * 0.25, 0.28),
    fontsize=8, fontweight="bold", color="#ff7f0e",
    bbox=dict(boxstyle="round,pad=0.2", facecolor="#fff2e6", edgecolor="#ff7f0e", lw=1),
    arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=1.2)
)
ax.annotate(
    f"Tensor Ridge\n{ridge_tensor:.2f} FLOPs/B",
    xy=(ridge_tensor, 0.45),
    xytext=(ridge_tensor * 0.30, 0.65),
    fontsize=8, fontweight="bold", color="#1f77b4",
    bbox=dict(boxstyle="round,pad=0.2", facecolor="#e8f4fc", edgecolor="#1f77b4", lw=1),
    arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.2)
)

# Plot 8 dots: (label, ai, perf, marker, size, color, xytext_mul)
dots = [
    # Decode (squares, larger so overlapping circles remain visible inside)
    (f"Decode (iv) Elem/Norms\n({decode_res[3][3]:.2f} FLOPs/B)", decode_res[3][3], decode_res[3][7], "s", 115, "#d62728", (0.16, 2.3)),
    (f"Decode (i) QKV+O\n({decode_res[0][3]:.2f} FLOPs/B)", decode_res[0][3], decode_res[0][7], "s", 115, "#8c564b", (0.18, 0.24)),
    (f"Decode (iii) MLP\n({decode_res[2][3]:.2f} FLOPs/B)", decode_res[2][3], decode_res[2][7], "s", 65, "#9467bd", (1.9, 0.28)),
    (f"Decode (ii) Attention\n({decode_res[1][3]:.2f} FLOPs/B)", decode_res[1][3], decode_res[1][7], "s", 95, "#e377c2", (1.45, 0.34)),
    # Prefill (circles)
    (f"Prefill (iv) Elem/Norms\n({prefill_res[3][3]:.2f} FLOPs/B)", prefill_res[3][3], prefill_res[3][7], "o", 60, "#2ca02c", (2.1, 1.35)),
    (f"Prefill (ii) Attention\n({prefill_res[1][3]:.1f} FLOPs/B)", prefill_res[1][3], prefill_res[1][7], "o", 85, "#17becf", (0.18, 0.35)),
    (f"Prefill (i) QKV+O\n({prefill_res[0][3]:,.1f} FLOPs/B)", prefill_res[0][3], prefill_res[0][7], "o", 85, "#1f77b4", (0.55, 0.14)),
    (f"Prefill (iii) MLP\n({prefill_res[2][3]:,.1f} FLOPs/B)", prefill_res[2][3], prefill_res[2][7], "o", 85, "#0b3c5d", (1.6, 0.25)),
]

for label, ai, perf, marker, size, color, (x_mul, y_mul) in dots:
    ax.scatter([ai], [perf], marker=marker, color=color, s=size, zorder=6, edgecolor="black", linewidth=0.9)
    ax.annotate(
        label,
        xy=(ai, perf),
        xytext=(ai * x_mul, perf * y_mul),
        fontsize=7.5, fontweight="bold", color=color,
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor=color, alpha=0.88, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=color, lw=1.0, shrinkB=4)
    )

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.08, 10000)
ax.set_ylim(0.08, 2500)

ax.set_xlabel("Arithmetic Intensity (FLOPs / byte)", fontsize=10, fontweight="bold")
ax.set_ylabel("Attainable Performance (TFLOP/s)", fontsize=10, fontweight="bold")
ax.set_title("Problem 3(a): Qwen3-8B One-Block Audit on H100 SXM Dual Roofline (Decode vs Prefill)", fontsize=11, fontweight="bold")

ax.grid(True, which="both", ls="-", alpha=0.2)
ax.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

fig.tight_layout()
out_path = FIGURES / "fig_prob3_roofline.png"
fig.savefig(out_path)
plt.close(fig)
print(f"\nSaved: {out_path}")
