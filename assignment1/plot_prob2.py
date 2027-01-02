"""Plot the five arithmetic operations on the H100 dual roofline for Problem 2(b)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
FIGURES.mkdir(exist_ok=True)

# Hardware specs (H100 SXM from Table 1)
bw = 3.35  # TB/s
peak_cuda = 66.91  # TFLOP/s
ridge_cuda = peak_cuda / bw  # ~19.97 FLOPs/byte

peak_tensor = 989.43  # TFLOP/s
ridge_tensor = peak_tensor / bw  # ~295.35 FLOPs/byte

# Intensity domain
I = np.logspace(-2, 4, 1000)

# Rooflines: Attainable TFLOP/s = min(I * bw, peak)
roof_cuda = np.minimum(I * bw, peak_cuda)
roof_tensor = np.minimum(I * bw, peak_tensor)

fig, ax = plt.subplots(figsize=(8, 5.2), dpi=200)

# Plot roofs
ax.plot(I, roof_tensor, color="#1f77b4", lw=2.2, label=f"Tensor Cores (BF16): Peak {peak_tensor:.1f} TFLOP/s, Ridge {ridge_tensor:.1f}")
ax.plot(I, roof_cuda, color="#ff7f0e", lw=2.2, ls="--", label=f"CUDA Cores (FP32): Peak {peak_cuda:.1f} TFLOP/s, Ridge {ridge_cuda:.1f}")

# Ridge vertical marker lines and explicit annotations on X-axis
ax.axvline(ridge_cuda, color="#ff7f0e", ls=":", alpha=0.7, lw=1.2)
ax.axvline(ridge_tensor, color="#1f77b4", ls=":", alpha=0.7, lw=1.2)

# Point to both ridges on the X-axis
ax.annotate(
    f"CUDA Ridge\n19.97 FLOPs/B",
    xy=(ridge_cuda, 0.015),
    xytext=(ridge_cuda * 0.22, 0.035),
    fontsize=8,
    fontweight="bold",
    color="#ff7f0e",
    bbox=dict(boxstyle="round,pad=0.2", facecolor="#fff2e6", edgecolor="#ff7f0e", lw=1),
    arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=1.2)
)

ax.annotate(
    f"Tensor Ridge\n295.35 FLOPs/B",
    xy=(ridge_tensor, 0.015),
    xytext=(ridge_tensor * 1.3, 0.035),
    fontsize=8,
    fontweight="bold",
    color="#1f77b4",
    bbox=dict(boxstyle="round,pad=0.2", facecolor="#e8f4fc", edgecolor="#1f77b4", lw=1),
    arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.2)
)

# The 5 operations: (name, AI, roof_type, color, y_offset, x_offset)
ops = [
    ("Vector add\n(0.083 FLOPs/B)", 1/12, "cuda", "#2ca02c", 1.8, 0.7),
    ("ReLU\n(0.25 FLOPs/B)", 0.25, "cuda", "#d62728", 2.2, 0.7),
    ("Softmax\n(0.625 FLOPs/B)", 0.625, "cuda", "#9467bd", 2.2, 0.7),
    ("GEMV\n(1.000 FLOPs/B)", 100663296 / 100696064, "tensor", "#8c564b", 0.35, 1.3),
    ("GEMM\n(1,365.3 FLOPs/B)", 4096 / 3, "tensor", "#17becf", 1.3, 0.4)
]

for name, ai, roof_type, color, y_mul, x_mul in ops:
    perf = min(ai * bw, peak_tensor if roof_type == "tensor" else peak_cuda)
    ax.scatter([ai], [perf], color=color, s=70, zorder=5, edgecolor="black", linewidth=0.8)
    ax.annotate(
        name,
        xy=(ai, perf),
        xytext=(ai * x_mul, perf * y_mul),
        fontsize=8,
        fontweight="bold",
        color=color,
        arrowprops=dict(arrowstyle="->", color=color, lw=1, shrinkB=4)
    )

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.01, 10000)
ax.set_ylim(0.01, 2000)

ax.set_xlabel("Arithmetic Intensity (FLOPs / byte)", fontsize=10, fontweight="bold")
ax.set_ylabel("Attainable Performance (TFLOP/s)", fontsize=10, fontweight="bold")
ax.set_title("Problem 2(b): H100 SXM Dual Roofline with Five Operations", fontsize=11, fontweight="bold")

ax.grid(True, which="both", ls="-", alpha=0.2)
ax.legend(loc="lower right", fontsize=8, framealpha=0.9)

fig.tight_layout()
fig.savefig(FIGURES / "fig_prob2_roofline.png")
plt.close(fig)
print(f"Saved: {FIGURES / 'fig_prob2_roofline.png'}")

