"""
Modal runner for `my_matmul_kernels.py` on T4, A100, and H100.

Supports:
  1. Quick Nsight Compute permission probe (test before spending time on all 6 kernels):
       modal run lecture8/run_modal_ncu.py::check_ncu --gpu T4
  2. Nsight Compute (.ncu-rep) generation for Kernels 1-6 + cuBLAS (downloads reports locally):
       modal run lecture8/run_modal_ncu.py::ncu --gpu T4
       modal run lecture8/run_modal_ncu.py::ncu --gpu A100 --kernels naive,coalesced,smem,1d,2d,warp
       modal run lecture8/run_modal_ncu.py::ncu --gpu H100 --m 2048 --k 2048 --n 2048
  3. Full MatMul Ladder benchmark (ms, GFLOP/s, % cuBLAS):
       modal run lecture8/run_modal_ncu.py::ladder --gpu H100 --m 2048 --k 2048 --n 2048
  4. 216-config Grid-Search Autotuner for Kernel 6 (saves best_matmul_config_<gpu>.json locally):
       modal run lecture8/run_modal_ncu.py::autotune --gpu H100 --m 2048 --k 2048 --n 2048

Reports are saved locally to: lecture8/ncu_reports/<gpu>/*.ncu-rep (ignored by .gitignore).
"""

import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
SCRIPT_LOCAL = HERE / "my_matmul_kernels.py"
SCRIPT_REMOTE = "/root/my_matmul_kernels.py"

app = modal.App("matmul-ladder-ncu")

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu22.04",
        add_python="3.12",
    )
    .entrypoint([])
    .run_commands(
        # Ensure `ncu` (Nsight Compute CLI) is installed
        "which ncu || (apt-get update && apt-get install -y --no-install-recommends nsight-compute-2024.3.2 || true)"
    )
    .pip_install(
        "numpy<2.3",      # numba-cuda still references np.row_stack, removed in NumPy 2.4+
        "cupy-cuda12x",
        "numba",
        "numba-cuda",
    )
    .env({"CUPY_TF32": "0"})  # True FP32 on cuBLAS (fair apples-to-apples vs FP32 CUDA-core kernels)
    .add_local_file(str(SCRIPT_LOCAL), SCRIPT_REMOTE)
)

# Map short CLI kernel names -> regex matching the exact @cuda.jit kernel name for `ncu -k`
KERNEL_REGEX = {
    "cublas": "regex:gemm|sgemm",  # skip cupy_fill/init kernels and profile only cuBLAS GEMM
    "naive": "regex:my_naive_matmul",
    "coalesced": "regex:my_mem_coalesced_matmul",
    "smem": "regex:my_shared_memory_matmul",
    "1d": "regex:my_one_d_tiled_mat_mul",
    "2d": "regex:my_two_d_tiled_mat_mul",
    "warp": "regex:my_warp_tiled_mat_mul",
}


def _exec(cmd: list[str]) -> tuple[int, str]:
    print(f"$ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(proc.stdout, flush=True)
    return proc.returncode, proc.stdout


def _probe_ncu_impl() -> dict:
    rc_smi, out_smi = _exec(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap", "--format=csv"])
    rc_which, out_which = _exec(["which", "ncu"])
    if rc_which != 0:
        return {"ok": False, "reason": "ncu binary not found in container", "gpu": out_smi}

    cmd = [
        "ncu", "--set", "basic", "--clock-control", "none", "-k", "regex:my_naive_matmul",
        "-f", "-o", "/tmp/probe.ncu-rep",
        "python3", SCRIPT_REMOTE, "--kernel", "naive", "--profile", "--size", "256", "256", "256",
    ]
    rc, out = _exec(cmd)
    ok = rc == 0 and Path("/tmp/probe.ncu-rep").exists()
    return {"ok": ok, "returncode": rc, "output": out}


def _run_ncu_impl(kernels: list[str], m: int, k: int, n: int, ncu_set: str) -> dict[str, bytes]:
    _exec(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    reports: dict[str, bytes] = {}
    for key in kernels:
        out_file = f"/tmp/my_matmul_{key}.ncu-rep"
        cmd = ["ncu", "--set", ncu_set, "--clock-control", "none"]
        if KERNEL_REGEX.get(key):
            cmd += ["-k", KERNEL_REGEX[key]]
        cmd += [
            "-f", "-o", out_file,
            "python3", SCRIPT_REMOTE,
            "--kernel", key, "--profile",
            "--size", str(m), str(k), str(n),
        ]
        rc, _ = _exec(cmd)
        p = Path(out_file)
        if rc == 0 and p.exists():
            reports[p.name] = p.read_bytes()
        else:
            print(f"[WARN] Failed to generate {out_file} (rc={rc})", flush=True)
    return reports


def _run_ladder_impl(m: int, k: int, n: int) -> str:
    _exec(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    _, out = _exec(["python3", SCRIPT_REMOTE, "--kernel", "all", "--size", str(m), str(k), str(n)])
    return out


def _run_autotune_impl(m: int, k: int, n: int) -> bytes | None:
    _exec(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])
    _exec(["python3", SCRIPT_REMOTE, "--autotune", "--size", str(m), str(k), str(n)])
    p = Path("best_matmul_config.json")
    return p.read_bytes() if p.exists() else None


# GPU-specific Modal functions (T4, A100, H100)
@app.function(image=image, gpu="T4", timeout=1800)
def _worker_t4(mode: str, **kwargs):
    return _dispatch(mode, **kwargs)


@app.function(image=image, gpu="A100", timeout=1800)
def _worker_a100(mode: str, **kwargs):
    return _dispatch(mode, **kwargs)


@app.function(image=image, gpu="H100", timeout=1800)
def _worker_h100(mode: str, **kwargs):
    return _dispatch(mode, **kwargs)


def _dispatch(mode: str, **kwargs):
    if mode == "probe":
        return _probe_ncu_impl()
    if mode == "ncu":
        return _run_ncu_impl(**kwargs)
    if mode == "ladder":
        return _run_ladder_impl(**kwargs)
    if mode == "autotune":
        return _run_autotune_impl(**kwargs)
    raise ValueError(f"Unknown mode: {mode}")


def _get_worker(gpu: str):
    key = gpu.upper()
    workers = {"T4": _worker_t4, "A100": _worker_a100, "H100": _worker_h100}
    if key not in workers:
        raise SystemExit(f"Unsupported --gpu '{gpu}'. Choose one of: T4, A100, H100")
    return key, workers[key]


# -----------------------------------------------------------------------------
# Local Entrypoints
# -----------------------------------------------------------------------------
@app.local_entrypoint()
def check_ncu(gpu: str = "T4"):
    """5-second probe to verify whether Nsight Compute hardware counters are enabled on Modal."""
    gpu_key, worker = _get_worker(gpu)
    res = worker.remote("probe")
    if res["ok"]:
        print(f"\n[OK] Nsight Compute (`ncu`) works on Modal {gpu_key}! You can run `::ncu --gpu {gpu_key}`.")
    else:
        print(f"\n[BLOCKED] Nsight Compute failed on Modal {gpu_key}.")
        if "ERR_NVGPUCTRPERM" in res.get("output", ""):
            print("Reason: ERR_NVGPUCTRPERM (host GPU performance counters are restricted in this container).")
        print("Note: `::ladder` and `::autotune` still work 100% on Modal!")


@app.local_entrypoint()
def ncu(
    gpu: str = "T4",
    kernels: str = "cublas,naive,coalesced,smem,1d,2d,warp",
    m: int = 1000,
    k: int = 1200,
    n: int = 800,
    ncu_set: str = "full",
):
    """Run `ncu --set full` on Modal and save .ncu-rep files locally to lecture8/ncu_reports/<gpu>/."""
    gpu_key, worker = _get_worker(gpu)
    kernel_list = [x.strip() for x in kernels.split(",") if x.strip()]
    reports = worker.remote("ncu", kernels=kernel_list, m=m, k=k, n=n, ncu_set=ncu_set)

    out_dir = HERE / "ncu_reports" / gpu_key.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, data in reports.items():
        dest = out_dir / fname
        dest.write_bytes(data)
        print(f"Saved {dest} ({len(data) / 1024:.1f} KiB)")

    if not reports:
        print(f"\nNo .ncu-rep files were generated on {gpu_key}. Run `::check_ncu --gpu {gpu_key}` to inspect why.")


@app.local_entrypoint()
def ladder(gpu: str = "H100", m: int = 2048, k: int = 2048, n: int = 2048):
    """Run & benchmark Kernels 1-6 + cuBLAS on Modal."""
    gpu_key, worker = _get_worker(gpu)
    print(f"Running MatMul ladder on Modal {gpu_key} ({m}x{k}x{n})...")
    worker.remote("ladder", m=m, k=k, n=n)


@app.local_entrypoint()
def autotune(gpu: str = "H100", m: int = 2048, k: int = 2048, n: int = 2048):
    """Run the 216-config grid search for Kernel 6 on Modal and save results JSON locally."""
    gpu_key, worker = _get_worker(gpu)
    print(f"Running Kernel 6 grid search on Modal {gpu_key} ({m}x{k}x{n})...")
    data = worker.remote("autotune", m=m, k=k, n=n)
    if data:
        out_path = HERE / f"best_matmul_config_{gpu_key.lower()}.json"
        out_path.write_bytes(data)
        print(f"Saved {out_path}")
