from __future__ import annotations

import os
import threading
from typing import Any
import numpy as np


_GPU_LOCK = threading.Lock()
ROCM_INSTALL_HINT = "uv pip install --python Py/.venv/bin/python torch --index-url https://download.pytorch.org/whl/rocm6.2"
CUDA_INSTALL_HINT = "uv pip install --python Py/.venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128"


def _import_torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


def get_device_info(preference: str = "auto") -> dict[str, Any]:
    pref = (preference or "auto").strip().lower()
    cpu_threads = os.cpu_count() or 1
    cpu_label = f"CPU ({cpu_threads} threads)"

    torch_mod = _import_torch()
    if torch_mod is None:
        return {
            "backend": "cpu",
            "preferred": pref,
            "device_name": cpu_label,
            "vram_gb": None,
            "available_backends": ["cpu"],
            "torch_version": None,
            "cuda_version": None,
            "hip_version": None,
            "gpu_available": False,
            "rocm_install_hint": ROCM_INSTALL_HINT,
            "cuda_install_hint": CUDA_INSTALL_HINT,
        }

    hip_ver = getattr(torch_mod.version, "hip", None)
    cuda_ver = getattr(torch_mod.version, "cuda", None)
    cuda_ready = bool(torch_mod.cuda.is_available())
    mps_backend = getattr(torch_mod.backends, "mps", None)
    mps_ready = bool(mps_backend is not None and mps_backend.is_available())

    available = ["cpu"]
    gpu_backend = None
    gpu_name = cpu_label
    vram_gb = None

    if cuda_ready:
        gpu_backend = "rocm" if hip_ver else "cuda"
        available.insert(0, gpu_backend)
        try:
            gpu_name = str(torch_mod.cuda.get_device_name(0))
            props = torch_mod.cuda.get_device_properties(0)
            vram_gb = round(float(props.total_memory) / (1024.0 ** 3), 1)
        except Exception:
            gpu_name = "AMD ROCm GPU" if gpu_backend == "rocm" else "NVIDIA CUDA GPU"
    elif mps_ready:
        gpu_backend = "mps"
        available.insert(0, "mps")
        gpu_name = "Apple Metal (MPS)"

    if pref == "cpu":
        active = "cpu"
    elif pref in ("auto", "gpu"):
        active = gpu_backend or "cpu"
    elif pref in available:
        active = pref
    else:
        active = "cpu"

    return {
        "backend": active,
        "preferred": pref,
        "device_name": gpu_name if active != "cpu" else cpu_label,
        "vram_gb": vram_gb if active in ("cuda", "rocm") else None,
        "available_backends": available,
        "torch_version": str(torch_mod.__version__),
        "cuda_version": str(cuda_ver) if cuda_ver else None,
        "hip_version": str(hip_ver) if hip_ver else None,
        "gpu_available": gpu_backend is not None,
        "rocm_install_hint": ROCM_INSTALL_HINT,
        "cuda_install_hint": CUDA_INSTALL_HINT,
    }


def resolve_torch_device(preference: str = "auto") -> tuple[Any, Any, str, str]:
    info = get_device_info(preference)
    backend = info["backend"]
    if backend == "cpu":
        return None, None, "cpu", info["device_name"]

    torch_mod = _import_torch()
    if torch_mod is None:
        return None, None, "cpu", info["device_name"]

    if backend in ("cuda", "rocm"):
        return torch_mod, torch_mod.device("cuda"), backend, info["device_name"]
    if backend == "mps":
        return torch_mod, torch_mod.device("mps"), "mps", info["device_name"]
    return None, None, "cpu", info["device_name"]


def _eval_trial_grid_gpu(
    x_t,
    y_net_t,
    wt_t,
    sin_t,
    w_t,
    grid_t,
    torch_mod,
    batch_size: int = 64,
):
    n_trials = int(grid_t.shape[0])
    rss = torch_mod.empty(n_trials, device=x_t.device, dtype=torch_mod.float32)
    scales = torch_mod.empty(n_trials, device=x_t.device, dtype=torch_mod.float32)
    yy = (wt_t * y_net_t * y_net_t).sum()

    zeros = grid_t[:, 0:1]
    inv_s = 1.0 / grid_t[:, 1:2].clamp(min=0.5)
    w_cag = grid_t[:, 2:3]
    etas = grid_t[:, 3:4]

    s_th = (sin_t.unsqueeze(0) * inv_s).clamp(1e-4, 0.9999)
    th = torch_mod.asin(s_th)
    centers = torch_mod.rad2deg(th) * 2.0 + zeros
    tan_th = torch_mod.tan(th)
    fwhm = torch_mod.sqrt((0.01 * tan_th * tan_th - 0.01 * tan_th + w_cag).clamp(min=1e-5))
    i2s2 = 1.0 / (2.0 * (fwhm * 0.4246609) ** 2)
    ihf2 = 1.0 / ((0.5 * fwhm) ** 2)

    for start in range(0, n_trials, batch_size):
        end = min(start + batch_size, n_trials)
        dx = x_t.view(1, 1, -1) - centers[start:end].unsqueeze(2)
        dx2 = dx * dx
        g_part = torch_mod.exp(-dx2 * i2s2[start:end].unsqueeze(2))
        l_part = 1.0 / (1.0 + dx2 * ihf2[start:end].unsqueeze(2))
        eta_b = etas[start:end].unsqueeze(2)
        sim = (w_t.view(1, -1, 1) * (eta_b * l_part + (1.0 - eta_b) * g_part)).sum(dim=1)
        peaks = sim.amax(dim=1, keepdim=True).clamp(min=1e-12)
        sim = sim / peaks

        sy = (wt_t.unsqueeze(0) * sim * y_net_t.unsqueeze(0)).sum(dim=1)
        ss = (wt_t.unsqueeze(0) * sim * sim).sum(dim=1).clamp(min=1e-12)
        valid = sy > 0.0
        rss[start:end] = torch_mod.where(valid, (yy - (sy * sy) / ss).clamp(min=0.0), yy)
        scales[start:end] = torch_mod.where(valid, sy / ss, torch_mod.zeros_like(sy))

    best_idx = int(torch_mod.argmin(rss).item())
    best_params = grid_t[best_idx]
    return (
        float(best_params[0].item()),
        float(best_params[1].item()),
        float(best_params[2].item()),
        float(best_params[3].item()),
        max(float(scales[best_idx].item()), 1e-3),
    )


def batched_grid_init_gpu(
    x_t,
    y_net_t,
    wt_t,
    tth_arr: np.ndarray,
    weights_arr: np.ndarray,
    torch_mod,
    device,
) -> tuple[float, float, float, float, float]:
    max_y = max(float(y_net_t.max().item()) if y_net_t.numel() > 0 else 1.0, 1.0)
    if len(tth_arr) == 0:
        return 0.0, 1.0, 0.03, 0.35, max_y

    x_min = float(x_t[0].item())
    x_max = float(x_t[-1].item())
    in_range = (tth_arr >= x_min - 2.5) & (tth_arr <= x_max + 2.5)
    if not np.any(in_range):
        return 0.0, 1.0, 0.03, 0.35, max_y

    tth_sel = tth_arr[in_range]
    w_sel = weights_arr[in_range]
    if len(tth_sel) > 240:
        top_idx = np.argpartition(w_sel, -240)[-240:]
        tth_sel = tth_sel[top_idx]
        w_sel = w_sel[top_idx]

    sin_sel = np.sin(np.radians(tth_sel / 2.0)).astype(np.float32)
    w_norm = (w_sel / max(float(np.max(w_sel)), 1e-12)).astype(np.float32)

    with _GPU_LOCK, torch_mod.no_grad():
        sin_t = torch_mod.as_tensor(sin_sel, device=device, dtype=torch_mod.float32)
        w_t = torch_mod.as_tensor(w_norm, device=device, dtype=torch_mod.float32)

        zeros1 = torch_mod.linspace(-0.5, 0.5, 21, device=device)
        scales1 = torch_mod.linspace(0.985, 1.015, 5, device=device)
        ws1 = torch_mod.tensor([0.008, 0.02, 0.045, 0.09], device=device)
        eta1 = torch_mod.tensor([0.35], device=device)
        grid1 = torch_mod.cartesian_prod(zeros1, scales1, ws1, eta1)

        z1, s1, w1, _, _ = _eval_trial_grid_gpu(x_t, y_net_t, wt_t, sin_t, w_t, grid1, torch_mod)

        basins = [(z1, s1)]
        if abs(z1) > 0.08:
            basins.append((0.0, 1.0))

        grids2 = []
        w_mults = torch_mod.tensor([0.55, 0.78, 1.0, 1.3, 1.7], device=device)
        ws2 = (w1 * w_mults).clamp(0.0008, 0.24)
        etas2 = torch_mod.tensor([0.2, 0.65], device=device)
        for zb, sb in basins:
            z2_arr = (zb + torch_mod.linspace(-0.04, 0.04, 5, device=device)).clamp(-0.49, 0.49)
            s2_arr = (sb + torch_mod.linspace(-0.006, 0.006, 5, device=device)).clamp(0.976, 1.024)
            grids2.append(torch_mod.cartesian_prod(z2_arr, s2_arr, ws2, etas2))
        grid2 = torch_mod.cat(grids2, dim=0)

        return _eval_trial_grid_gpu(x_t, y_net_t, wt_t, sin_t, w_t, grid2, torch_mod)
