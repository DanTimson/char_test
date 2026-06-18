"""VRAM measurement by shelling out to the vendor tool.

We read VRAM from outside the inference process on purpose — reading it from inside
is unreliable, especially under WSL. nvidia-smi (laptop/CUDA) and rocm-smi
(desktop/ROCm) report differently, so we detect which exists and normalize to MB.

RUNNABLE NOW for the nvidia path; the rocm path is implemented but untested until the
desktop phase (marked below).
"""

from __future__ import annotations

import shutil
import subprocess


def _have(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def detect_vendor() -> str | None:
    """Return 'nvidia', 'amd', or None based on which tool is present."""
    if _have("nvidia-smi"):
        return "nvidia"
    if _have("rocm-smi"):
        return "amd"
    return None


def vram_used_mb() -> float | None:
    """Currently used VRAM in MB, or None if no tool is available."""
    vendor = detect_vendor()
    if vendor == "nvidia":
        return _nvidia_used_mb()
    if vendor == "amd":
        return _amd_used_mb()  # desktop phase: verify field name on actual rocm-smi
    return None


def _nvidia_used_mb() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        # may list multiple GPUs; take the first
        return float(out.strip().splitlines()[0])
    except (subprocess.SubprocessError, ValueError, IndexError):
        return None


def _amd_used_mb() -> float | None:
    """rocm-smi VRAM parse. PLACEHOLDER-VERIFY: rocm-smi output format varies by
    version; --showmeminfo vram gives used/total in bytes on most builds. Confirm
    and adjust the parse on the actual desktop before trusting these numbers.
    """
    try:
        out = subprocess.check_output(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            text=True,
            timeout=10,
        )
        import json

        data = json.loads(out)
        # Expected shape: {"card0": {"VRAM Total Used Memory (B)": "12345678", ...}}
        for card in data.values():
            for k, v in card.items():
                if "used" in k.lower() and "vram" in k.lower():
                    return float(v) / (1024 * 1024)
        return None
    except (subprocess.SubprocessError, ValueError, KeyError):
        return None
