"""Optional local snapshots outside timed requests."""
import math
from pathlib import Path
import re
import subprocess


def _read(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=0.25, check=True).stdout
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return ""


def snapshot():
    temperatures, clocks, drives = [], [], []
    gpu = _read("nvidia-smi", "--query-gpu=temperature.gpu,clocks.current.sm", "--format=csv,noheader,nounits")
    for line in gpu.splitlines():
        for field, values in zip(line.split(","), (temperatures, clocks)):
            try:
                value = float(field)
                if math.isfinite(value):
                    values.append(value)
            except ValueError:
                continue
    nvme = False
    for line in _read("sensors").splitlines():
        if not line.strip():
            nvme = False
        elif ":" not in line:
            nvme = line.lower().startswith("nvme")
        elif nvme:
            match = re.match(r"\s*Composite:\s*\+?(-?\d+(?:\.\d+)?)", line, re.I)
            if match:
                drives.append(float(match[1]))
    memory = None
    try:
        match = re.search(r"^MemAvailable:\s+(\d+)\s+kB", Path("/proc/meminfo").read_text(), re.M)
        if match:
            memory = int(match[1]) // 1024
    except (OSError, ValueError):
        pass
    return {"gpu_temp_c": max(temperatures, default=None), "gpu_clock_mhz": min(clocks, default=None),
            "nvme_temp_c": max(drives, default=None), "mem_available_mib": memory,
            "thermal_note": "hottest devices, lowest GPU clock" if temperatures or drives else "temperatures unavailable"}


def display(doc, w):
    data = doc.get("telemetry")
    if not data:
        return
    parts = []
    for key, label, unit in (("gpu_temp_c", "GPU", "C"), ("gpu_clock_mhz", "clock", "MHz"),
                             ("nvme_temp_c", "NVMe", "C"), ("mem_available_mib", "available RAM", "MiB")):
        values = [(data.get(phase) or {}).get(key) for phase in ("pre", "post")]
        parts.append("%s %s %s" % (label, "->".join("-" if x is None else str(x) for x in values), unit))
    notes = dict.fromkeys((data.get(phase) or {}).get("thermal_note") for phase in ("pre", "post"))
    w("%s local pre->post  %s  %s\n" % (doc["label"], "  ".join(parts), ", ".join(filter(None, notes))))
