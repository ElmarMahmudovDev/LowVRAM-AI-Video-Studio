"""Resource sampling and stop policy for a single NVIDIA GPU."""
import subprocess
from dataclasses import dataclass
import psutil


def sample():
    raw = subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], check=True, capture_output=True,
        text=True, timeout=4).stdout.strip()
    if len(raw.splitlines()) != 1:
        raise ValueError("Expected one NVIDIA GPU.")
    temp, used, load = map(int, raw.split(","))
    battery = psutil.sensors_battery()
    return dict(ram_pct=psutil.virtual_memory().percent, gpu_c=temp,
                vram_mib=used, gpu_pct=load,
                ac=True if battery is None else battery.power_plugged)


def preflight(data):
    if not data["ac"]:
        return "Connect AC power."
    if data["gpu_c"] >= 75 or data["ram_pct"] >= 40:
        return "Start below 75 C GPU and 40% system RAM."
    return None


@dataclass
class Guard:
    hot: int = 0
    full: int = 0
    unplugged: float | None = None

    def check(self, data, now):
        self.hot = self.hot + 1 if data["gpu_c"] >= 90 else 0
        self.full = self.full + 1 if data["ram_pct"] >= 95 else 0
        if data["ac"]:
            self.unplugged = None
        elif self.unplugged is None:
            self.unplugged = now
        if self.hot >= 2:
            return "GPU temperature"
        if self.full >= 2:
            return "System RAM"
        if self.unplugged is not None and now - self.unplugged >= 5:
            return "AC power lost"


def stop(child):
    if child.poll() is not None:
        return
    try:
        family = psutil.Process(child.pid).children(recursive=True)
    except psutil.Error:
        family = []
    child.terminate()
    for proc in family:
        try:
            proc.terminate()
        except psutil.Error:
            pass
    for proc in psutil.wait_procs(family, timeout=3)[1]:
        try:
            proc.kill()
        except psutil.Error:
            pass
    try:
        child.wait(timeout=3)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
