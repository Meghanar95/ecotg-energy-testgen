"""GPU energy meter: NVML hardware counter (mJ) + 10 Hz power sampling as a cross-check."""
import threading, time
import pynvml as nv  # provided by the nvidia-ml-py package

class GpuMeter:
    def __init__(self, index=0, hz=10):
        nv.nvmlInit()
        self.h = nv.nvmlDeviceGetHandleByIndex(index)
        self.dt = 1.0 / hz
        try:
            nv.nvmlDeviceGetTotalEnergyConsumption(self.h)
            self.has_counter = True
        except nv.NVMLError:
            self.has_counter = False

    def _power_w(self):
        return nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0  # mW -> W

    def _loop(self):
        last = time.perf_counter()
        while not self._stop.is_set():
            time.sleep(self.dt)
            now, p = time.perf_counter(), self._power_w()
            self._joules += p * (now - last)
            self._peak = max(self._peak, p)
            self._sum += p
            self._n += 1
            last = now

    def __enter__(self):
        self._stop = threading.Event()
        self._joules = self._peak = self._sum = 0.0
        self._n = 0
        self._e0 = nv.nvmlDeviceGetTotalEnergyConsumption(self.h) if self.has_counter else None
        self._t0 = time.perf_counter()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._th.join()
        self.seconds = time.perf_counter() - self._t0
        self.wh_sampled = self._joules / 3600.0
        self.wh_counter = ((nv.nvmlDeviceGetTotalEnergyConsumption(self.h) - self._e0) / 3.6e6
                           if self.has_counter else None)
        self.avg_w = self._sum / max(self._n, 1)
        self.peak_w = self._peak

    @property
    def wh(self):
        return self.wh_counter if self.wh_counter is not None else self.wh_sampled

    def result(self):
        return dict(seconds=round(self.seconds, 3), wh=self.wh, wh_counter=self.wh_counter,
                    wh_sampled=self.wh_sampled, avg_w=round(self.avg_w, 1),
                    peak_w=round(self.peak_w, 1), has_counter=self.has_counter)

def idle_power(seconds=10):
    with GpuMeter() as m:
        time.sleep(seconds)
    return m.avg_w


# ---------------- CPU package power from LibreHardwareMonitor (Windows host) ----------------
import json, subprocess, urllib.request

def _win_host():
    out = subprocess.run(["ip", "route", "show", "default"], capture_output=True, text=True).stdout.split()
    return out[out.index("via") + 1]

class CpuMeter:
    """Integrates AMD CPU package power read from LibreHardwareMonitor's web server."""
    def __init__(self, sensor="/amdcpu/0/power/0", hz=4, host=None):
        self.url = f"http://{host or _win_host()}:8085/data.json"
        self.sensor, self.dt = sensor, 1.0 / hz
        self.read()  # fail early if LibreHardwareMonitor is not reachable

    def _find(self, n):
        if n.get("SensorId") == self.sensor:
            return n
        for c in n.get("Children", []):
            r = self._find(c)
            if r:
                return r

    def read(self):
        d = json.load(urllib.request.urlopen(self.url, timeout=2))
        return float(self._find(d)["Value"].split()[0].replace(",", "."))

    def _loop(self):
        last = time.perf_counter()
        while not self._stop.is_set():
            time.sleep(self.dt)
            now, p = time.perf_counter(), self.read()
            self._joules += p * (now - last)
            self._peak = max(self._peak, p); self._sum += p; self._n += 1
            last = now

    def __enter__(self):
        self._stop = threading.Event()
        self._joules = self._peak = self._sum = 0.0
        self._n = 0
        self._t0 = time.perf_counter()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set(); self._th.join()
        self.seconds = time.perf_counter() - self._t0
        self.wh = self._joules / 3600.0
        self.avg_w = self._sum / max(self._n, 1)
        self.peak_w = self._peak

class EnergyMeter:
    """GPU (NVML counter) + CPU (package power) together."""
    def __init__(self):
        self.gpu, self.cpu = GpuMeter(), CpuMeter()
    def __enter__(self):
        self.gpu.__enter__(); self.cpu.__enter__(); return self
    def __exit__(self, *exc):
        self.cpu.__exit__(*exc); self.gpu.__exit__(*exc)
    def result(self):
        return dict(seconds=round(self.gpu.seconds, 3), gpu_wh=self.gpu.wh, cpu_wh=self.cpu.wh,
                    total_wh=self.gpu.wh + self.cpu.wh, gpu_avg_w=round(self.gpu.avg_w, 1),
                    cpu_avg_w=round(self.cpu.avg_w, 1), cpu_peak_w=round(self.cpu.peak_w, 1))

def idle_both(seconds=15):
    with EnergyMeter() as m:
        time.sleep(seconds)
    return m.gpu.avg_w, m.cpu.avg_w
