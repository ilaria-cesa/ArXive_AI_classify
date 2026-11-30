"""Resource measurements shared by all the model notebooks.

For every model we report: wall-clock and CPU time of fit and predict, extra RAM used
while fitting/predicting, number of parameters, size of the saved model, and the hardware.
The same function is used in every notebook so the numbers are comparable.
"""
import json
import os
import pickle
import platform
import subprocess
import threading
import time

import numpy as np

try:
    import psutil
except ImportError:          # RAM is then reported as None
    psutil = None


class PeakRAM:
    """Peak extra memory (MB) of this process while the block runs: max RSS sampled
    every `interval` seconds minus the RSS at the start. Approximate; the data already in
    memory when the block starts is not counted."""

    def __init__(self, interval=0.1):
        self.interval = interval
        self.peak_mb = None

    def __enter__(self):
        if psutil is None:
            return self
        self._proc = psutil.Process()
        self._base = self._proc.memory_info().rss
        self._max = self._base
        self._stop = threading.Event()

        def sample():
            while not self._stop.is_set():
                self._max = max(self._max, self._proc.memory_info().rss)
                time.sleep(self.interval)

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        if psutil is None:
            return False
        self._max = max(self._max, self._proc.memory_info().rss)
        self._stop.set()
        self._thread.join()
        self.peak_mb = round(max(self._max - self._base, 0) / 1e6, 1)
        return False


class StoredVectors:
    """The 'model' of k-NN: it just stores the training vectors and labels."""

    def __init__(self, X, y):
        self.X, self.y = X, y


def count_params(model):
    """Number of learned numbers. Linear models: weights + intercepts. Naive Bayes: log
    probabilities + priors. MLP: weights + biases. Random Forest: number of tree nodes.
    k-NN: stored training numbers. Pipelines: the last step. Unknown: None."""
    if hasattr(model, "steps"):
        model = model.steps[-1][1]
    if isinstance(model, StoredVectors):
        return int(model.X.shape[0] * model.X.shape[1])
    if hasattr(model, "feature_log_prob_"):
        return int(model.feature_log_prob_.size + model.class_log_prior_.size)
    if hasattr(model, "coefs_"):
        return int(sum(c.size for c in model.coefs_) + sum(b.size for b in model.intercepts_))
    if hasattr(model, "estimators_") and hasattr(model.estimators_[0], "tree_"):
        return int(sum(e.tree_.node_count for e in model.estimators_))
    if hasattr(model, "coef_"):
        return int(model.coef_.size + np.size(getattr(model, "intercept_", [])))
    return None


class _Counter:
    def __init__(self):
        self.n = 0

    def write(self, b):
        self.n += len(b)
        return len(b)


def size_mb(obj):
    """Size of the pickled object in MB (counted while writing, nothing is kept)."""
    c = _Counter()
    pickle.dump(obj, c, protocol=4)
    return round(c.n / 1e6, 2)


def measure(fit, predict, n_params=None):
    """Run fit() then predict(model). Returns (model, prediction, info).
    info: fit_s, fit_cpu_s (CPU time of all threads of this process), predict_s,
    predict_cpu_s, peak_ram_mb (fit + predict), n_params, size_mb."""
    with PeakRAM() as ram:
        t0, c0 = time.time(), time.process_time()
        model = fit()
        t1, c1 = time.time(), time.process_time()
        pred = predict(model)
        t2, c2 = time.time(), time.process_time()
    info = {"fit_s": round(t1 - t0, 1), "fit_cpu_s": round(c1 - c0, 1),
            "predict_s": round(t2 - t1, 1), "predict_cpu_s": round(c2 - c1, 1),
            "peak_ram_mb": ram.peak_mb,
            "n_params": n_params if n_params is not None else count_params(model)}
    inner = model.steps[-1][1] if hasattr(model, "steps") else model
    n_iter, max_iter = getattr(inner, "n_iter_", None), getattr(inner, "max_iter", None)
    if n_iter is not None:                      # iterations used; converged = stopped before max_iter
        info["n_iter"] = int(np.max(n_iter))
        if max_iter:
            info["converged"] = bool(info["n_iter"] < max_iter)
    try:
        info["size_mb"] = size_mb(model)
    except Exception:           # objects that cannot be pickled
        info["size_mb"] = None
    return model, pred, info


def hardware_info():
    info = {"python": platform.python_version(), "cpu_count": os.cpu_count(), "cpu": platform.processor() or None}
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    if psutil is not None:
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        info["gpu"] = out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        info["gpu"] = None
    return info


_HW = None


def current_hardware():
    global _HW
    if _HW is None:
        _HW = hardware_info()
    return _HW


def update_json(path, key, values):
    """Add or replace one entry of a small JSON file (costs of the pipeline steps).
    The cpu (and gpu, if any) of the machine that measured it is added to the entry."""
    data = json.load(open(path)) if os.path.exists(path) else {}
    hw = current_hardware()
    data[key] = {**values, "cpu": hw.get("cpu"), **({"gpu": hw["gpu"]} if hw.get("gpu") else {})}
    json.dump(data, open(path, "w"), indent=2)
