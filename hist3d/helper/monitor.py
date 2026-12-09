import os
import resource
import threading
import time
from contextlib import contextmanager, nullcontext

import GPUtil
import psutil
import torch

#: Per-sample table written by Sample.full_pipeline(monitor_resources=True).
RESOURCES_FILE = "resources.csv"


class ResourceMonitor:
    """Wall time, CPU time, peak RAM and peak GPU memory of named pipeline stages, for reporting the cost of a pipeline.

    Use one monitor per sample and wrap each stage in :meth:`stage`; stages can be nested (e.g. the whole pipeline,
    then each step, then each lymph node), every enclosing stage also accounts for what its inner stages used.

    - **RAM**: resident memory (RSS) of this process and all its children, sampled every ``interval`` seconds by a
      background thread. A peak shorter than ``interval`` can be missed; the whole-process peak given by the OS
      (``ru_maxrss``) is also recorded, exact but monotonic over the life of the process, so it is only the peak of a
      stage when the process runs that stage first (e.g. one fresh Ray worker per sample).
    - **GPU**: peak memory reserved by PyTorch's allocator on the current device (exact, reset per stage), and the
      peak memory used on the whole device as nvidia-smi reports it (sampled; includes the CUDA context and any other
      process on that GPU, so only meaningful when the GPU runs nothing else).

    Args:
        interval (float, optional): Sampling period of RAM and device GPU memory, in seconds. Defaults to 0.5.
        gpu (bool, optional): Record GPU memory when CUDA is available. Defaults to True.
    """

    def __init__(self, interval=0.5, gpu=True):
        self.interval = interval
        self.gpu = gpu and torch.cuda.is_available()
        self.process = psutil.Process(os.getpid())
        self.records = []
        self._active = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.gpu_index = torch.cuda.current_device() if self.gpu else None
        self.gpu_name = torch.cuda.get_device_name(self.gpu_index) if self.gpu else None
        self._nvidia_smi_index = self._physical_gpu_index() if self.gpu else None

    # ----------------------------------------------------------------------------------------- probes ----

    def _physical_gpu_index(self):
        """Index of the current CUDA device for nvidia-smi, which ignores CUDA_VISIBLE_DEVICES."""
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if not visible:
            return self.gpu_index
        try:
            return int(visible.split(",")[self.gpu_index])
        except (ValueError, IndexError):  # GPU UUIDs or a remapping we cannot read
            return None

    def _ram_gb(self):
        """RSS of this process and its children, in GB."""
        total = 0
        for process in [self.process] + self.process.children(recursive=True):
            try:
                total += process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return total / 1024**3

    def _cpu_seconds(self):
        times = self.process.cpu_times()
        return times.user + times.system + times.children_user + times.children_system

    def _device_gpu_gb(self):
        if self._nvidia_smi_index is None:
            return float("nan")
        try:
            return GPUtil.getGPUs()[self._nvidia_smi_index].memoryUsed / 1024
        except Exception:
            return float("nan")

    @staticmethod
    def _max_rss_gb():
        # Linux reports ru_maxrss in kB
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2

    # -------------------------------------------------------------------------------------- sampling ----

    def _sample(self):
        ram = self._ram_gb()
        device = self._device_gpu_gb() if self.gpu else float("nan")
        with self._lock:
            for stage in self._active:
                stage["ram_peak_gb"] = max(stage["ram_peak_gb"], ram)
                if device == device:  # not NaN
                    stage["gpu_device_peak_gb"] = max(stage["gpu_device_peak_gb"], device)

    def _run(self):
        while not self._stop.wait(self.interval):
            try:
                self._sample()
            except Exception:  # never let the monitor fail the pipeline
                pass

    def _fold_torch_peak(self):
        """Credit PyTorch's peak since the last reset to every active stage, then reset it."""
        if not self.gpu:
            return
        peak = torch.cuda.max_memory_reserved(self.gpu_index) / 1024**3
        with self._lock:
            for stage in self._active:
                stage["gpu_torch_peak_gb"] = max(stage["gpu_torch_peak_gb"], peak)
        torch.cuda.reset_peak_memory_stats(self.gpu_index)

    # ------------------------------------------------------------------------------------------- API ----

    @contextmanager
    def stage(self, name, **tags):
        """Measure the enclosed code as stage ``name``; ``tags`` (e.g. ``ln="ln_0"``) are stored with it."""
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        self._fold_torch_peak()
        ram = self._ram_gb()
        stage = {
            "stage": name,
            **tags,
            "depth": len(self._active),
            "start": time.time(),
            "ram_start_gb": ram,
            "ram_peak_gb": ram,
            "gpu_torch_peak_gb": torch.cuda.memory_reserved(self.gpu_index) / 1024**3 if self.gpu else float("nan"),
            "gpu_device_peak_gb": self._device_gpu_gb() if self.gpu else float("nan"),
        }
        cpu_start = self._cpu_seconds()
        with self._lock:
            self._active.append(stage)
        status = "ok"
        try:
            yield stage
        except BaseException:
            status = "failed"
            raise
        finally:
            self._sample()
            self._fold_torch_peak()
            with self._lock:
                self._active.remove(stage)
            stage.update(
                {
                    "status": status,
                    "wall_s": time.time() - stage["start"],
                    "cpu_s": self._cpu_seconds() - cpu_start,
                    "process_max_rss_gb": self._max_rss_gb(),
                    "gpu_name": self.gpu_name,
                }
            )
            self.records.append(stage)
            print(
                "[resources] {}{}: {:.1f} s, peak RAM {:.2f} GB, peak GPU {:.2f} GB (PyTorch).".format(
                    name,
                    "".join(" {}={}".format(k, v) for k, v in tags.items()),
                    stage["wall_s"],
                    stage["ram_peak_gb"],
                    stage["gpu_torch_peak_gb"],
                ),
                flush=True,
            )

    def to_dataframe(self):
        import pandas as pd

        return pd.DataFrame(self.records)

    def save(self, path, **columns):
        """Write the stages measured so far to ``path`` (CSV), with ``columns`` (e.g. ``sample=...``) added."""
        table = self.to_dataframe()
        for key, value in columns.items():
            table.insert(0, key, value)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        table.to_csv(path, index=False)
        return table

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2 * self.interval + 1)


def monitored(monitor, name, **tags):
    """``monitor.stage(name, **tags)``, or a context that does nothing when ``monitor`` is None."""
    return monitor.stage(name, **tags) if monitor is not None else nullcontext()


def summarize_resources(result_folder, output_dir=None):
    """Combine the ``full_pipeline/resources.csv`` of every sample of a result folder, for reporting.

    Writes in ``output_dir`` (default ``<result_folder>/resources_summary``):

    - ``resources_all.csv``: every measured stage of every sample;
    - ``resources_per_sample.csv``: one row per sample and stage, the per-lymph-node stages summed (time) or maxed
      (memory) over the lymph nodes of the sample;
    - ``resources_summary.csv``: per stage, median and range over samples of time and peak memory, and, for the
      per-lymph-node stages, the median time per lymph node.

    Returns:
        dict: The three tables, None when no sample has a resources file.
    """
    import glob

    import pandas as pd

    files = sorted(glob.glob(os.path.join(result_folder, "*", "full_pipeline", RESOURCES_FILE)))
    if not files:
        print("No {} under {}.".format(RESOURCES_FILE, result_folder))
        return None
    stages = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)
    stages = stages[stages["status"] == "ok"]
    memory = ["ram_peak_gb", "gpu_torch_peak_gb", "gpu_device_peak_gb"]

    per_sample = (
        stages.groupby(["sample", "stage"], sort=False)
        .agg(wall_s=("wall_s", "sum"), cpu_s=("cpu_s", "sum"), n=("wall_s", "size"), **{name: (name, "max") for name in memory})
        .reset_index()
    )
    per_sample["wall_min"] = per_sample["wall_s"] / 60

    rows = []
    for stage, group in per_sample.groupby("stage", sort=False):
        row = {"stage": stage, "n_samples": len(group)}
        for name in ["wall_min"] + memory:
            row[name + "_median"] = group[name].median()
            row[name + "_min"] = group[name].min()
            row[name + "_max"] = group[name].max()
        per_ln = stages[(stages["stage"] == stage) & stages.get("ln", pd.Series(index=stages.index, dtype=object)).notna()]
        if len(per_ln):
            row["wall_min_per_ln_median"] = per_ln["wall_s"].median() / 60
            row["n_lymph_nodes"] = len(per_ln)
        rows.append(row)
    summary = pd.DataFrame(rows)

    output_dir = output_dir or os.path.join(result_folder, "resources_summary")
    os.makedirs(output_dir, exist_ok=True)
    tables = {"resources_all.csv": stages, "resources_per_sample.csv": per_sample, "resources_summary.csv": summary}
    for name, table in tables.items():
        table.to_csv(os.path.join(output_dir, name), index=False)
    print("Resources of {} samples summarized in {}.".format(stages["sample"].nunique(), output_dir))
    return tables
