import time

import numpy as np
import pandas as pd
import pytest
import torch

from hist3d.helper.monitor import (
    RESOURCES_FILE,
    ResourceMonitor,
    monitored,
    summarize_resources,
)


@pytest.mark.unit
def test_nested_stages_record_time_and_the_inner_peak_ram():
    monitor = ResourceMonitor(interval=0.05, gpu=False)
    with monitor.stage("outer"):
        with monitor.stage("inner", ln="ln_0"):
            block = np.ones(400 * 1024**2 // 8)  # 400 MB, held long enough to be sampled
            time.sleep(0.3)
            del block
        time.sleep(0.1)
    monitor.close()
    records = {record["stage"]: record for record in monitor.records}
    assert set(records) == {"outer", "inner"}
    inner, outer = records["inner"], records["outer"]
    assert inner["ln"] == "ln_0" and inner["depth"] == 1 and outer["depth"] == 0
    assert inner["status"] == "ok" and inner["wall_s"] >= 0.3 and outer["wall_s"] >= inner["wall_s"]
    assert inner["ram_peak_gb"] - inner["ram_start_gb"] > 0.3
    # The enclosing stage also accounts for what its inner stage used
    assert outer["ram_peak_gb"] >= inner["ram_peak_gb"]


@pytest.mark.unit
def test_a_failing_stage_is_recorded_and_the_error_propagates():
    monitor = ResourceMonitor(interval=0.05, gpu=False)
    with pytest.raises(RuntimeError):
        with monitor.stage("failing"):
            raise RuntimeError("boom")
    monitor.close()
    assert monitor.records[0]["status"] == "failed"


@pytest.mark.unit
def test_monitored_without_a_monitor_does_nothing():
    with monitored(None, "anything", ln="ln_0") as stage:
        assert stage is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_gpu_peak_is_per_stage():
    monitor = ResourceMonitor(interval=0.05)
    with monitor.stage("big"):
        tensor = torch.empty(512 * 1024**2, dtype=torch.uint8, device="cuda")  # 0.5 GB
        del tensor
        torch.cuda.empty_cache()
    with monitor.stage("small"):
        tensor = torch.empty(16 * 1024**2, dtype=torch.uint8, device="cuda")
        del tensor
        torch.cuda.empty_cache()
    monitor.close()
    big, small = monitor.records
    assert big["gpu_torch_peak_gb"] >= 0.5
    assert small["gpu_torch_peak_gb"] < 0.1  # the peak of the previous stage was reset


@pytest.mark.unit
def test_save_and_summarize_over_samples(tmp_path):
    for sample, scale in [("A", 1.0), ("B", 3.0)]:
        monitor = ResourceMonitor(gpu=False)
        monitor.records = [
            {
                "stage": "full_pipeline",
                "status": "ok",
                "wall_s": 600 * scale,
                "cpu_s": 1.0,
                "ram_peak_gb": 10 * scale,
                "gpu_torch_peak_gb": np.nan,
                "gpu_device_peak_gb": np.nan,
            },
            {
                "stage": "ln_reg",
                "ln": "ln_0",
                "status": "ok",
                "wall_s": 60 * scale,
                "cpu_s": 1.0,
                "ram_peak_gb": 2 * scale,
                "gpu_torch_peak_gb": np.nan,
                "gpu_device_peak_gb": np.nan,
            },
            {
                "stage": "ln_reg",
                "ln": "ln_1",
                "status": "ok",
                "wall_s": 120 * scale,
                "cpu_s": 1.0,
                "ram_peak_gb": 4 * scale,
                "gpu_torch_peak_gb": np.nan,
                "gpu_device_peak_gb": np.nan,
            },
        ]
        monitor.save(str(tmp_path / sample / "full_pipeline" / RESOURCES_FILE), sample=sample)
    tables = summarize_resources(str(tmp_path))
    per_sample = tables["resources_per_sample.csv"].set_index(["sample", "stage"])
    assert per_sample.loc[("A", "ln_reg"), "wall_s"] == 180  # summed over the lymph nodes
    assert per_sample.loc[("B", "ln_reg"), "ram_peak_gb"] == 12  # maxed over the lymph nodes
    summary = tables["resources_summary.csv"].set_index("stage")
    assert summary.loc["full_pipeline", "wall_min_median"] == pytest.approx(20.0)
    assert summary.loc["ln_reg", "n_lymph_nodes"] == 4
    assert pd.isna(summary.loc["full_pipeline", "n_lymph_nodes"])
    assert (tmp_path / "resources_summary" / "resources_summary.csv").exists()
