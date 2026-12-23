"""WRITTEN ASSISTED BY AI"""

from datetime import datetime
import json
import math
from pathlib import Path
import time
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


class AverageMeter:
    """Accumulates scalars or 0-D tensors without per-step GPU sync."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._sum = 0.0
        self.count = 0

    def update(self, value, n=1):
        if value is None:
            return
        if isinstance(value, torch.Tensor):
            value = value.detach().float()
        self._sum = self._sum + value * n
        self.count += n

    @property
    def sum(self) -> float:
        return self._sum.item() if isinstance(self._sum, torch.Tensor) else float(self._sum)

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count > 0 else 0.0


class MetricWindow:
    """Tracks a group of AverageMeters over a logging window."""

    def __init__(self):
        self.meters: dict[str, AverageMeter] = {}

    def update(self, n=1, **values):
        for name, value in values.items():
            if name not in self.meters:
                self.meters[name] = AverageMeter()
            self.meters[name].update(value, n=n)

    @property
    def count(self) -> int:
        return next(iter(self.meters.values())).count if self.meters else 0

    def reset(self):
        for meter in self.meters.values():
            meter.reset()


class RunTracker:
    """Owns progress bar, windowed stats, run folder, and TensorBoard logging."""

    def __init__(
        self,
        runs_dir="runs",
        run_name=None,
        device=None,
        log_every=50,
        max_time_sec=None,
        config=None,
        grad_accum=1,
    ):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"{ts}_{run_name}" if run_name else ts
        self.run_dir = Path(runs_dir) / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        print(f"Run directory: {self.run_dir}")

        if config is not None:
            (self.run_dir / "config.json").write_text(
                json.dumps(config, indent=2, default=str), encoding="utf-8"
            )

        self.device = device
        self.log_every = log_every
        self.max_time_sec = max_time_sec
        self.grad_accum = grad_accum
        self.writer = SummaryWriter(log_dir=str(self.run_dir))

        self.step = 0
        self.total_datasets = 0
        self.last_loss = None
        self._start_time = time.monotonic()
        self._t_iter = time.perf_counter()
        self._wait_sec = 0.0
        self._window = MetricWindow()
        self._pbar = None

    def path(self, filename: str) -> Path:
        return self.run_dir / filename

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self._start_time

    @property
    def current_loss(self):
        if self._window.count > 0 and "loss" in self._window.meters:
            return self._window.meters["loss"].avg
        return self.last_loss

    def iterate(self, dataloader):
        self._pbar = tqdm(desc="Training", unit="step", initial=self.step)
        self._t_iter = time.perf_counter()
        for micro_step, batch in enumerate(dataloader, start=1):
            self._wait_sec = time.perf_counter() - self._t_iter
            yield micro_step, batch
            self._t_iter = time.perf_counter()

    def record(self, loss, grad_norm, batch_size, do_step=True):
        wall_sec = time.perf_counter() - self._t_iter
        self.total_datasets += batch_size
        self._window.update(
            loss=loss,
            grad_norm=grad_norm,
            datasets=batch_size,
            wait_sec=self._wait_sec,
            wall_sec=wall_sec,
        )
        if do_step:
            self.step += 1
            if self._pbar is not None:
                self._pbar.update(1)
            if self.step % self.log_every == 0:
                self.flush()

    def flush(self, close_pbar=False):
        if self._window.count > 0:
            avg_loss = self._window.meters["loss"].avg
            self.last_loss = avg_loss
            avg_grad = self._window.meters["grad_norm"].avg
            wall_sec = max(self._window.meters["wall_sec"].sum, 1e-9)
            wait_pct = (self._window.meters["wait_sec"].sum / wall_sec) * 100.0
            opt_steps = self._window.meters["grad_norm"].count or (self._window.count / self.grad_accum)
            step_per_sec = opt_steps / wall_sec
            ds_per_sec = self._window.meters["datasets"].sum / wall_sec
            ds_str = (
                f"{self.total_datasets / 1e6:.2f}M"
                if self.total_datasets >= 100_000
                else f"{self.total_datasets / 1e3:.1f}k"
            )

            metrics = {
                "train/loss": avg_loss,
                "train/grad_norm": avg_grad,
                "perf/step_per_sec": step_per_sec,
                "perf/datasets_per_sec": ds_per_sec,
                "perf/data_wait_pct": wait_pct,
                "datasets": self.total_datasets,
            }
            postfix = {
                "ds": ds_str,
                "loss": f"{avg_loss:.4f}",
                "grad": f"{avg_grad:.2f}",
                "step/s": f"{step_per_sec:.1f}",
                "ds/s": f"{ds_per_sec:.0f}",
                "wait": f"{wait_pct:.0f}%",
            }
            if self.device is not None and self.device.type == "cuda":
                try:
                    gpu_util = torch.cuda.utilization(self.device)
                    metrics["perf/gpu_util_pct"] = gpu_util
                    postfix["gpu"] = f"{gpu_util}%"
                except Exception:
                    pass
                vram_gb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
                metrics["perf/vram_gb"] = vram_gb
                postfix["vram"] = f"{vram_gb:.1f}G"
            if self.max_time_sec:
                postfix["t"] = f"{self.elapsed / 60:.0f}/{self.max_time_sec / 60:.0f}m"

            if self._pbar is not None:
                self._pbar.set_postfix(postfix)
            self._write_scalars(metrics)
            self._window.reset()

        if close_pbar and self._pbar is not None:
            self._pbar.close()
            self._pbar = None

    def log_eval(self, **scores):
        metrics = {f"eval/{k}": v for k, v in scores.items()}
        metrics["datasets"] = self.total_datasets
        self._write_scalars(metrics)

    def _write_scalars(self, metrics: dict):
        for key, value in metrics.items():
            if isinstance(value, torch.Tensor):
                value = value.item()
            if isinstance(value, (int, float)) and math.isfinite(value):
                self.writer.add_scalar(key, value, self.step)
        self.writer.flush()

    def close(self):
        self.flush(close_pbar=True)
        self.writer.close()
