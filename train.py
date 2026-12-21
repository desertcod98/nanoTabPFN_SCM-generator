import argparse
import os
import random
import time
import tomllib
from datetime import datetime
import torch
from torch import nn
from schedulefree import AdamWScheduleFree
from tqdm import tqdm

from dataset_loader import load_dataset
from eval import eval_spambase
from model import NanoTabPFN
import dataset_stream


def get_checkpoint_paths(checkpoint_dir, save_path):
    if save_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"nanotabpfn_{timestamp}.pt"
        if checkpoint_dir is not None:
            os.makedirs(checkpoint_dir, exist_ok=True)
            save_path = os.path.join(checkpoint_dir, filename)
        else:
            save_path = filename
    return save_path.replace(".pt", "_last.pt"), save_path.replace(".pt", "_best.pt")


def save_weights(model, optimizer, config, train_config, path="nanotabpfn.pt"):
    model.eval()
    optimizer.eval()
    torch.save({
        "config": config,
        "train_config": train_config,
        "state_dict": model.state_dict(),
    }, path)
    print(f"Saved weights to {path}")


def checkpoint_and_eval(
    model, optimizer, model_config, train_config, device, last_path, best_path, best_auc
):
    save_weights(model, optimizer, model_config, train_config, last_path)
    _, auc = eval_spambase(model, device)
    if auc > best_auc:
        best_auc = auc
        save_weights(model, optimizer, model_config, train_config, best_path)
    return best_auc


def make_stats(device):
    return {
        "steps": 0,
        "datasets": 0,
        "loss_sum": torch.zeros((), device=device),
        "grad_sum": torch.zeros((), device=device),
        "wait_sec": 0.0,
        "wall_sec": 0.0,
    }


def record_step(stats, loss, grad_norm, batch_size, wait_sec, wall_sec):
    stats["steps"] += 1
    stats["datasets"] += batch_size
    stats["loss_sum"] += loss.detach()
    stats["grad_sum"] += grad_norm.detach()
    stats["wait_sec"] += wait_sec
    stats["wall_sec"] += wall_sec


def update_progress(pbar, stats, device, elapsed_sec, max_time_sec):
    n = stats["steps"]
    avg_loss = (stats["loss_sum"] / n).item()
    avg_grad = (stats["grad_sum"] / n).item()
    wait_pct = (stats["wait_sec"] / max(stats["wall_sec"], 1e-9)) * 100.0
    ds_per_sec = stats["datasets"] / max(stats["wall_sec"], 1e-9)

    postfix = {
        "loss": f"{avg_loss:.4f}",
        "grad": f"{avg_grad:.2f}",
        "wait": f"{wait_pct:.0f}%",
        "ds/s": f"{ds_per_sec:.0f}",
    }
    if device.type == "cuda":
        try:
            postfix["gpu"] = f"{torch.cuda.utilization(device)}%"
        except Exception:
            pass
        vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        postfix["vram"] = f"{vram_gb:.1f}G"
    if max_time_sec:
        postfix["t"] = f"{elapsed_sec / 60:.0f}/{max_time_sec / 60:.0f}m"
    pbar.set_postfix(postfix)

    stats["steps"] = 0
    stats["datasets"] = 0
    stats["loss_sum"].zero_()
    stats["grad_sum"].zero_()
    stats["wait_sec"] = 0.0
    stats["wall_sec"] = 0.0


def train_step(model, optimizer, criterion, xb, yb, eval_pos, num_classes, device, use_bf16):
    xb = xb.to(device, non_blocking=True)
    yb = yb.to(device, non_blocking=True)
    pos = int(xb.shape[1] * random.uniform(*eval_pos))

    optimizer.zero_grad()
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        logits = model(xb[:, :pos], yb[:, :pos], xb[:, pos:])
        # reshape to make the two tensors comparable
        loss = criterion(logits.reshape(-1, num_classes), yb[:, pos:].long().reshape(-1))
    loss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss, grad_norm


def train(
    model_config,
    train_config,
    dataloader,
    checkpoint_dir="checkpoint",
    save_path=None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # check if device supports native bf16
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    print(f"Using device: {device} (bf16 autocast: {use_bf16})")

    last_path, best_path = get_checkpoint_paths(checkpoint_dir, save_path)

    num_classes = model_config["num_classes"]
    eval_pos = train_config["eval_pos"]
    save_interval_sec = train_config["save_interval_sec"]
    max_time_sec = train_config.get("max_time_sec")

    model = NanoTabPFN(**model_config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params / 1e6:.2f}M")
    optimizer = AdamWScheduleFree(
        model.parameters(),
        lr=train_config["lr"],
        weight_decay=train_config["weight_decay"],
        warmup_steps=300
    )
    criterion = nn.CrossEntropyLoss()

    model.train()
    optimizer.train()
    train_start_time = time.monotonic()
    last_save_time = train_start_time
    best_auc = -1.0
    total_datasets = 0
    log_every = 50
    stats = make_stats(device)
    pbar = tqdm(dataloader, desc="Training", unit="step")

    try:
        t_iter = time.perf_counter()
        for step, (xb, yb) in enumerate(pbar, start=1):
            wait_sec = time.perf_counter() - t_iter

            loss, grad_norm = train_step(
                model, optimizer, criterion, xb, yb, eval_pos, num_classes, device, use_bf16
            )

            t_end = time.perf_counter()
            record_step(stats, loss, grad_norm, xb.shape[0], wait_sec, t_end - t_iter)
            total_datasets += xb.shape[0]
            t_iter = t_end

            elapsed = time.monotonic() - train_start_time
            if step % log_every == 0:
                update_progress(pbar, stats, device, elapsed, max_time_sec)

            if max_time_sec and elapsed >= max_time_sec:
                print(f"\nReached max_time_sec ({max_time_sec}s) at step {step} ({total_datasets / 1e6:.2f}M datasets).")
                break

            if time.monotonic() - last_save_time >= save_interval_sec:
                print(f"\n[step {step} | {elapsed / 60:.1f}m | {total_datasets / 1e6:.2f}M datasets]")
                best_auc = checkpoint_and_eval(
                    model, optimizer, model_config, train_config, device, last_path, best_path, best_auc
                )
                model.train()
                optimizer.train()
                last_save_time = time.monotonic()
                t_iter = time.perf_counter()
    except KeyboardInterrupt:
        print("Training stopped.")
    finally:
        pbar.close()
        checkpoint_and_eval(
            model, optimizer, model_config, train_config, device, last_path, best_path, best_auc
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="train_config.toml")
    data_group = parser.add_mutually_exclusive_group()
    data_group.add_argument("--online", action="store_true")
    data_group.add_argument("--dataset-path", type=str, default="300k_150x5_2.h5")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoint")
    args = parser.parse_args()

    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)

    batch_size = cfg["train"]["batch_size"]
    if args.online:
        n_cpus = os.cpu_count() or 1
        num_workers = n_cpus if n_cpus <= 4 else n_cpus - 1
        dataloader = dataset_stream.get_loader(
            batch_size, num_workers, max_classes=cfg["model"]["num_classes"]
        )
    else:
        dataloader = load_dataset(args.dataset_path, batch_size=batch_size)

    train(cfg["model"], cfg["train"], dataloader, checkpoint_dir=args.checkpoint_dir)
