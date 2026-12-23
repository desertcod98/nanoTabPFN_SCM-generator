import argparse
import os
import random
import time
import tomllib
import torch
from torch import nn
from schedulefree import AdamWScheduleFree

from benchmark import eval_live
from dataset_loader import load_dataset
from model import NanoTabPFN
from tracking import RunTracker
import dataset_creator
import dataset_stream


def save_weights(model, optimizer, config, train_config, path, meta=None):
    model.eval()
    optimizer.eval()
    payload = {
        "config": config,
        "train_config": train_config,
        "state_dict": model.state_dict(),
    }
    if meta is not None:
        payload["meta"] = meta
    torch.save(payload, path)
    print(f"Saved weights to {path}")


def checkpoint_and_eval(
    model, optimizer, model_config, train_config, device, gpu_name, use_bf16,
    tracker, last_path, best_path, best_auc, best_is_last
):
    model.eval()
    optimizer.eval()
    try:
        acc, auc, logloss = eval_live(model, device, max_classes=model_config["num_classes"])
    except Exception as e:
        print(f"Warning: live OpenML eval failed ({type(e).__name__}: {e}) — saving checkpoint anyway.")
        acc = auc = logloss = None
    meta = {
        "step": tracker.step,
        "total_datasets": tracker.total_datasets,
        "elapsed_sec": round(tracker.elapsed, 1),
        "device": str(device),
        "gpu": gpu_name,
        "bf16": use_bf16,
        "train_loss": tracker.current_loss,
        "eval_auc": auc,
        "eval_logloss": logloss,
        "eval_acc": acc,
    }
    if auc is not None and auc > best_auc:
        best_auc = auc
        save_weights(model, optimizer, model_config, train_config, last_path, meta=meta)
        best_path.unlink(missing_ok=True)
        best_is_last = True
    else:
        if best_is_last and last_path.exists():
            last_path.replace(best_path)
            best_is_last = False
        save_weights(model, optimizer, model_config, train_config, last_path, meta=meta)
    return best_auc, best_is_last, acc, auc, logloss


def train_step(
    model, optimizer, criterion, xb, yb, eval_pos, num_classes, device, use_bf16,
    accum_steps=1, do_step=True,
):
    xb = xb.to(device, non_blocking=True)
    yb = yb.to(device, non_blocking=True)
    pos = int(xb.shape[1] * random.uniform(*eval_pos))

    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        logits = model(xb[:, :pos], yb[:, :pos], xb[:, pos:])
        # reshape to make the two tensors comparable
        loss = criterion(logits.reshape(-1, num_classes), yb[:, pos:].long().reshape(-1))
    (loss / accum_steps).backward()

    if not do_step:
        return loss, None
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad()
    return loss, grad_norm


def train(
    model_config,
    train_config,
    dataloader,
    runs_dir="runs",
    run_name=None,
    data_source=None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    # check if device supports native bf16
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    print(f"Using device: {device} ({gpu_name}, bf16 autocast: {use_bf16})")

    num_classes = model_config["num_classes"]
    eval_pos = train_config["eval_pos"]
    grad_accum = train_config.get("grad_accum_steps", 1)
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

    tracker = RunTracker(
        runs_dir=runs_dir,
        run_name=run_name,
        device=device,
        log_every=train_config.get("log_every", 50),
        max_time_sec=max_time_sec,
        grad_accum=grad_accum,
        config={
            "model": {"class": type(model).__name__, "num_params": n_params, **model_config},
            "optimizer": {"class": type(optimizer).__name__, **optimizer.defaults},
            "criterion": type(criterion).__name__,
            "train": {
                **train_config,
                "grad_clip": 1.0,
                "device": str(device),
                "gpu": gpu_name,
                "bf16": use_bf16,
            },
            "data": data_source,
        },
    )
    last_path = tracker.path("last.pt")
    best_path = tracker.path("best.pt")

    model.train()
    optimizer.train()
    last_save_time = time.monotonic()
    best_auc = -1.0
    best_is_last = False

    try:
        for micro_step, (xb, yb) in tracker.iterate(dataloader):
            do_step = (micro_step % grad_accum == 0)
            loss, grad_norm = train_step(
                model, optimizer, criterion, xb, yb, eval_pos, num_classes, device, use_bf16,
                accum_steps=grad_accum, do_step=do_step,
            )
            tracker.record(loss, grad_norm, batch_size=xb.shape[0], do_step=do_step)

            if do_step and max_time_sec and tracker.elapsed >= max_time_sec:
                print(
                    f"\nReached max_time_sec ({max_time_sec}s) at step {tracker.step} "
                    f"({tracker.total_datasets / 1e6:.2f}M datasets)."
                )
                break

            if do_step and time.monotonic() - last_save_time >= save_interval_sec:
                print(
                    f"\n[step {tracker.step} | {tracker.elapsed / 60:.1f}m | "
                    f"{tracker.total_datasets / 1e6:.2f}M datasets]"
                )
                best_auc, best_is_last, acc, auc, logloss = checkpoint_and_eval(
                    model,
                    optimizer,
                    model_config,
                    train_config,
                    device,
                    gpu_name,
                    use_bf16,
                    tracker,
                    last_path,
                    best_path,
                    best_auc,
                    best_is_last,
                )
                if auc is not None:
                    tracker.log_eval(openml_acc=acc, openml_auc=auc, openml_logloss=logloss)
                model.train()
                optimizer.train()
                last_save_time = time.monotonic()
    except KeyboardInterrupt:
        print("Training stopped.")
    finally:
        try:
            tracker.flush(close_pbar=True)
            best_auc, best_is_last, acc, auc, logloss = checkpoint_and_eval(
                model,
                optimizer,
                model_config,
                train_config,
                device,
                gpu_name,
                use_bf16,
                tracker,
                last_path,
                best_path,
                best_auc,
                best_is_last,
            )
            if auc is not None:
                tracker.log_eval(openml_acc=acc, openml_auc=auc, openml_logloss=logloss)
        finally:
            tracker.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="train_config.toml")
    data_group = parser.add_mutually_exclusive_group()
    data_group.add_argument("--online", action="store_true")
    data_group.add_argument("--dataset-path", type=str, default="300k_150x5_2.h5")
    parser.add_argument("--runs-dir", type=str, default="runs")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--max-time-sec", type=float, default=None)
    args = parser.parse_args()

    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)

    if args.max_time_sec is not None:
        cfg["train"]["max_time_sec"] = args.max_time_sec

    batch_size = cfg["train"]["batch_size"]
    if args.online:
        n_cpus = os.cpu_count() or 1
        num_workers = n_cpus if n_cpus <= 4 else n_cpus - 1
        dataloader = dataset_stream.get_loader(
            batch_size, num_workers, max_classes=cfg["model"]["num_classes"]
        )
        data_source = {
            "mode": "online",
            "num_workers": num_workers,
            "prior": dataset_creator.get_prior_config(cfg["model"]["num_classes"]),
        }
    else:
        dataloader = load_dataset(args.dataset_path, batch_size=batch_size)
        data_source = {"mode": "offline", "dataset_path": args.dataset_path}

    train(
        cfg["model"],
        cfg["train"],
        dataloader,
        runs_dir=args.runs_dir,
        run_name=args.run_name,
        data_source=data_source,
    )
