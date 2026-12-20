import argparse
import os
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

def save_weights(model, optimizer, config, train_config, path="nanotabpfn.pt"):
    model.eval()
    optimizer.eval()
    torch.save({
        "config": config,
        "train_config": train_config,
        "state_dict": model.state_dict(),
    }, path)
    print(f"Saved weights to {path}")


def update_progress(pbar, loss, step, every=50):
    if step % every == 0:
        pbar.set_postfix(loss=f"{loss.item():.4f}")


def train(
    model_config,
    train_config,
    dataloader,
    checkpoint_dir="checkpoint",
    save_path=None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # check if device supports bf16
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    print(f"Using device: {device} (bf16 autocast: {use_bf16})")

    if save_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"nanotabpfn_{timestamp}.pt"
        if checkpoint_dir is not None:
            os.makedirs(checkpoint_dir, exist_ok=True)
            save_path = os.path.join(checkpoint_dir, filename)
        else:
            save_path = filename

    last_path = save_path.replace(".pt", "_last.pt")
    best_path = save_path.replace(".pt", "_best.pt")

    num_classes = model_config["num_classes"]
    eval_pos = train_config["eval_pos"]
    save_interval_sec = train_config["save_interval_sec"]

    model = NanoTabPFN(**model_config).to(device)
    optimizer = AdamWScheduleFree(
        model.parameters(),
        lr=train_config["lr"],
        weight_decay=train_config["weight_decay"],
    )
    criterion = nn.CrossEntropyLoss()

    model.train()
    optimizer.train()
    last_save_time = time.monotonic()
    best_auc = -1.0
    pbar = tqdm(dataloader, desc="Training", unit="step")

    try:
        for step, (xb, yb) in enumerate(pbar):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            # allow both values between 0 and 1 and the exact idx
            pos = int(xb.shape[1] * eval_pos) if eval_pos < 1 else int(eval_pos)

            optimizer.zero_grad()
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(xb[:, :pos], yb[:, :pos], xb[:, pos:])
                # reshape to make the two tensors comparable
                loss = criterion(logits.reshape(-1, num_classes), yb[:, pos:].long().reshape(-1))
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            update_progress(pbar, loss, step)

            if time.monotonic() - last_save_time >= save_interval_sec:
                save_weights(model, optimizer, model_config, train_config, last_path)
                _, auc = eval_spambase(model, device)
                if auc > best_auc:
                    best_auc = auc
                    save_weights(model, optimizer, model_config, train_config, best_path)
                model.train()
                optimizer.train()
                last_save_time = time.monotonic()
    except KeyboardInterrupt:
        print("Training stopped.")
    finally:
        pbar.close()
        save_weights(model, optimizer, model_config, train_config, last_path)
        _, auc = eval_spambase(model, device)
        if auc > best_auc:
            save_weights(model, optimizer, model_config, train_config, best_path)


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
