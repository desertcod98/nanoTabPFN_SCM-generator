import argparse
import os
import time
from datetime import datetime
import torch
from torch import nn
from schedulefree import AdamWScheduleFree
from tqdm import tqdm

from dataset_loader import load_dataset
from eval import eval_spambase
from model import NanoTabPFN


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
    d_model,
    d_k,
    mlp_width,
    mlp_depth,
    num_blocks,
    num_classes,
    lr,
    weight_decay,
    batch_size=32,
    eval_pos=0.8,
    dataloader=None,
    dataset_path="300k_150x5_2.h5",
    checkpoint_dir=None,
    save_path=None,
    save_interval_sec=1200,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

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

    model_config = {
        "d_model": d_model,
        "d_k": d_k,
        "mlp_width": mlp_width,
        "mlp_depth": mlp_depth,
        "num_blocks": num_blocks,
        "num_classes": num_classes,
    }
    train_config = {
        "lr": lr,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "eval_pos": eval_pos,
    }

    if dataloader is None:
        dataloader = load_dataset(dataset_path, batch_size=batch_size)

    model = NanoTabPFN(**model_config).to(device)
    optimizer = AdamWScheduleFree(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    model.train()
    optimizer.train()
    last_save_time = time.monotonic()
    best_auc = -1.0
    pbar = tqdm(dataloader, desc="Training", unit="step")

    try:
        for step, (xb, yb) in enumerate(pbar):
            xb, yb = xb.to(device), yb.to(device)

            # allow both values between 0 and 1 and the exact idx
            pos = int(xb.shape[1] * eval_pos) if eval_pos < 1 else int(eval_pos)

            optimizer.zero_grad()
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
    parser.add_argument("--dataset", type=str, default="300k_150x5_2.h5")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-pos", type=float, default=0.8)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    args = parser.parse_args()

    train(
        d_model=96,
        d_k=96 // 4,
        mlp_width=192,
        mlp_depth=2,
        num_blocks=3,
        num_classes=2,
        lr=1e-3,
        weight_decay=0,
        batch_size=args.batch_size,
        eval_pos=args.eval_pos,
        dataset_path=args.dataset,
        checkpoint_dir=args.checkpoint_dir,
    )
