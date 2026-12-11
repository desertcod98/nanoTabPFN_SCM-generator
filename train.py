import time
import torch
from torch import nn
from schedulefree import AdamWScheduleFree
from tqdm import tqdm

from dataset_loader import load_dataset
from model import NanoTabPFN


def save_weights(model, optimizer, path="nanotabpfn.pt", resume_train=False):
    model.eval()
    optimizer.eval()
    torch.save(model.state_dict(), path)
    print(f"Saved weights to {path}")
    if resume_train:
        model.train()
        optimizer.train()


def update_progress(pbar, loss, step, every=50):
    if step % every == 0:
        pbar.set_postfix(loss=f"{loss.item():.4f}")


def train(save_path="nanotabpfn.pt", save_interval_sec=600, num_classes=2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    x, y, metadata = load_dataset()
    B = int(metadata['original_batch_size'][0])

    model = NanoTabPFN(96, 96 // 4, 192, 2, 3, num_classes).to(device)
    optimizer = AdamWScheduleFree(model.parameters(), lr=1e-3, weight_decay=0)
    criterion = nn.CrossEntropyLoss()

    model.train()
    optimizer.train()
    last_save_time = time.monotonic()
    pbar = tqdm(range(0, len(x), B), desc="Training", unit="step")

    try:
        for step, i in enumerate(pbar):
            pos = int(metadata['single_eval_pos'][i])
            xb, yb = x[i:i+B].to(device), y[i:i+B].to(device)

            optimizer.zero_grad()
            logits = model(xb[:, :pos], yb[:, :pos], xb[:, pos:])

            # reshape to make the two tensors comparable
            loss = criterion(logits.reshape(-1, num_classes), yb[:, pos:].long().reshape(-1))
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            update_progress(pbar, loss, step)

            if time.monotonic() - last_save_time >= save_interval_sec:
                save_weights(model, optimizer, save_path, resume_train=True)
                last_save_time = time.monotonic()
    except KeyboardInterrupt:
        print("Training stopped.")
    finally:
        pbar.close()
        save_weights(model, optimizer, save_path, resume_train=False)


if __name__ == "__main__":
    train()
