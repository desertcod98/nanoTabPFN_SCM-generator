import argparse
from pathlib import Path
import torch
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from model import NanoTabPFN


def load_model(weights_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    model = NanoTabPFN(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, device


def predict_and_score(model, device, X_train, X_test, y_train, y_test):
    X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device).unsqueeze(0)
    y_train_t = torch.tensor(y_train, dtype=torch.float32, device=device).unsqueeze(0)
    X_test_t = torch.tensor(X_test, dtype=torch.float32, device=device).unsqueeze(0)

    with torch.no_grad():
        logits = model(X_train_t, y_train_t, X_test_t).squeeze(0)
        logits = logits[:, :int(y_train.max()) + 1]
        probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        preds = logits.argmax(dim=-1).cpu().numpy()

    return accuracy_score(y_test, preds), roc_auc_score(y_test, probs)


def eval_breast_cancer(model, device):
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.5, random_state=0, stratify=y
    )
    acc, auc = predict_and_score(model, device, X_train, X_test, y_train, y_test)
    print(f"Breast Cancer | Accuracy: {acc:.4f} | ROC-AUC: {auc:.4f}")
    return acc, auc


def eval_spambase(model, device, train_size=1000, test_size=1000):
    X, y = fetch_openml("spambase", version=1, as_frame=False, return_X_y=True)
    y = y.astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=train_size, test_size=test_size, random_state=0, stratify=y
    )
    acc, auc = predict_and_score(model, device, X_train, X_test, y_train, y_test)
    print(f"Spambase      | Accuracy: {acc:.4f} | ROC-AUC: {auc:.4f}")
    return acc, auc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=str, default="runs")
    args = parser.parse_args()

    files = sorted(Path(args.runs_dir).rglob("*.pt"))
    if not files:
        print(f"No checkpoints found in '{args.runs_dir}'.")
        raise SystemExit(1)

    for i, f in enumerate(files):
        print(f"{i}: {f}")
    latest_dir = files[-1].parent
    default_ckpt = latest_dir / "best.pt" if (latest_dir / "best.pt").exists() else files[-1]
    choice = input(f"File [{default_ckpt}]: ")
    weights_path = files[int(choice)] if choice else default_ckpt

    model, device = load_model(weights_path)
    eval_breast_cancer(model, device)
    eval_spambase(model, device)
