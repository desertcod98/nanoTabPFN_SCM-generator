import h5py
import torch
from torch.utils.data import DataLoader, TensorDataset


def load_dataset(path: str = "300k_150x5_2.h5", batch_size: int = 32):
    with h5py.File(path, "r") as f:
        X = torch.from_numpy(f["X"][:]).float()
        y = torch.from_numpy(f["y"][:])
    return DataLoader(TensorDataset(X, y), batch_size=batch_size)