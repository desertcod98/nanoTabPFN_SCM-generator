import h5py
import torch


def load_dataset(path: str = "300k_150x5_2.h5"):
    with h5py.File(path, "r") as f:

        X = torch.from_numpy(f["X"][:]).float()
        y = torch.from_numpy(f["y"][:])

        metadata = {}

        for key in f.keys():
            if key not in ["X", "y"]:
                metadata[key] = f[key][()]
    return (X, y, metadata)