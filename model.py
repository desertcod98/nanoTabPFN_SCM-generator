import torch
from torch import nn
from utils import normalize


class NanoTabPFN(nn.Module):
    def __init__(self, embedding_size):
        self.embedding_size = embedding_size

    def forward(self, X_train: torch.Tensor, Y_train: torch.Tensor, X_test: torch.Tensor) -> torch.Tensor:
        pass
    
    def feature_encode(X_train: torch.Tensor, X_test: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            normalize(X_train),
            normalize(X_test),
        )

    def target_encode(Y_train: torch.Tensor, Y_test_length: torch.Tensor) -> torch.Tensor:
        padding = torch.full((Y_test_length), Y_train.float().mean(),
                              device=Y_train.device, dtype=Y_train.dtype)
        return torch.concat([Y_train, padding]) 
        