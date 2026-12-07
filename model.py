import torch
from torch import nn
from utils import normalize


class NanoTabPFN(nn.Module):
    def __init__(self, embedding_size):
        super().__init__()
        self.embedding_size = embedding_size
        self.feature_encoder = FeatureEncoder(embedding_size)
        self.target_encoder = TargetEncoder(embedding_size)

    def forward(self, X_train: torch.Tensor, Y_train: torch.Tensor, X_test: torch.Tensor) -> torch.Tensor:
       X_embeddings = self.feature_encoder(X_train, X_test) 
       Y_embeddings = self.target_encoder(Y_train, X_test.shape[1])


class FeatureEncoder(nn.Module):
    def __init__(self, embedding_size):
        super().__init__()
        self.linear = nn.Linear(1, embedding_size)

    def forward(self, X_train: torch.Tensor, X_test: torch.Tensor) -> torch.Tensor:
        X_train_mean = X_train.mean(dim=1, keepdim=True)
        X_train_std = X_train.std(dim=1, keepdim=True)
        X_train_normalized = (X_train - X_train_mean) / (X_train_std + 1e-8)
        X_test_normalized = (X_test - X_train_mean) / (X_train_std + 1e-8)
        # X_normalized has shape (batch_size, n_datapoints, n_columns), 
        # linear weight matrix has shape (embedding_size, 1)
        # output needs (batch_size, n_datapoints, n_columns, embedding_size)

        # TODO maybe clip big outliers after normalization 
        return self.linear(torch.cat([X_train_normalized, X_test_normalized], dim=1).unsqueeze(-1))

class TargetEncoder(nn.Module):
    def __init__(self, embedding_size):
        super().__init__()
        self.linear = nn.Linear(1, embedding_size)

    def forward(self, Y_train: torch.Tensor, Y_test_size: torch.Size) -> torch.Tensor:
        Y_train_mean = Y_train.float().mean(dim=1, keepdim=True)

        padding = Y_train_mean.expand(-1, Y_test_size)
        return self.linear(torch.cat([Y_train, padding], dim=1).unsqueeze(-1))