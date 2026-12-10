import torch
from torch import nn
from utils import normalize


class NanoTabPFN(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.feature_encoder = FeatureEncoder(d_model)
        self.target_encoder = TargetEncoder(d_model)

    def forward(self, X_train: torch.Tensor, Y_train: torch.Tensor, X_test: torch.Tensor) -> torch.Tensor:
        X_embeddings = self.feature_encoder(X_train, X_test) 
        Y_embeddings = self.target_encoder(Y_train, X_test.shape[1])
        Y_embeddings_unsqueezed = torch.unsqueeze(Y_embeddings, 2)
        embeddings = torch.cat([X_embeddings, Y_embeddings_unsqueezed], dim=2)
class FeatureAttention(nn.Module):
    def __init__(self, d_model, d_k):
        super().__init__()
        if d_model % d_k != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by d_k ({d_k})")
        self.d_k = d_k
        self.n_heads = d_model//d_k
        self.d_model = d_model

        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.w0 = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        # x has dimension (B, R, C, d_model)
        q = self.wq(x)
        k = self.wk(x)
        v = self.wv(x)

        B = x.shape[0]
        R = x.shape[1]
        C = x.shape[2]

        # split in different heads
        q = q.view(B, R, C, self.n_heads, self.d_k)
        q = q.transpose(2, 3)

        k = k.view(B, R, C, self.n_heads, self.d_k)
        k = k.transpose(2, 3)

        # q has dim (B, R, h, C, d_k)
        # k.transpose(-2, -1) has dim (B, R, h, d_k, C)
        # scores has dim (B, R, h, C, C)
        scores = torch.softmax(q @ k.transpose(-2, -1) / self.d_k ** 0.5, dim=-1)

        
        v = v.view(B, R, C, self.n_heads, self.d_k)
        v = v.transpose(2, 3)
        # v has dim (B, R, h, C, d_k)

        updates = scores @ v
        # updates has dim (B, R, h, C, d_k)
        updates = updates.transpose(2, 3)

        # for view after transpose we need continuous as indexes do not match order in memory
        updates = updates.contiguous().view(B, R, C, self.d_model)
        return x + self.w0(updates)

class FeatureEncoder(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.linear = nn.Linear(1, d_model)

    def forward(self, X_train: torch.Tensor, X_test: torch.Tensor) -> torch.Tensor:
        X_train_mean = X_train.mean(dim=1, keepdim=True)
        X_train_std = X_train.std(dim=1, keepdim=True)
        X_train_normalized = (X_train - X_train_mean) / (X_train_std + 1e-8)
        X_test_normalized = (X_test - X_train_mean) / (X_train_std + 1e-8)
        # X_normalized has shape (batch_size, n_datapoints, n_columns), 
        # linear weight matrix has shape (d_model, 1)
        # output needs (batch_size, n_datapoints, n_columns, d_model)

        # TODO maybe clip big outliers after normalization 
        return self.linear(torch.cat([X_train_normalized, X_test_normalized], dim=1).unsqueeze(-1))

class TargetEncoder(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.linear = nn.Linear(1, d_model)

    def forward(self, Y_train: torch.Tensor, Y_test_size: torch.Size) -> torch.Tensor:
        Y_train_mean = Y_train.float().mean(dim=1, keepdim=True)

        padding = Y_train_mean.expand(-1, Y_test_size)
        return self.linear(torch.cat([Y_train, padding], dim=1).unsqueeze(-1))