import torch
from torch import nn
import torch.nn.functional as F


class NanoTabPFN(nn.Module):
    def __init__(self, d_model, d_k, mlp_width, mlp_depth, num_blocks, num_classes, self_implemented=False):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.feature_encoder = FeatureEncoder(d_model)
        self.target_encoder = TargetEncoder(d_model, num_classes)
        self.blocks = nn.ModuleList([
            NanoTabPFNBlock(d_model, d_k, mlp_width, mlp_depth, self_implemented=self_implemented)
            for _ in range(num_blocks)
        ])
        self.decoder = MLP(d_model, mlp_width, 2, mlp_output_width=num_classes)

    def forward(self, X_train: torch.Tensor, Y_train: torch.Tensor, X_test: torch.Tensor) -> torch.Tensor:
        single_eval_pos = X_train.shape[1]
        X_embeddings = self.feature_encoder(X_train, X_test) 
        Y_embeddings = self.target_encoder(Y_train, X_test.shape[1])
        Y_embeddings_unsqueezed = torch.unsqueeze(Y_embeddings, 2)
        embeddings = torch.cat([X_embeddings, Y_embeddings_unsqueezed], dim=2)
        for block in self.blocks:
            embeddings = block(embeddings, single_eval_pos)
        return self.decoder(embeddings[:, single_eval_pos:, -1, :])

class NanoTabPFNBlock(nn.Module):
    def __init__(self, d_model, d_k, mlp_width, mlp_depth, self_implemented=False):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.feature_attention = FeatureAttention(d_model, d_k, self_implemented=self_implemented)
        self.datapoint_attention = DatapointAttention(d_model, d_k, self_implemented=self_implemented)
        self.mlp = MLP(d_model, mlp_width, mlp_depth)

        eps = 1e-5
        Norm = LayerNorm if self_implemented else nn.LayerNorm
        self.norm1 = Norm(d_model, eps=eps)
        self.norm2 = Norm(d_model, eps=eps)
        self.norm3 = Norm(d_model, eps=eps)
        

    def forward(self, x, single_eval_pos):
        x = self.norm1(x + self.feature_attention(x))
        x = self.norm2(x + self.datapoint_attention(x, single_eval_pos))
        return self.norm3(x + self.mlp(x))


class LayerNorm(nn.Module):
    def __init__(self, d_model, eps):
        super().__init__()        
        self.weight = nn.Parameter(torch.ones((d_model)))
        self.bias = nn.Parameter(torch.zeros((d_model)))
        self.eps = eps

    def forward(self, x):
        means = torch.mean(x, dim=-1, keepdim=True)
        variances = torch.var(x, dim=-1, keepdim=True, unbiased=False)

        x_cap = (x - means) / torch.sqrt(variances + self.eps)

        return x_cap * self.weight + self.bias
        
class MLP(nn.Module):
    def __init__(self, d_model, mlp_width, mlp_depth, mlp_output_width = None):
        super().__init__()
        first_layer = nn.Linear(d_model, mlp_width)
        output_layer = nn.Linear(mlp_width, mlp_output_width or d_model)

        hidden_layers = []
        for i in range(mlp_depth - 2):
            hidden_layers += [nn.Linear(mlp_width, mlp_width), nn.GELU()]
        
        self.sequential = nn.Sequential(
            first_layer,
            nn.GELU(),
            *hidden_layers,
            output_layer
        )

    def forward(self, x):
        return self.sequential(x)

class FeatureAttention(nn.Module):
    def __init__(self, d_model, d_k, self_implemented=False):
        super().__init__()
        if d_model % d_k != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by d_k ({d_k})")
        self.d_k = d_k
        self.n_heads = d_model//d_k
        self.d_model = d_model
        self.self_implemented = self_implemented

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

        if self.self_implemented:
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
        else:
            # PyTorch wants 4D (batch, h, seq, d_k) to benefit from Flash Attention
            # merge B and R into batch -> (B*R, h, C, d_k)
            q = q.view(B * R, C, self.n_heads, self.d_k).transpose(1, 2)
            k = k.view(B * R, C, self.n_heads, self.d_k).transpose(1, 2)
            v = v.view(B * R, C, self.n_heads, self.d_k).transpose(1, 2)
            updates = F.scaled_dot_product_attention(q, k, v)
            # restore (B, R, C, d_model)
            updates = updates.transpose(1, 2).contiguous().view(B, R, C, self.d_model)

        return self.w0(updates)

class DatapointAttention(nn.Module):
    def __init__(self, d_model, d_k, self_implemented=False):
        super().__init__()
        if d_model % d_k != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by d_k ({d_k})")
        self.d_k = d_k
        self.n_heads = d_model//d_k
        self.d_model = d_model
        self.self_implemented = self_implemented

        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.w0 = nn.Linear(d_model, d_model, bias=False)

    # as the test rows never have to show their value to any other row,
    # we just do not compute their K and V
    # we also pass single_eval_pos as it can change with each forward run
    def forward(self, x, single_eval_pos):  
        # x has dimension (B, R, C, d_model)
        B = x.shape[0]
        R = x.shape[1]
        C = x.shape[2]

        x_train = x[:, :single_eval_pos]
        
        q = self.wq(x)
        k = self.wk(x_train)
        v = self.wv(x_train)

        if self.self_implemented:
            # split in different heads
            q = q.view(B, R, C, self.n_heads, self.d_k)
            q = q.transpose(1, 3)

            k = k.view(B, single_eval_pos, C, self.n_heads, self.d_k)
            k = k.transpose(1, 3)

            # q has dim (B, h, C, R, d_k)
            # k.transpose(-2, -1) has dim (B, h, C, d_k, single_eval_pos)
            # scores has dim (B, h, C, R, single_eval_pos)
            scores = torch.softmax(q @ k.transpose(-2, -1) / self.d_k ** 0.5, dim=-1)

            v = v.view(B, single_eval_pos, C, self.n_heads, self.d_k)
            v = v.transpose(1, 3)
            # v has dim (B, h, C, single_eval_pos, d_k)

            updates = scores @ v
            # updates has dim (B, h, C, R, d_k)
            updates = updates.transpose(1, 3)

            # for view after transpose we need continuous as indexes do not match order in memory
            updates = updates.contiguous().view(B, R, C, self.d_model)
        else:
            # PyTorch wants 4D (batch, h, seq, d_k) to benefit from Flash Attention
            # move C next to B with permute, then merge into (B*C, h, R/S, d_k)
            q = q.view(B, R, C, self.n_heads, self.d_k).permute(0, 2, 3, 1, 4).reshape(B * C, self.n_heads, R, self.d_k)
            k = k.view(B, single_eval_pos, C, self.n_heads, self.d_k).permute(0, 2, 3, 1, 4).reshape(B * C, self.n_heads, single_eval_pos, self.d_k)
            v = v.view(B, single_eval_pos, C, self.n_heads, self.d_k).permute(0, 2, 3, 1, 4).reshape(B * C, self.n_heads, single_eval_pos, self.d_k)
            updates = F.scaled_dot_product_attention(q, k, v)
            # unmerge (B, C) and permute back to (B, R, C, d_model)
            updates = updates.view(B, C, self.n_heads, R, self.d_k).permute(0, 3, 1, 2, 4).contiguous().view(B, R, C, self.d_model)

        return self.w0(updates)

class FeatureEncoder(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.linear = nn.Linear(1, d_model)

    def forward(self, X_train: torch.Tensor, X_test: torch.Tensor) -> torch.Tensor:
        X_train_mean = X_train.mean(dim=1, keepdim=True)
        X_train_std = X_train.std(dim=1, keepdim=True)
        X_train_normalized = (X_train - X_train_mean) / (X_train_std + 1e-5)
        X_test_normalized = (X_test - X_train_mean) / (X_train_std + 1e-5)
        # X_normalized has shape (batch_size, n_datapoints, n_columns), 
        # linear weight matrix has shape (d_model, 1)
        # output needs (batch_size, n_datapoints, n_columns, d_model)

        x = torch.cat([X_train_normalized, X_test_normalized], dim=1)
        x = torch.nan_to_num(x, nan=0.0).clip(-100, 100)    
        return self.linear(x.unsqueeze(-1))

# in DatapointAttention every row (train and test) attends only to the train rows, with no positional
# encoding, so initially the only way to tell a train row from a test one is the value in the y column.
# the NanoTabPFN paper uses a linear embedding on scalar y and fills test targets with mean(y_train):
# for binary classification {0, 1} the mean is 0.5 so test rows are easy to recognize, while in
# multiclass (e.g. {0, 1, 2}) the mean is 1 and collides with class 1, so in the first block the model
# can't distinguish test rows from class-1 train rows.
#
# a linear embedding also puts all classes on a 1D line, so weighted averages in attention can mix
# unrelated classes (e.g. 0.5*c0 + 0.5*c2 = c1). TargetEncoder learns a separate embedding per class
# plus one for the special test token (idea taken from TabICL: https://github.com/soda-inria/tabicl).
class TargetEncoder(nn.Module):
    def __init__(self, d_model, num_classes):
        super().__init__()
        self.num_classes = num_classes
        # rows 0..num_classes-1 embed class labels; row num_classes is the test special token
        self.table = nn.Parameter(torch.randn(num_classes + 1, d_model))

    def forward(self, Y_train: torch.Tensor, Y_test_size: int) -> torch.Tensor:
        train_emb = self.table[Y_train.long()]
        test_emb = self.table[self.num_classes].expand(Y_train.shape[0], Y_test_size, -1)
        return torch.cat([train_emb, test_emb], dim=1)