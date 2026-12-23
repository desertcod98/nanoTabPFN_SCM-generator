# NanoTabPFN + SCM Dataset Generator

Working implementation of the NanoTabPFN architecture ([paper](https://arxiv.org/abs/2511.03634)) with a custom online SCM (Structural Causal Model) dataset generator.

The whole model is implemented by hand in `model.py`, including both feature/datapoint multi-head attention and LayerNorm. PyTorch's native `scaled_dot_product_attention` and `nn.LayerNorm` are enabled by default for speed, and you can switch to the manual versions by passing `self_implemented=True` to `NanoTabPFN`.

The only parts of the codebase written with AI assistance are the training statistics tracking (`tracking.py`) and `benchmark.py`.

## Differences from standard nanoTabPFN

- **Online SCM prior** (`dataset_creator.py`, `dataset_stream.py`): generates synthetic datasets on the fly via multi-worker streaming instead of relying only on the pre-generated `.h5` dump (offline `.h5` loading is still supported via `dataset_loader.py`).
- **Lookup-table `TargetEncoder` (borrowed from TabICL)**: replaces the scalar linear projection + `mean(y_train)` test placeholder with learned per-class embeddings, a dedicated test token, and random class-slot permutation per batch so low class indices don't hog the gradients.
- **Centroid class discretization**: uses multi-node (2 as of now) centroid clustering instead of 1D cuts so classes don't inherit a fake linear ordering.
- **Scaled-up data & model regime**: `2.75M` params (`d=192`, 6 blocks, up to 10 classes) trained on variable-size batches (`80–512` rows, `3–45` features) with gradient accumulation and `bfloat16` autocast.
- **Optional manual attention & LayerNorm**: pass `self_implemented=True` to `NanoTabPFN` to use the hand-written implementations instead of PyTorch's native ops.

## SCM dataset generator

How each synthetic dataset is generated (`dataset_creator.py`):
- sample a DAG using Growing Network with Redirection (GNR), placing root nodes first so fewer roots end up disconnected
- assign a compute function to each non-root node, randomly chosen between mini-MLPs (random activation from `identity, tanh, relu, sigmoid, sin`) and random decision trees (some kept noise-free to produce discrete/step-like features)
- sample root values from Gaussian noise (or discrete buckets for a small fraction of roots) and propagate through the graph, normalizing and adding per-dataset log-uniform noise at each node
- apply random exponential warping (`exp(±a·x)`) to a subset of feature columns to get skewed distributions and outliers
- sample features `X` and non-root target nodes `y` from the graph, then discretize `y` into classes using 2-node centroid clustering
- number of rows, features and classes are sampled log-uniformly per batch

## Experiments & training results

Training (`train.py`) reads hyperparameters from `train_config.toml` and uses `AdamWScheduleFree`, gradient clipping, optional gradient accumulation, and automatic `bfloat16` autocast when supported. Each run writes to its own directory under `runs/<timestamp>[_<run-name>]/` containing `config.json`, TensorBoard event logs, and `last.pt` / `best.pt` (selected by live OpenML-CC18 numeric ROC-AUC).

Latest run (~2h45m on a Colab L4, 2.75M params, ~25.8k optimizer steps with `batch_size=8 × grad_accum=4`, ~0.83M synthetic datasets), evaluated on **TabArena-v0.1** (33 classification datasets with ≤100 features and ≤10 classes: 9 numeric + 24 mixed, 5-fold stratified CV, max 1000 rows):

| Model | ROC-AUC | LogLoss | Acc | Mean Rank | vs XGB (W/T/L) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TabPFN-v2 | 0.8467 | 0.3111 | 0.8674 | 1.21 | 31/0/2 |
| RandomForest (200 trees, default) | 0.8248 | 0.3682 | 0.8557 | 3.12 | 22/0/11 |
| **NanoTabPFN (this repo, single forward pass)** | **0.8207** | **0.3681** | **0.8384** | **3.09** | **18/0/15** |
| XGBoost (200 trees, default) | 0.8112 | 0.5028 | 0.8467 | 3.55 | — |
| LogisticRegression (default) | 0.7939 | 0.3987 | 0.8325 | 4.03 | 13/0/20 |
| Dummy (prior) | 0.5000 | 0.5644 | 0.7328 | 6.00 | 0/0/33 |

<details>
<summary>Model, training &amp; prior details</summary>

- **Model** (`2.75M` params): embedding dim `192`, 6 attention heads (`d_k=32`), MLP width `384` (2 layers), 6 transformer blocks, up to 10 classes, lookup-table `TargetEncoder` with a dedicated test token.
- **Training**: `AdamWScheduleFree`, `lr=2e-3`, 300 warmup steps, `weight_decay=0`, `batch_size=8` with `4` gradient accumulation steps (effective batch 32), gradient clip `1.0`, `bf16` autocast, random train/test split ratio in `[0.2, 0.9]`.
- **Prior** (`dataset_creator.py`):
  - **Dataset size** (log-uniform per batch): `80–512` rows, `3–45` features, `2–10` classes.
  - **DAG structure**: total nodes up to `1.2×` (`n_features + 2` target nodes) to limit unobserved latent nodes; `10–25%` root nodes (placed first so fewer roots end up disconnected); target nodes are never roots; GNR edge redirection probability `0.3` and geometric parent count (`p=0.5`).
  - **Node functions**: mini-MLPs (hidden width `2×` input size, random activation from `identity/tanh/relu/sigmoid/sin`) and random decision trees (max depth `2`; `20%` of trees have no added noise so they produce clean step-like/discrete values).
  - **Distributions & noise**: `15%` of roots are discrete buckets (`2–20` unique values) instead of Gaussian; per-dataset Gaussian node noise sampled log-uniformly in `[0.05, 0.25]`; `30%` of feature columns get exponential warping `exp(±a·x)` with `a` in `[0.3, 1.5]` (clamped to `[-6, 6]`) for skewed tails and outliers; `2` target nodes clustered into classes via centroids.

</details>

### Iteration notes

A short log of the main changes I tried (this is my first project like this, so some choices were trial-and-error and I didn't always run clean before/after ablations):

- **Centroid class discretization**: chosen from the start instead of 1D cuts. No before/after benchmark on this one.
- **Adding decision trees & shrinking the DAG**: my first MLP+trees run had way too many latent nodes (graph up to `4×` the feature count, fixed `0.1` noise) and training loss got stuck around `1.1`. Shrinking the graph (up to `1.2×` features, shallower depth-2 trees) immediately dropped the loss to `~0.48` and reached `0.9348` live OpenML-8 AUC (`0.9175` on CC18-19 numeric).
- **Lookup-table `TargetEncoder`**: this actually hurt live OpenML (`0.9348 → 0.929` AUC) even though training loss went down. My guess is that with more capacity it started overfitting the toy prior, though I'm not 100% sure. Either I need more regularization or a prior closer to real data.
- **Making the prior less smooth**: after seeing the drop above, I added variable per-dataset noise (`[0.05, 0.25]`), some discrete roots and noise-free trees, exponential warping for heavier tails/outliers, and forced target nodes to never be roots. Live OpenML-8 jumped to `0.9404` AUC and LogLoss dropped from `0.467` to `0.428` in the same 1h budget.
- **Scaling rows (`80–512`) and features (`3–45`)**: had to switch from `batch_size=32` to `8 × 4` gradient accumulation to fit on an colab L4, which made training slower (~2h45m for 0.83M datasets), but pushed live OpenML-8 to `0.9412` AUC (`0.411` LogLoss) and gave the TabArena numbers above. Categorical features are still not modeled in the prior at all (just transformed into integers at eval time).

## Usage

Install dependencies and run online training:

```bash
pip install -r requirements.txt
python train.py --online --run-name baseline
```

Monitor training curves and compare runs with TensorBoard:

```bash
tensorboard --logdir runs
```

For offline training, download the original nanoTabPFN prior data dump from [Figshare](https://figshare.com/s/63fc1ada93e42e388e63):

```bash
curl -L -o 300k_150x5_2.h5 "[https://ndownloader.figshare.com/files/58932628?private_link=63fc1ada93e42e388e63](https://ndownloader.figshare.com/files/58932628?private_link=63fc1ada93e42e388e63)"
python train.py --dataset-path 300k_150x5_2.h5
```

Evaluate a saved checkpoint on OpenML-CC18 / TabArena-v0.1 (or diagnose the synthetic prior):

```bash
python benchmark.py openml --suite tabarena
python benchmark.py openml --numeric-only
python benchmark.py prior
```

## References

Official repository: https://github.com/automl/nanoTabPFN

Paper ([PDF](https://arxiv.org/pdf/2511.03634)):

```bibtex
@article{pfefferle2025nanotabpfn,
  title={nanoTabPFN: A Lightweight and Educational Reimplementation of TabPFN},
  author={Pfefferle, Alexander and Hog, Johannes and Purucker, Lennart and Hutter, Frank},
  journal={arXiv preprint arXiv:2511.03634},
  year={2025}
}
```
