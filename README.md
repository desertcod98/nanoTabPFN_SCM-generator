# NanoTabPFN + SCM Dataset Generator

Working implementation of the NanoTabPFN architecture ([paper](https://arxiv.org/abs/2511.03634)) with a custom online SCM (Structural Causal Model) dataset generator.

The whole model is implemented by hand in `model.py`, including both feature/datapoint multi-head attention and LayerNorm. PyTorch's native `scaled_dot_product_attention` and `nn.LayerNorm` are enabled by default for speed, and you can switch to the manual versions by passing `self_implemented=True` to `NanoTabPFN`.

The only parts of the codebase written with AI assistance are the training statistics tracking and benchmarking.py.

## SCM dataset generation

Training works either with a pre-generated `.h5` dataset (`dataset_loader.py`) or online via multi-worker streaming (`dataset_stream.py`).

How each synthetic dataset is generated (`dataset_creator.py`):
- sample a DAG using Growing Network with Redirection (GNR)
- assign a compute function to each non-root node (currently mini-MLPs with random activations from identity, tanh, relu, sigmoid, sin; more to be added)
- propagate Gaussian noise from the roots through the graph, adding noise and normalizing at each node
- sample features X and target nodes y from the graph, then discretize y into classes using multi-node (`y_dim=2`) centroid clustering instead of 1D cuts, so classes don't have a fake linear ordering between them
- number of rows, features and classes are sampled log-uniformly per batch

## Training & results

Training (`train.py`) reads hyperparameters from `train_config.toml` and uses `AdamWScheduleFree`, gradient clipping, and automatic `bfloat16` autocast when supported. Each run writes to its own directory under `runs/<timestamp>[_<run-name>]/` containing `config.json`, TensorBoard event logs, and `last.pt` / `best.pt` (selected by live OpenML-CC18 numeric ROC-AUC).

A 1-hour online run on a Colab L4 with `d_model=192`, `d_k=32`, `mlp_width=384`, `num_blocks=6`, `num_classes=10`, `batch_size=32`, `lr=5e-4`, 2.74M params, bf16:
- ~21.9k steps (~0.70M synthetic datasets, ~170-200 datasets/s)
- Spambase (1000 train / 1000 test):
  - 15m (0.17M datasets): 0.8580 acc / 0.9450 ROC-AUC
  - 30m (0.35M datasets): 0.8740 acc / 0.9572 ROC-AUC
  - 45m (0.53M datasets): 0.8790 acc / 0.9490 ROC-AUC
  - 60m (0.70M datasets): 0.9130 acc / 0.9569 ROC-AUC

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

Evaluate a saved checkpoint on OpenML-CC18 (or diagnose the synthetic prior):

```bash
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
