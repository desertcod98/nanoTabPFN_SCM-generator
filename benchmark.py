"""Lightweight benchmark for NanoTabPFN:
  1) `openml` — OpenML-CC18 small datasets (<=2000 rows, <=100 feat, <=10 classes)
                with cached baseline scores so baselines are computed only once.
  2) `prior`  — Synthetic SCM datasets from dataset_creator.py compared against
                XGBoost / RF / LogReg / Dummy (at normal N and large N) to
                estimate irreducible Bayes error and inspect prior difficulty.

Usage:
  python benchmark.py openml                         # latest checkpoint in runs/
  python benchmark.py openml runs/<run>/best.pt      # specific checkpoint
  python benchmark.py openml --baselines-only        # only compute/show baselines
  python benchmark.py openml --numeric-only          # only purely numeric CC18 datasets
  python benchmark.py openml --suite tabarena --numeric-only  # TabArena-v0.1 numeric datasets
  python benchmark.py openml --suite tabarena        # all 33 TabArena-v0.1 classification datasets
  python benchmark.py openml --numeric-only --with-tabpfn v2  # also benchmark & cache TabPFN v2
  python benchmark.py openml --numeric-only --no-baselines  # NanoTabPFN only (fast)
  python benchmark.py openml --max-rows 2000         # raise row cap (e.g. on GPU)
  python benchmark.py prior                          # latest checkpoint on prior
  python benchmark.py prior --baselines-only         # diagnose prior without a model
  python benchmark.py prior --baselines-only --n-datasets 30 --large-n 10000
                                                     # asymptotic Bayes-error check at large N
  python benchmark.py <openml|prior> --refresh       # ignore cache and recompute baselines
"""

import argparse
from datetime import datetime
import hashlib
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import fetch_openml
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler

import dataset_creator
from distributions import log_uniform_int
from model import NanoTabPFN

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


CACHE_DIR = Path("bench_cache")

# Curated OpenML-CC18 (study 99) small classification datasets:
# <= 2000 rows, <= 100 features, <= 10 classes.
OPENML_CC18_NUMERIC = [
    11,     # balance-scale
    14,     # mfeat-fourier
    15,     # breast-w
    16,     # mfeat-karhunen
    18,     # mfeat-morphological
    22,     # mfeat-zernike
    37,     # diabetes
    54,     # vehicle
    458,    # analcatdata_authorship
    1049,   # pc4
    1050,   # pc3
    1063,   # kc2
    1068,   # pc1
    1462,   # banknote-authentication
    1464,   # blood-transfusion-service-center
    1494,   # qsar-biodeg
    1510,   # wdbc
    40982,  # steel-plates-fault
    40994,  # climate-model-simulation-crashes
]

OPENML_CC18_MIXED = [
    23,     # cmc
    29,     # credit-approval
    31,     # credit-g
    50,     # tic-tac-toe
    188,    # eucalyptus
    469,    # analcatdata_dmft
    1480,   # ilpd
    40975,  # car
]

# TabArena-v0.1 (OpenML study 457) classification datasets with <=100 features and <=10 classes.
TABARENA_NUMERIC = [
    46913,  # blood-transfusion-service-center (N=748, F=4, K=2)
    46921,  # diabetes (N=768, F=8, K=2)
    46929,  # GiveMeSomeCredit (N=150000, F=10, K=2)
    46930,  # hazelnut-spread-contaminant-detection (N=2400, F=30, K=2)
    46932,  # heloc (N=10459, F=23, K=2)
    46941,  # maternal_health_risk (N=1014, F=6, K=3)
    46950,  # polish_companies_bankruptcy (N=5910, F=64, K=2)
    46962,  # taiwanese_bankruptcy_prediction (N=6819, F=94, K=2)
    46979,  # jm1 (N=10885, F=21, K=2)
]

TABARENA_MIXED = [
    46905,  # Amazon_employee_access (N=32769, F=9, K=2)
    46906,  # anneal (N=898, F=38, K=5)
    46910,  # bank-marketing (N=45211, F=13, K=2)
    46911,  # Bank_Customer_Churn (N=10000, F=10, K=2)
    46915,  # churn (N=5000, F=19, K=2)
    46916,  # coil2000_insurance_policies (N=9822, F=85, K=2)
    46918,  # credit-g (N=1000, F=20, K=2)
    46919,  # credit_card_clients_default (N=30000, F=23, K=2)
    46920,  # customer_satisfaction_in_airline (N=129880, F=21, K=2)
    46922,  # Diabetes130US (N=71518, F=47, K=2)
    46924,  # E-CommereShippingData (N=10999, F=10, K=2)
    46927,  # Fitness_Club (N=1500, F=6, K=2)
    46935,  # HR_Analytics_Job_Change_of_Data_Scientists (N=19158, F=12, K=2)
    46937,  # in_vehicle_coupon_recommendation (N=12684, F=24, K=2)
    46938,  # Is-this-a-good-customer (N=1723, F=13, K=2)
    46940,  # Marketing_Campaign (N=2240, F=25, K=2)
    46947,  # online_shoppers_intention (N=12330, F=17, K=2)
    46952,  # qsar-biodeg (N=1054, F=41, K=2)
    46955,  # SDSS17 (N=78053, F=11, K=3)
    46956,  # seismic-bumps (N=2584, F=15, K=2)
    46958,  # splice (N=3190, F=60, K=3)
    46960,  # students_dropout_and_academic_success (N=4424, F=36, K=3)
    46963,  # website_phishing (N=1353, F=9, K=3)
    46969,  # NATICUSdroid (N=7491, F=86, K=2)
]

SUITES = {
    "cc18": ("OpenML-CC18", OPENML_CC18_NUMERIC, OPENML_CC18_MIXED),
    "tabarena": ("TabArena-v0.1", TABARENA_NUMERIC, TABARENA_MIXED),
}

# Fast, diverse purely-numeric subset used for live eval during training (train.py)
OPENML_LIVE_NUMERIC = [
    11,     # balance-scale (3 cls)
    18,     # mfeat-morphological (10 cls)
    37,     # diabetes (2 cls)
    54,     # vehicle (4 cls)
    1462,   # banknote-authentication (2 cls)
    1494,   # qsar-biodeg (2 cls)
    1510,   # wdbc (2 cls)
    40982,  # steel-plates-fault (7 cls)
]

_LIVE_FOLDS_CACHE = {}


# ---------------------------------------------------------------------------
# NanoTabPFN wrapper & baselines
# ---------------------------------------------------------------------------

class NanoTabPFNClassifier:
    """Minimal sklearn-like wrapper around NanoTabPFN with chunked test inference."""

    def __init__(self, model, device, max_classes, test_chunk_size=256):
        self.model = model
        self.device = device
        self.max_classes = max_classes
        self.test_chunk_size = test_chunk_size

    def fit(self, X, y):
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        if len(self.classes_) > self.max_classes:
            raise ValueError(
                f"Dataset has {len(self.classes_)} classes, model supports {self.max_classes}"
            )
        self.X_train_ = torch.as_tensor(X, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.y_train_ = torch.as_tensor(y_idx, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self

    def predict_proba(self, X):
        k = len(self.classes_)
        X_t = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(X_t), self.test_chunk_size):
                x_chunk = X_t[start:start + self.test_chunk_size].unsqueeze(0)
                logits = self.model(self.X_train_, self.y_train_, x_chunk).squeeze(0)[:, :k]
                chunks.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(chunks, axis=0)


def load_nanotabpfn(weights_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = NanoTabPFN(**cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    meta = ckpt.get("meta")
    if meta:
        parts = [
            f"step={meta['step']}",
            f"{meta['total_datasets'] / 1e6:.2f}M ds",
            f"{meta['elapsed_sec'] / 60:.1f}m",
            meta.get("gpu", meta.get("device", "?")),
        ]
        if meta.get("train_loss") is not None:
            parts.append(f"train_loss={meta['train_loss']:.4f}")
        if meta.get("eval_auc") is not None:
            parts.append(f"live_auc={meta['eval_auc']:.4f}")
        print(f"Checkpoint meta: {' | '.join(parts)}")
    return NanoTabPFNClassifier(model, device, max_classes=cfg["num_classes"]), device


def _run_timestamp(run_dir: Path) -> float:
    m = re.match(r"^(\d{8}_\d{6})", run_dir.name)
    if m:
        return datetime.strptime(m.group(1), "%Y%m%d_%H%M%S").timestamp()
    return max(p.stat().st_mtime for p in run_dir.glob("*.pt"))


def find_checkpoint(checkpoint_arg, runs_dir="runs"):
    if checkpoint_arg:
        path = Path(checkpoint_arg)
        if not path.exists():
            raise SystemExit(f"Checkpoint not found: {path}")
        return path
    run_dirs = sorted(
        {p.parent for p in Path(runs_dir).rglob("*.pt")},
        key=_run_timestamp,
    )
    if not run_dirs:
        raise SystemExit(f"No checkpoints found in '{runs_dir}'. Pass a path or --baselines-only.")
    latest = run_dirs[-1]
    # train.py keeps best.pt only when an earlier ckpt beat last.pt; otherwise last.pt IS best.
    for name in ("best.pt", "last.pt"):
        if (latest / name).exists():
            return latest / name
    return sorted(latest.glob("*.pt"))[-1]


def make_baselines(seed):
    models = {
        "Dummy": lambda: DummyClassifier(strategy="prior"),
        "LogReg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=200, random_state=seed, n_jobs=-1
        ),
    }
    if HAS_XGBOOST:
        models["XGBoost"] = lambda: XGBClassifier(
            n_estimators=200,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
        )
    else:
        print("Note: xgboost not installed (`pip install xgboost`) — skipping XGBoost.")
    return models


# ---------------------------------------------------------------------------
# Shared evaluation & scoring helpers
# ---------------------------------------------------------------------------

def fit_predict_and_score(model_fn, X_train, y_train, X_test, y_test, n_classes):
    """Fit model on contiguous train labels, return (auc, logloss, acc)."""
    present = np.unique(y_train)
    if len(present) < 2:
        full_proba = np.zeros((len(y_test), n_classes), dtype=np.float64)
        full_proba[:, present[0]] = 1.0
    else:
        le = LabelEncoder()
        y_tr_enc = le.fit_transform(y_train)
        clf = model_fn()
        clf.fit(X_train, y_tr_enc)
        proba = clf.predict_proba(X_test)
        full_proba = np.zeros((len(y_test), n_classes), dtype=np.float64)
        for col_idx, orig_cls in enumerate(le.classes_):
            full_proba[:, int(orig_cls)] = proba[:, col_idx]

    # Calibrated probabilities for log-loss
    p = np.clip(full_proba, 1e-7, 1.0 - 1e-7)
    p /= p.sum(axis=1, keepdims=True)

    ll = float(log_loss(y_test, p, labels=np.arange(n_classes)))
    acc = float(accuracy_score(y_test, full_proba.argmax(axis=1)))

    # Macro OvR ROC-AUC over classes present in y_test (equals binary ROC-AUC when K=2)
    aucs = []
    for c in range(n_classes):
        y_bin = (y_test == c).astype(int)
        if 0 < y_bin.sum() < len(y_bin):
            aucs.append(roc_auc_score(y_bin, full_proba[:, c]))
    auc = float(np.mean(aucs)) if aucs else float("nan")
    return auc, ll, acc


def _to_cat_strings(col_arr):
    """Convert a 1D column of any dtype to strings, normalizing missing values."""
    out = np.empty(len(col_arr), dtype=object)
    for i, v in enumerate(col_arr):
        if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
            out[i] = "__MISSING__"
        else:
            s = str(v)
            out[i] = "__MISSING__" if s in ("", "?", "nan", "NaN", "None", "<NA>") else s
    return out


def preprocess_fold(X_train, X_test, cat_cols):
    """Fit imputation/encoding strictly on X_train to prevent leakage."""
    X_tr = X_train
    X_te = X_test
    n_cols = X_tr.shape[1]
    cat_cols_sorted = sorted(cat_cols)
    num_cols = [c for c in range(n_cols) if c not in cat_cols]

    out_tr = np.empty((len(X_tr), n_cols), dtype=np.float32)
    out_te = np.empty((len(X_te), n_cols), dtype=np.float32)

    if num_cols:
        imp = SimpleImputer(strategy="median")
        tr_num = np.asarray(X_tr[:, num_cols], dtype=np.float64)
        te_num = np.asarray(X_te[:, num_cols], dtype=np.float64)
        all_nan = np.isnan(tr_num).all(axis=0)
        if all_nan.any():
            tr_num[:, all_nan] = 0.0
            te_num[:, all_nan] = 0.0
        out_tr[:, num_cols] = imp.fit_transform(tr_num)
        out_te[:, num_cols] = imp.transform(te_num)

    if cat_cols_sorted:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        tr_cat = np.column_stack([_to_cat_strings(X_tr[:, c]) for c in cat_cols_sorted])
        te_cat = np.column_stack([_to_cat_strings(X_te[:, c]) for c in cat_cols_sorted])
        out_tr[:, cat_cols_sorted] = enc.fit_transform(tr_cat)
        out_te[:, cat_cols_sorted] = enc.transform(te_cat)

    return np.nan_to_num(out_tr, nan=0.0), np.nan_to_num(out_te, nan=0.0)


def load_cache(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_cache(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Mode 1: OpenML-CC18 benchmark
# ---------------------------------------------------------------------------

def load_openml_dataset(data_id, max_rows, seed, n_retries=3):
    for attempt in range(n_retries):
        try:
            bunch = fetch_openml(data_id=data_id, as_frame=True, parser="liac-arff")
            break
        except Exception:
            if attempt == n_retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    name = bunch.details["name"]
    df = bunch.data
    if any(isinstance(dt, pd.SparseDtype) for dt in df.dtypes):
        df = df.sparse.to_dense()

    cols = []
    cat_cols = set()
    for i in range(df.shape[1]):
        s = df.iloc[:, i]
        if pd.api.types.is_numeric_dtype(s.dtype) and not pd.api.types.is_bool_dtype(s.dtype):
            cols.append(s.to_numpy(dtype=np.float64, na_value=np.nan))
        else:
            cat_cols.add(i)
            cols.append(s.to_numpy(dtype=object, na_value=None))

    X = np.column_stack(cols)
    y = LabelEncoder().fit_transform(np.asarray(bunch.target).astype(str))

    if max_rows and len(y) > max_rows:
        X, _, y, _ = train_test_split(
            X, y, train_size=max_rows, stratify=y, random_state=seed
        )
    return name, X, y, cat_cols


def eval_openml_model(model_fn, X, y, cat_cols, n_folds, seed):
    n_classes = int(y.max()) + 1
    n_splits = min(n_folds, int(np.bincount(y).min()))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aucs, lls, accs = [], [], []
    for tr_idx, te_idx in skf.split(X, y):
        X_tr, X_te = preprocess_fold(X[tr_idx], X[te_idx], cat_cols)
        auc, ll, acc = fit_predict_and_score(
            model_fn, X_tr, y[tr_idx], X_te, y[te_idx], n_classes
        )
        aucs.append(auc)
        lls.append(ll)
        accs.append(acc)
    return {
        "auc": float(np.nanmean(aucs)),
        "logloss": float(np.mean(lls)),
        "acc": float(np.mean(accs)),
    }


def print_openml_summary(dataset_ids, meta, results, model_order, suite_label="OpenML-CC18"):
    # Compute mean rank by ROC-AUC (1 = best)
    ranks = {m: [] for m in model_order}
    for did in dataset_ids:
        scores = [(m, results[did][m]["auc"]) for m in model_order if m in results[did]]
        scores.sort(key=lambda kv: -kv[1])
        for rank_idx, (m, _) in enumerate(scores, start=1):
            ranks[m].append(rank_idx)

    print(f"\n=== {suite_label} Summary ({len(dataset_ids)} datasets) ===")
    header = f"{'Model':<16} {'ROC-AUC':>9} {'LogLoss':>9} {'Acc':>9} {'Rank':>7}"
    if "XGBoost" in model_order:
        header += f" {'vs XGB (W/T/L)':>16}"
    print(header)
    print("-" * len(header))

    for m in model_order:
        aucs = [results[d][m]["auc"] for d in dataset_ids if m in results[d]]
        lls = [results[d][m]["logloss"] for d in dataset_ids if m in results[d]]
        accs = [results[d][m]["acc"] for d in dataset_ids if m in results[d]]
        line = (
            f"{m:<16} {np.mean(aucs):>9.4f} {np.mean(lls):>9.4f} "
            f"{np.mean(accs):>9.4f} {np.mean(ranks[m]):>7.2f}"
        )
        if "XGBoost" in model_order:
            if m == "XGBoost":
                line += f" {'—':>16}"
            else:
                w = t = l = 0
                for d in dataset_ids:
                    if m in results[d] and "XGBoost" in results[d]:
                        diff = results[d][m]["auc"] - results[d]["XGBoost"]["auc"]
                        if abs(diff) < 1e-4:
                            t += 1
                        elif diff > 0:
                            w += 1
                        else:
                            l += 1
                line += f" {f'{w}/{t}/{l}':>16}"
        print(line)

    # Compact per-dataset table (ROC-AUC)
    print("\nPer-dataset ROC-AUC:")
    cols = "".join(f" {m[:10]:>10}" for m in model_order)
    print(f"{'ID':>5} {'Dataset':<28} {'N':>4} {'F':>3} {'K':>2}{cols}")
    for d in dataset_ids:
        info = meta[d]
        vals = "".join(f" {results[d][m]['auc']:>10.4f}" for m in model_order if m in results[d])
        print(
            f"{d:>5} {info['name'][:28]:<28} {info['n_rows']:>4} "
            f"{info['n_features']:>3} {info['n_classes']:>2}{vals}"
        )


def eval_live(model, device, max_classes=10, n_folds=3, max_rows=1000, seed=0):
    """Fast NanoTabPFN-only eval on a numeric OpenML-CC18 subset (for train.py)."""
    cache_key = (n_folds, max_rows, seed)
    if cache_key not in _LIVE_FOLDS_CACHE:
        prepared = []
        for did in OPENML_LIVE_NUMERIC:
            name, X, y, cat_cols = load_openml_dataset(did, max_rows, seed)
            n_classes = int(y.max()) + 1
            n_splits = min(n_folds, int(np.bincount(y).min()))
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            folds = []
            for tr_idx, te_idx in skf.split(X, y):
                X_tr, X_te = preprocess_fold(X[tr_idx], X[te_idx], cat_cols)
                folds.append((X_tr, y[tr_idx], X_te, y[te_idx]))
            prepared.append((did, name, n_classes, folds))
        _LIVE_FOLDS_CACHE[cache_key] = prepared

    clf = NanoTabPFNClassifier(model, device, max_classes=max_classes)
    aucs, lls, accs = [], [], []
    n_used = 0
    for _, _, n_classes, folds in _LIVE_FOLDS_CACHE[cache_key]:
        if n_classes > max_classes:
            continue
        n_used += 1
        f_aucs, f_lls, f_accs = [], [], []
        for X_tr, y_tr, X_te, y_te in folds:
            auc, ll, acc = fit_predict_and_score(
                lambda: clf, X_tr, y_tr, X_te, y_te, n_classes
            )
            f_aucs.append(auc)
            f_lls.append(ll)
            f_accs.append(acc)
        aucs.append(float(np.nanmean(f_aucs)))
        lls.append(float(np.mean(f_lls)))
        accs.append(float(np.mean(f_accs)))

    mean_auc = float(np.mean(aucs))
    mean_ll = float(np.mean(lls))
    mean_acc = float(np.mean(accs))
    print(
        f"OpenML live ({n_used} numeric) | "
        f"ROC-AUC: {mean_auc:.4f} | LogLoss: {mean_ll:.4f} | Acc: {mean_acc:.4f}"
    )
    return mean_acc, mean_auc, mean_ll


def make_tabpfn_baseline(version="v2"):
    """Return (label, lazy_factory) for official TabPFNClassifier (instantiated once)."""
    v = version.lower().strip()
    label = "TabPFN" if v in ("latest", "default") else f"TabPFN-{v}"
    holder = {}

    def get_clf():
        if "clf" not in holder:
            try:
                from tabpfn import TabPFNClassifier
            except ModuleNotFoundError as e:
                if e.name == "tabpfn":
                    raise SystemExit("tabpfn not installed. Run: pip install tabpfn")
                raise

            if v in ("latest", "default"):
                holder["clf"] = TabPFNClassifier()
            elif hasattr(TabPFNClassifier, "create_default_for_version"):
                from tabpfn.constants import ModelVersion
                vmap = {
                    "v2": "V2",
                    "v2.5": "V2_5",
                    "v2_5": "V2_5",
                    "v2.6": "V2_6",
                    "v2_6": "V2_6",
                    "v3": "V3",
                    "v3.5": "V3_5",
                    "v3_5": "V3_5",
                    "v3.5_fast": "V3_5_FAST",
                }
                attr = vmap.get(v, v.upper().replace(".", "_"))
                if not hasattr(ModelVersion, attr):
                    avail = [a for a in dir(ModelVersion) if a.startswith("V")]
                    raise SystemExit(
                        f"Unknown TabPFN version '{version}'. Available: {avail}"
                    )
                holder["clf"] = TabPFNClassifier.create_default_for_version(
                    getattr(ModelVersion, attr)
                )
            elif v == "v2":
                holder["clf"] = TabPFNClassifier()
            else:
                raise SystemExit(
                    f"Installed tabpfn does not support selecting version '{version}'."
                )
        return holder["clf"]

    return label, get_clf


def run_openml(args):
    if args.baselines_only and args.no_baselines:
        raise SystemExit("Cannot use both --baselines-only and --no-baselines.")

    suite_label, numeric_ids, mixed_ids = SUITES[args.suite]
    dataset_ids = list(numeric_ids)
    if not args.numeric_only:
        dataset_ids += mixed_ids

    baselines = {} if args.no_baselines else make_baselines(args.seed)
    if args.with_tabpfn and not args.no_baselines:
        tpfn_label, tpfn_fn = make_tabpfn_baseline(args.with_tabpfn)
        baselines[tpfn_label] = tpfn_fn
    cache_path = CACHE_DIR / f"openml_{args.suite}_f{args.folds}_r{args.max_rows}_s{args.seed}.json"
    cache = {} if args.refresh else load_cache(cache_path)
    cache.setdefault("meta", {})
    cache.setdefault("scores", {})

    pfn_clf = None
    if not args.baselines_only:
        ckpt_path = find_checkpoint(args.checkpoint, args.runs_dir)
        pfn_clf, device = load_nanotabpfn(ckpt_path)
        print(f"NanoTabPFN checkpoint: {ckpt_path} (device: {device})")

    results = {}
    meta = {}
    eval_ids = []
    skipped = 0
    cache_dirty = False
    t0 = time.perf_counter()

    for idx, did in enumerate(dataset_ids, start=1):
        key = str(did)
        cached_scores = cache["scores"].setdefault(key, {})
        missing_baselines = [m for m in baselines if m not in cached_scores]

        if (
            pfn_clf is not None
            and key in cache["meta"]
            and cache["meta"][key]["n_classes"] > pfn_clf.max_classes
        ):
            skipped += 1
            continue

        need_data = bool(missing_baselines) or (pfn_clf is not None) or (key not in cache["meta"])
        if need_data:
            name, X, y, cat_cols = load_openml_dataset(did, args.max_rows, args.seed)
            cache["meta"][key] = {
                "name": name,
                "n_rows": int(X.shape[0]),
                "n_features": int(X.shape[1]),
                "n_classes": int(y.max()) + 1,
            }
            cache_dirty = True

        if pfn_clf is not None and cache["meta"][key]["n_classes"] > pfn_clf.max_classes:
            skipped += 1
            continue

        meta[did] = cache["meta"][key]
        eval_ids.append(did)
        status = f"[{idx:>2}/{len(dataset_ids)}] {meta[did]['name']} ({did})"

        if missing_baselines:
            print(f"{status} — computing baselines: {', '.join(missing_baselines)}")
            for m in missing_baselines:
                cached_scores[m] = eval_openml_model(
                    baselines[m], X, y, cat_cols, args.folds, args.seed
                )
            cache_dirty = True
            save_cache(cache_path, cache)
        elif args.no_baselines:
            print(f"{status} — running NanoTabPFN")
        else:
            print(f"{status} — baselines cached" + (", running NanoTabPFN" if pfn_clf else ""))

        results[did] = {m: cached_scores[m] for m in baselines if m in cached_scores}
        if pfn_clf is not None:
            results[did]["NanoTabPFN"] = eval_openml_model(
                lambda: pfn_clf, X, y, cat_cols, args.folds, args.seed
            )

    if cache_dirty:
        save_cache(cache_path, cache)

    if skipped:
        print(f"\nSkipped {skipped} datasets with >{pfn_clf.max_classes} classes.")

    # Auto-include any previously cached TabPFN columns if present on all evaluated datasets
    extra_cached = []
    if not args.no_baselines and eval_ids:
        all_cached_keys = sorted(
            {k for d in eval_ids for k in cache["scores"].get(str(d), {})}
        )
        for k in all_cached_keys:
            if k not in baselines and all(k in cache["scores"].get(str(d), {}) for d in eval_ids):
                extra_cached.append(k)
                for d in eval_ids:
                    results[d][k] = cache["scores"][str(d)][k]

    model_order = (
        list(baselines.keys())
        + extra_cached
        + (["NanoTabPFN"] if pfn_clf is not None else [])
    )
    print_openml_summary(eval_ids, meta, results, model_order, suite_label=suite_label)
    print(f"\nDone in {time.perf_counter() - t0:.1f}s (baseline cache: {cache_path})")


# ---------------------------------------------------------------------------
# Mode 2: Prior Bayes-error diagnostic
# ---------------------------------------------------------------------------

def has_shared_ancestor(dag, x_indices, y_indices):
    """Exact check for whether X and Y can be marginally dependent in the SCM."""
    ancestors = []
    for i, parents in enumerate(dag):
        anc = {i}
        for p in parents:
            anc.update(ancestors[p])
        ancestors.append(anc)
    x_anc = set().union(*(ancestors[i] for i in x_indices))
    y_anc = set().union(*(ancestors[i] for i in y_indices))
    return not x_anc.isdisjoint(y_anc)


def sample_prior_suite(n_datasets, max_classes, large_n, seed, eval_pos_range=(0.2, 0.9)):
    """Deterministically generate synthetic SCM tasks (+ large-N view of the same SCM)."""
    py_state = random.getstate()
    torch_state = torch.random.get_rng_state()
    random.seed(seed)
    torch.manual_seed(seed)

    suite = []
    try:
        while len(suite) < n_datasets:
            n_features = log_uniform_int(*dataset_creator.N_FEATURES_RANGE)
            n_rows = log_uniform_int(*dataset_creator.N_ROWS_RANGE)
            n_classes = log_uniform_int(2, max_classes)
            total_rows = max(n_rows, large_n) if large_n > 0 else n_rows

            dag = dataset_creator.generate_DAG_with_GNR(n_features, dataset_creator.Y_DIM)
            functions = dataset_creator.generate_compute_functions(dag)
            full = dataset_creator.generate_dataset(dag, functions, total_rows)
            x_idx, y_idx = dataset_creator.sample_xy_indices(dag, n_features, dataset_creator.Y_DIM)

            y_disc = dataset_creator.discretize_y(full[:, y_idx], n_classes)
            if y_disc is None:
                continue

            X_full = dataset_creator.warp_features(full[:, x_idx]).numpy().astype(np.float32)
            y_full = y_disc.numpy().astype(np.int64)
            pos = max(n_classes, int(n_rows * random.uniform(*eval_pos_range)))
            pos = min(pos, n_rows - 1)

            suite.append({
                "X_small": X_full[:n_rows],
                "y_small": y_full[:n_rows],
                "pos": pos,
                "X_large": X_full if large_n > 0 else None,
                "y_large": y_full if large_n > 0 else None,
                "n_classes": n_classes,
                "connected": has_shared_ancestor(dag, x_idx, y_idx),
            })
    finally:
        random.setstate(py_state)
        torch.random.set_rng_state(torch_state)

    return suite


def prior_fingerprint(n_datasets, max_classes, large_n, seed):
    src = Path(dataset_creator.__file__).read_bytes()
    h = hashlib.sha256(src).hexdigest()[:12]
    return f"{h}_n{n_datasets}_c{max_classes}_L{large_n}_s{seed}"


def run_prior(args):
    baselines = make_baselines(args.seed)
    pfn_clf = None
    max_classes = args.max_classes
    if not args.baselines_only:
        ckpt_path = find_checkpoint(args.checkpoint, args.runs_dir)
        pfn_clf, device = load_nanotabpfn(ckpt_path)
        max_classes = pfn_clf.max_classes
        print(f"NanoTabPFN checkpoint: {ckpt_path} (device: {device})")

    t0 = time.perf_counter()
    print(f"Generating {args.n_datasets} synthetic SCM datasets (seed={args.seed}, large_n={args.large_n})...")
    suite = sample_prior_suite(args.n_datasets, max_classes, args.large_n, args.seed)
    disconnected_pct = 100.0 * sum(not s["connected"] for s in suite) / len(suite)

    fp = prior_fingerprint(args.n_datasets, max_classes, args.large_n, args.seed)
    cache_path = CACHE_DIR / f"prior_{fp}.json"
    cache = {} if args.refresh else load_cache(cache_path)

    # Evaluate baselines (cached per prior fingerprint)
    needed_small = [m for m in baselines if m not in cache]
    if needed_small:
        print(f"Running baselines on normal N: {', '.join(needed_small)}")
        for m in needed_small:
            rows = []
            for task in suite:
                p = task["pos"]
                auc, ll, acc = fit_predict_and_score(
                    baselines[m],
                    task["X_small"][:p], task["y_small"][:p],
                    task["X_small"][p:], task["y_small"][p:],
                    task["n_classes"],
                )
                rows.append({"auc": auc, "logloss": ll, "acc": acc})
            cache[m] = rows
        save_cache(cache_path, cache)
    else:
        print(f"Reusing cached prior baselines ({cache_path.name})")

    # Large-N asymptotic Bayes-error upper bound (XGBoost + RF on the exact same SCMs)
    large_models = [m for m in ("XGBoost", "RandomForest") if m in baselines]
    if args.large_n > 0:
        large_train = int(args.large_n * 0.75)
        for m in large_models:
            lkey = f"{m} (N={args.large_n})"
            if lkey not in cache:
                print(f"Running {lkey} for asymptotic Bayes-error estimate...")
                rows = []
                for task in suite:
                    auc, ll, acc = fit_predict_and_score(
                        baselines[m],
                        task["X_large"][:large_train], task["y_large"][:large_train],
                        task["X_large"][large_train:], task["y_large"][large_train:],
                        task["n_classes"],
                    )
                    rows.append({"auc": auc, "logloss": ll, "acc": acc})
                cache[lkey] = rows
                save_cache(cache_path, cache)

    scores = {m: cache[m] for m in baselines}
    if pfn_clf is not None:
        print("Running NanoTabPFN on synthetic suite...")
        rows = []
        for task in suite:
            p = task["pos"]
            auc, ll, acc = fit_predict_and_score(
                lambda: pfn_clf,
                task["X_small"][:p], task["y_small"][:p],
                task["X_small"][p:], task["y_small"][p:],
                task["n_classes"],
            )
            rows.append({"auc": auc, "logloss": ll, "acc": acc})
        scores["NanoTabPFN"] = rows

    if args.large_n > 0:
        for m in large_models:
            lkey = f"{m} (N={args.large_n})"
            scores[lkey] = cache[lkey]

    # Print summary
    print(f"\n=== Synthetic Prior Summary ({len(suite)} SCMs, max_classes={max_classes}) ===")
    print(f"Graph-disconnected (X indep Y in DAG): {disconnected_pct:.1f}%")
    print(f"\n{'Model':<22} {'LogLoss':>9} {'ROC-AUC':>9} {'Acc':>9} {'AUC<0.55':>10}")
    print("-" * 63)
    for name, rows in scores.items():
        lls = np.array([r["logloss"] for r in rows], dtype=float)
        aucs = np.array([r["auc"] for r in rows], dtype=float)
        accs = np.array([r["acc"] for r in rows], dtype=float)
        valid_aucs = aucs[~np.isnan(aucs)]
        unlearnable = 100.0 * float(np.mean(valid_aucs < 0.55)) if len(valid_aucs) else float("nan")
        print(
            f"{name:<22} {np.nanmean(lls):>9.4f} {np.nanmean(aucs):>9.4f} "
            f"{np.nanmean(accs):>9.4f} {unlearnable:>9.1f}%"
        )

    # Distribution quantiles for the strongest reference baseline
    ref = "XGBoost" if "XGBoost" in scores else "RandomForest"
    ref_keys = [ref] + ([f"{ref} (N={args.large_n})"] if args.large_n > 0 else [])
    print(f"\nPer-dataset quantiles ({ref}):")
    for k in ref_keys:
        aucs = np.array([r["auc"] for r in scores[k]], dtype=float)
        lls = np.array([r["logloss"] for r in scores[k]], dtype=float)
        qa = np.nanpercentile(aucs, [10, 25, 50, 75, 90])
        ql = np.nanpercentile(lls, [10, 25, 50, 75, 90])
        print(
            f"  {k:<20} AUC     p10={qa[0]:.3f}  p25={qa[1]:.3f}  p50={qa[2]:.3f}  "
            f"p75={qa[3]:.3f}  p90={qa[4]:.3f}"
        )
        print(
            f"  {k:<20} LogLoss p10={ql[0]:.3f}  p25={ql[1]:.3f}  p50={ql[2]:.3f}  "
            f"p75={ql[3]:.3f}  p90={ql[4]:.3f}"
        )

    print(f"\nDone in {time.perf_counter() - t0:.1f}s (cache: {cache_path})")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Benchmark NanoTabPFN on OpenML-CC18 and SCM prior.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_oml = sub.add_parser("openml", help="Benchmark on OpenML-CC18 or TabArena-v0.1 datasets")
    p_oml.add_argument("checkpoint", nargs="?", default=None, help="Path to .pt checkpoint (default: latest in runs/)")
    p_oml.add_argument("--suite", choices=list(SUITES.keys()), default="cc18", help="Dataset suite (default: cc18)")
    p_oml.add_argument("--runs-dir", default="runs")
    p_oml.add_argument("--baselines-only", action="store_true", help="Only compute/display cached baselines")
    p_oml.add_argument("--no-baselines", action="store_true", help="Run NanoTabPFN only (skip baselines)")
    p_oml.add_argument(
        "--with-tabpfn",
        nargs="?",
        const="v2",
        default=None,
        metavar="VER",
        help="Include official TabPFNClassifier baseline and cache it (default: v2; e.g. v2, v2.5, v3, latest)",
    )
    p_oml.add_argument("--numeric-only", action="store_true", help="Only purely numeric datasets in the chosen suite")
    p_oml.add_argument("--folds", type=int, default=5)
    p_oml.add_argument("--max-rows", type=int, default=1000, help="Stratified row cap per dataset (0 = no cap)")
    p_oml.add_argument("--seed", type=int, default=0)
    p_oml.add_argument("--refresh", action="store_true", help="Ignore cache and recompute baselines")

    p_prior = sub.add_parser("prior", help="Estimate Bayes error & compare baselines on dataset_creator.py")
    p_prior.add_argument("checkpoint", nargs="?", default=None, help="Path to .pt checkpoint (default: latest in runs/)")
    p_prior.add_argument("--runs-dir", default="runs")
    p_prior.add_argument("--baselines-only", action="store_true", help="Diagnose prior without loading a checkpoint")
    p_prior.add_argument("--n-datasets", type=int, default=100)
    p_prior.add_argument("--max-classes", type=int, default=10)
    p_prior.add_argument("--large-n", type=int, default=2000, help="Rows for asymptotic Bayes-error check (0 = skip)")
    p_prior.add_argument("--seed", type=int, default=0)
    p_prior.add_argument("--refresh", action="store_true", help="Ignore cache and recompute baselines")

    args = parser.parse_args()
    if args.cmd == "openml":
        run_openml(args)
    else:
        run_prior(args)


if __name__ == "__main__":
    main()
