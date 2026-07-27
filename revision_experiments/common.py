"""Shared setup for FedSHAP-WSN revision experiments (local re-run)."""
import os, json, time, copy, pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

BASE = r"C:\Users\deepa\AppData\Local\Temp\claude\D--VIT-Vellore-Research-one-SHAP-WSN--Paper-3\9c84292b-c18f-4043-8967-0b342315dcbb\scratchpad\nb5\fedshap_wsn"
OUT = r"C:\Users\deepa\AppData\Local\Temp\claude\D--VIT-Vellore-Research-one-SHAP-WSN--Paper-3\9c84292b-c18f-4043-8967-0b342315dcbb\scratchpad\rev\out"
os.makedirs(OUT, exist_ok=True)

DATA = os.path.join(BASE, "processed_data")
MODELS = os.path.join(BASE, "models")
RESULTS = os.path.join(BASE, "results")

CONFIG = json.load(open(os.path.join(BASE, "config", "config.json")))
META = json.load(open(os.path.join(DATA, "metadata.json")))
FEATURE_NAMES = [f.strip() for f in META["feature_names"]]
LABEL_NAMES = META["label_names"]
N_FEATURES = META["n_features"]
NUM_CLASSES = META["n_classes"]
SEED = CONFIG["seed"]
DEVICE = torch.device("cpu")


class WSN_MLP(nn.Module):
    def __init__(self, input_dim, num_classes=5, hidden1=128, hidden2=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1), nn.BatchNorm1d(hidden1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2), nn.BatchNorm1d(hidden2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden2, num_classes))

    def forward(self, x):
        return self.net(x)


def load_split(name):
    X = np.load(os.path.join(DATA, f"X_{name}.npy"))
    y = np.load(os.path.join(DATA, f"y_{name}.npy"))
    return X, y


def load_mlp(path):
    m = WSN_MLP(N_FEATURES, NUM_CLASSES, CONFIG["mlp_hidden_1"], CONFIG["mlp_hidden_2"], CONFIG["mlp_dropout"])
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.eval()
    return m


# ---------------------------------------------------------------- ESI
def topk_sets(shap_abs, top_k, B, seed=42):
    rng = np.random.RandomState(seed)
    n = shap_abs.shape[0]
    sets = []
    for _ in range(B):
        idx = rng.choice(n, size=n, replace=True)
        boot_mean = np.abs(shap_abs[idx]).mean(axis=0)
        sets.append(set(np.argsort(boot_mean)[-top_k:].tolist()))
    return sets


def pairwise_jaccard(sets):
    B = len(sets)
    out = []
    for i in range(B):
        for j in range(i + 1, B):
            inter = len(sets[i] & sets[j])
            uni = len(sets[i] | sets[j])
            out.append(inter / uni if uni else 0.0)
    return np.array(out)


def compute_esi(shap_abs, top_k=5, B=50, seed=42):
    """Returns esi_mean, esi_std, ci_lo, ci_hi, jaccards (identical to original utils.compute_esi)."""
    sets = topk_sets(shap_abs, top_k, B, seed)
    j = pairwise_jaccard(sets)
    m, s = j.mean(), j.std()
    ci = 1.96 * s / np.sqrt(len(j))
    return m, s, m - ci, m + ci, j


def esi_random_baseline(k, F):
    return (k ** 2) / (2 * k * F - k ** 2)


def esi_random_baseline_exact(k, F):
    """Exact E[J] for two independent uniformly random k-subsets of F features.
    |S_b ^ S_b'| ~ Hypergeometric(F, k, k);  J = m / (2k - m)."""
    from scipy.stats import hypergeom
    ms = np.arange(0, k + 1)
    p = hypergeom.pmf(ms, F, k, k)
    j = ms / (2 * k - ms)
    return float(np.sum(p * j))


def add_laplace_noise(shap_values, epsilon, sensitivity=None, rng=None):
    if sensitivity is None:
        sensitivity = 2.0 * np.max(np.abs(shap_values))
    rng = rng or np.random
    scale = sensitivity / epsilon
    return shap_values + rng.laplace(0, scale, size=shap_values.shape), sensitivity


def jsave(obj, name):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (set,)):
            return sorted(o)
        raise TypeError(str(type(o)))
    p = os.path.join(OUT, name)
    with open(p, "w") as f:
        json.dump(obj, f, indent=2, default=conv)
    print(f"  [saved] {p}")
