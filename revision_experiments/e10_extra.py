"""E10 - additional quantities required for the revised manuscript.

(a) Per-class recall, macro-precision and macro-recall for each Dirichlet
    heterogeneity setting, computed from the saved converged global models.
(b) ESI computational scaling with respect to bootstrap size B, feature
    dimension d, and evaluation-set size n.
"""
import os, sys, time
import numpy as np
import torch
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             accuracy_score, matthews_corrcoef, roc_auc_score,
                             confusion_matrix)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import pandas as pd

torch.set_num_threads(max(1, os.cpu_count() - 1))
ALPHAS = [0.1, 0.3, 0.5, 1.0]


def per_class_metrics():
    Xte, yte = C.load_split("test")
    rows, pc_rows = [], []
    for a in ALPHAS:
        path = os.path.join(C.OUT, f"fed_model_alpha{a}.pt")
        if not os.path.exists(path):
            print(f"  [skip] no model for alpha={a}")
            continue
        m = C.load_mlp(path)
        with torch.no_grad():
            logits = m(torch.FloatTensor(Xte))
            proba = torch.softmax(logits, 1).numpy()
            pred = logits.argmax(1).numpy()
        rec = recall_score(yte, pred, average=None, zero_division=0)
        prec = precision_score(yte, pred, average=None, zero_division=0)
        rows.append({
            "alpha": a,
            "accuracy": accuracy_score(yte, pred),
            "macro_precision": precision_score(yte, pred, average="macro", zero_division=0),
            "macro_recall": recall_score(yte, pred, average="macro", zero_division=0),
            "macro_f1": f1_score(yte, pred, average="macro", zero_division=0),
            "mcc": matthews_corrcoef(yte, pred),
            "macro_auc": roc_auc_score(yte, proba, multi_class="ovr", average="macro"),
        })
        for c, name in enumerate(C.LABEL_NAMES):
            pc_rows.append({"alpha": a, "class": name,
                            "recall": rec[c], "precision": prec[c],
                            "support": int((yte == c).sum())})
        print(f"  alpha={a}: macro-P={rows[-1]['macro_precision']:.4f} "
              f"macro-R={rows[-1]['macro_recall']:.4f} "
              f"recalls={np.round(rec, 3).tolist()}")
    return pd.DataFrame(rows), pd.DataFrame(pc_rows)


def esi_scaling():
    rng = np.random.RandomState(C.SEED)
    rows = []
    # vary B at fixed n, d
    base = np.abs(rng.randn(1000, 18))
    for B in [20, 50, 100, 200, 500]:
        t0 = time.perf_counter()
        for _ in range(3):
            C.compute_esi(base, 5, B, C.SEED)
        rows.append({"axis": "bootstrap_B", "value": B, "n": 1000, "d": 18,
                     "time_ms": (time.perf_counter() - t0) / 3 * 1e3})
    # vary d at fixed n, B
    for d in [18, 36, 72, 144]:
        M = np.abs(rng.randn(1000, d))
        t0 = time.perf_counter()
        for _ in range(3):
            C.compute_esi(M, 5, 50, C.SEED)
        rows.append({"axis": "features_d", "value": d, "n": 1000, "d": d,
                     "time_ms": (time.perf_counter() - t0) / 3 * 1e3})
    # vary n at fixed d, B
    for n in [50, 200, 1000, 5000, 20000]:
        M = np.abs(rng.randn(n, 18))
        t0 = time.perf_counter()
        for _ in range(3):
            C.compute_esi(M, 5, 50, C.SEED)
        rows.append({"axis": "eval_n", "value": n, "n": n, "d": 18,
                     "time_ms": (time.perf_counter() - t0) / 3 * 1e3})
    df = pd.DataFrame(rows)
    print(df.round(2).to_string(index=False))
    return df


if __name__ == "__main__":
    print("=" * 60)
    print("Per-class metrics across heterogeneity levels")
    print("=" * 60)
    summ, pc = per_class_metrics()
    summ.to_csv(os.path.join(C.OUT, "e10_heterogeneity_macro.csv"), index=False)
    pc.to_csv(os.path.join(C.OUT, "e10_heterogeneity_perclass.csv"), index=False)
    print()
    print(pc.pivot_table(index="class", columns="alpha", values="recall").round(4).to_string())

    print()
    print("=" * 60)
    print("ESI computational scaling")
    print("=" * 60)
    sc = esi_scaling()
    sc.to_csv(os.path.join(C.OUT, "e10_esi_scaling.csv"), index=False)
    C.jsave({"macro": summ.to_dict("records"),
             "per_class": pc.to_dict("records"),
             "scaling": sc.to_dict("records")}, "e10_extra.json")
    print("\nDONE E10")
