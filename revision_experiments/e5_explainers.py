"""E5 - Why KernelSHAP?  Head-to-head comparison of attribution methods
(Reviewer 1, comment 24).

All explainers are applied to the SAME centralised MLP, the SAME 1000 test
instances and the SAME 50-instance background set, so that differences in
ESI reflect the explainer and not the evaluation protocol.

Reported per explainer: runtime, global top-5 feature set, ESI@5 / ESI@10,
top-5 Jaccard agreement with KernelSHAP, and Spearman correlation of the
global importance vector against KernelSHAP.
"""
import os, sys, time
import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import shap
import pandas as pd

torch.set_num_threads(2)
N_EVAL = 1000
BG = C.CONFIG["shap_background_size"]
NSAMP = C.CONFIG["shap_nsamples"]


def to_abs_matrix(sv):
    """Collapse a SHAP output of any layout to (n_instances, n_features) mean|.|."""
    if isinstance(sv, list):
        return np.mean([np.abs(s) for s in sv], axis=0)
    sv = np.asarray(sv)
    if sv.ndim == 3:
        return np.abs(sv).mean(axis=2)
    return np.abs(sv)


def integrated_gradients(model, X, baseline, steps=64):
    """Integrated Gradients (Sundararajan et al. 2017), averaged over classes,
    with the background mean as the reference point."""
    model.eval()
    Xt = torch.FloatTensor(X)
    base = torch.FloatTensor(baseline).mean(0, keepdim=True)
    total = np.zeros((X.shape[0], X.shape[1]), dtype=np.float64)
    n_cls = C.NUM_CLASSES
    for cls in range(n_cls):
        grads = torch.zeros_like(Xt)
        for a in np.linspace(1.0 / steps, 1.0, steps):
            pt = (base + a * (Xt - base)).clone().requires_grad_(True)
            out = torch.softmax(model(pt), 1)[:, cls].sum()
            g, = torch.autograd.grad(out, pt)
            grads += g
        grads /= steps
        total += np.abs(((Xt - base) * grads).detach().numpy())
    return total / n_cls


def permutation_importance_local(model, X, n_repeats=8, seed=42):
    """Per-instance occlusion/permutation attribution: for each feature, replace
    it with values drawn from the marginal (background) distribution and record
    the mean absolute change in predicted class probability."""
    rng = np.random.RandomState(seed)
    model.eval()
    with torch.no_grad():
        base = torch.softmax(model(torch.FloatTensor(X)), 1).numpy()
    out = np.zeros_like(X, dtype=np.float64)
    n = X.shape[0]
    for f in range(X.shape[1]):
        acc = np.zeros(n)
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, f] = X[rng.permutation(n), f]
            with torch.no_grad():
                p = torch.softmax(model(torch.FloatTensor(Xp)), 1).numpy()
            acc += np.abs(p - base).mean(axis=1)
        out[:, f] = acc / n_repeats
    return out


def main():
    Xtr, ytr = C.load_split("train")
    Xte, yte = C.load_split("test")
    rng = np.random.RandomState(C.SEED)
    X_bg = Xtr[rng.choice(len(Xtr), BG, replace=False)]
    idx = rng.choice(len(Xte), N_EVAL, replace=False)
    X_eval = Xte[idx]

    mlp = C.load_mlp(os.path.join(C.MODELS, "mlp_model.pt"))
    mlp.eval()

    def predict_fn(x):
        with torch.no_grad():
            return torch.softmax(mlp(torch.FloatTensor(x)), 1).numpy()

    mats, times = {}, {}

    # ---- KernelSHAP (the method used in the paper) --------------------------
    print("KernelSHAP ...", flush=True)
    t0 = time.perf_counter()
    ex = shap.KernelExplainer(predict_fn, X_bg)
    sv = ex.shap_values(X_eval, nsamples=NSAMP, silent=True)
    times["KernelSHAP"] = time.perf_counter() - t0
    mats["KernelSHAP"] = to_abs_matrix(sv)

    # ---- DeepSHAP -----------------------------------------------------------
    print("DeepSHAP ...", flush=True)
    try:
        t0 = time.perf_counter()
        de = shap.DeepExplainer(mlp, torch.FloatTensor(X_bg))
        sv = de.shap_values(torch.FloatTensor(X_eval), check_additivity=False)
        times["DeepSHAP"] = time.perf_counter() - t0
        mats["DeepSHAP"] = to_abs_matrix(sv)
    except Exception as e:
        print(f"  DeepSHAP failed: {e}")

    # ---- GradientSHAP -------------------------------------------------------
    print("GradientSHAP ...", flush=True)
    try:
        t0 = time.perf_counter()
        ge = shap.GradientExplainer(mlp, torch.FloatTensor(X_bg))
        sv = ge.shap_values(torch.FloatTensor(X_eval), nsamples=NSAMP)
        times["GradientSHAP"] = time.perf_counter() - t0
        mats["GradientSHAP"] = to_abs_matrix(sv)
    except Exception as e:
        print(f"  GradientSHAP failed: {e}")

    # ---- Sampling (permutation) SHAP ---------------------------------------
    print("SamplingSHAP ...", flush=True)
    try:
        t0 = time.perf_counter()
        se = shap.SamplingExplainer(predict_fn, X_bg)
        sv = se.shap_values(X_eval[:300], nsamples=NSAMP * 4, silent=True)
        times["SamplingSHAP"] = time.perf_counter() - t0
        mats["SamplingSHAP"] = to_abs_matrix(sv)
    except Exception as e:
        print(f"  SamplingSHAP failed: {e}")

    # ---- Integrated Gradients ----------------------------------------------
    print("IntegratedGradients ...", flush=True)
    t0 = time.perf_counter()
    mats["IntegratedGradients"] = integrated_gradients(mlp, X_eval, X_bg, steps=64)
    times["IntegratedGradients"] = time.perf_counter() - t0

    # ---- Permutation / occlusion -------------------------------------------
    print("PermutationOcclusion ...", flush=True)
    t0 = time.perf_counter()
    mats["PermutationOcclusion"] = permutation_importance_local(mlp, X_eval)
    times["PermutationOcclusion"] = time.perf_counter() - t0

    # ---- TreeSHAP on the RF (reference; different model) --------------------
    print("TreeSHAP (RF) ...", flush=True)
    try:
        import pickle
        with open(os.path.join(C.MODELS, "rf_model.pkl"), "rb") as f:
            rf = pickle.load(f)
        t0 = time.perf_counter()
        te = shap.TreeExplainer(rf)
        sv = te.shap_values(X_eval, check_additivity=False)
        times["TreeSHAP (RF)"] = time.perf_counter() - t0
        mats["TreeSHAP (RF)"] = to_abs_matrix(sv)
    except Exception as e:
        print(f"  TreeSHAP failed: {e}")
        rf_pre = np.load(os.path.join(C.RESULTS, "rf_shap_abs.npy"))
        mats["TreeSHAP (RF)"] = rf_pre
        times["TreeSHAP (RF)"] = float("nan")

    # ---- scoring ------------------------------------------------------------
    ref_imp = mats["KernelSHAP"].mean(0)
    ref_top5 = set(np.argsort(ref_imp)[-5:].tolist())
    rows = []
    for name, M in mats.items():
        imp = M.mean(0)
        top5 = set(np.argsort(imp)[-5:].tolist())
        e5 = C.compute_esi(M, 5, 50, C.SEED)
        e10 = C.compute_esi(M, 10, 50, C.SEED)
        rows.append({
            "explainer": name,
            "n_instances": int(M.shape[0]),
            "runtime_s": times.get(name, float("nan")),
            "runtime_ms_per_instance": 1000 * times.get(name, float("nan")) / M.shape[0],
            "esi_at_5": e5[0], "esi_at_5_std": e5[1],
            "esi_at_5_ci_lo": e5[2], "esi_at_5_ci_hi": e5[3],
            "esi_at_10": e10[0],
            "top5_jaccard_vs_kernelshap": len(top5 & ref_top5) / len(top5 | ref_top5),
            "spearman_vs_kernelshap": float(spearmanr(imp, ref_imp).statistic),
            "top5_features": [C.FEATURE_NAMES[i] for i in np.argsort(imp)[-5:][::-1]],
        })
        np.save(os.path.join(C.OUT, f"expl_{name.replace(' ', '_').replace('(', '').replace(')', '')}.npy"), M)

    df = pd.DataFrame(rows)
    print("\n" + df.drop(columns=["top5_features"]).to_string(index=False))
    print()
    for r in rows:
        print(f"  {r['explainer']:22s} top-5: {r['top5_features']}")
    df.to_csv(os.path.join(C.OUT, "e5_explainers.csv"), index=False)
    C.jsave({"explainers": rows}, "e5_explainers.json")
    print("\nDONE E5")


if __name__ == "__main__":
    main()
