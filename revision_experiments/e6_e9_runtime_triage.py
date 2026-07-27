"""E6 - Runtime / deployment profiling (Reviewer 1, comment 25; Reviewer 2:
       "computational overhead discussion is limited", "no deployment validation")
E9 - Adaptive-triage hyperparameter sensitivity (tau_ESI x alpha)
       (Reviewer 2: "lack of detailed ablation studies")
"""
import os, sys, time, copy, pickle, json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import fbeta_score, f1_score, accuracy_score, matthews_corrcoef

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import pandas as pd

torch.set_num_threads(2)
REPS = 30


def timeit(fn, reps=REPS, warmup=3):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts)
    return float(ts.mean()), float(ts.std())


# ============================================================== E6
def run_e6():
    print("=" * 70)
    print("E6  Runtime and deployment profiling")
    print("=" * 70)
    import shap
    Xtr, ytr = C.load_split("train")
    Xte, yte = C.load_split("test")
    rng = np.random.RandomState(C.SEED)
    X_bg = Xtr[rng.choice(len(Xtr), 50, replace=False)]

    mlp = C.load_mlp(os.path.join(C.MODELS, "federated_global_model.pt"))
    mlp.eval()

    def pf(x):
        with torch.no_grad():
            return torch.softmax(mlp(torch.FloatTensor(x)), 1).numpy()

    rows = []

    # ---- inference ----------------------------------------------------------
    x1 = torch.FloatTensor(Xte[:1])
    x256 = torch.FloatTensor(Xte[:256])
    with torch.no_grad():
        m, s = timeit(lambda: mlp(x1), 200)
        rows.append({"operation": "MLP forward pass (batch = 1, float32)",
                     "mean_ms": m * 1e3, "std_ms": s * 1e3, "unit": "per inference"})
        m, s = timeit(lambda: mlp(x256), 100)
        rows.append({"operation": "MLP forward pass (batch = 256, float32)",
                     "mean_ms": m * 1e3, "std_ms": s * 1e3, "unit": "per batch"})

    # INT8 dynamic quantisation (fog-node deployment mode)
    try:
        qmlp = torch.ao.quantization.quantize_dynamic(
            copy.deepcopy(mlp), {nn.Linear}, dtype=torch.qint8).eval()
        with torch.no_grad():
            m, s = timeit(lambda: qmlp(x1), 200)
            rows.append({"operation": "MLP forward pass (batch = 1, INT8 dynamic)",
                         "mean_ms": m * 1e3, "std_ms": s * 1e3, "unit": "per inference"})
        torch.save(qmlp.state_dict(), os.path.join(C.OUT, "_q.pt"))
        int8_bytes = os.path.getsize(os.path.join(C.OUT, "_q.pt"))
    except Exception as e:
        print(f"  INT8 quantisation unavailable: {e}")
        int8_bytes = None

    # ---- KernelSHAP ---------------------------------------------------------
    for nsamp, n_inst, label in [(50, 50, "KernelSHAP, CH training path (50 inst., nsamples = 50)"),
                                 (100, 1, "KernelSHAP, triage path (1 inst., nsamples = 100)")]:
        Xs = Xte[:n_inst]
        t0 = time.perf_counter()
        for _ in range(3):
            ex = shap.KernelExplainer(pf, X_bg)
            ex.shap_values(Xs, nsamples=nsamp, silent=True)
        el = (time.perf_counter() - t0) / 3
        rows.append({"operation": label, "mean_ms": el * 1e3, "std_ms": float("nan"),
                     "unit": f"per call ({n_inst} instances)"})
        print(f"  {label}: {el*1e3:.1f} ms")

    # ---- ESI ----------------------------------------------------------------
    shap_mat = np.load(os.path.join(C.RESULTS, "mlp_shap_abs.npy"))
    small = shap_mat[:50]
    for B, k, mat, lab in [(50, 5, small, "ESI@5 (B = 50, n = 50 instances)"),
                           (50, 5, shap_mat, "ESI@5 (B = 50, n = 1000 instances)"),
                           (100, 5, shap_mat, "ESI@5 (B = 100, n = 1000 instances)"),
                           (500, 5, shap_mat, "ESI@5 (B = 500, n = 1000 instances)")]:
        m, s = timeit(lambda mat=mat, k=k, B=B: C.compute_esi(mat, k, B, C.SEED), 10)
        rows.append({"operation": lab, "mean_ms": m * 1e3, "std_ms": s * 1e3, "unit": "per call"})
        print(f"  {lab}: {m*1e3:.2f} ms")

    # ---- DP noise + aggregation --------------------------------------------
    Phi = np.abs(np.random.RandomState(0).randn(50, 18)) * 0.01
    m, s = timeit(lambda: C.add_laplace_noise(Phi, 5.0), 200)
    rows.append({"operation": "Laplace DP perturbation (50 x 18 matrix)",
                 "mean_ms": m * 1e3, "std_ms": s * 1e3, "unit": "per call"})

    cms = [C.load_mlp(os.path.join(C.MODELS, "federated_local_models", f"client_{i:02d}_model.pt"))
           for i in range(10)]
    sizes = [1] * 10

    def agg():
        gs = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in cms[0].state_dict().items()}
        for cm in cms:
            cs = cm.state_dict()
            for k in gs:
                gs[k] += 0.1 * cs[k].float()
        return gs

    m, s = timeit(agg, 50)
    rows.append({"operation": "FedAvg aggregation (C = 10 clients, 11,013 params)",
                 "mean_ms": m * 1e3, "std_ms": s * 1e3, "unit": "per round"})

    # ---- one local FedProx epoch on a representative client -----------------
    idx = np.random.RandomState(C.SEED).choice(len(Xtr), 27000, replace=False)
    ds = TensorDataset(torch.FloatTensor(Xtr[idx]), torch.LongTensor(ytr[idx]))
    loader = DataLoader(ds, batch_size=512, shuffle=True)
    lm = copy.deepcopy(mlp)
    gp = {n: p.clone().detach() for n, p in mlp.named_parameters()}
    opt = optim.Adam(lm.parameters(), lr=1e-3, weight_decay=1e-5)
    crit = nn.CrossEntropyLoss()

    def one_epoch():
        lm.train()
        for Xb, yb in loader:
            opt.zero_grad()
            loss = crit(lm(Xb), yb)
            prox = sum(((p - gp[n]) ** 2).sum() for n, p in lm.named_parameters() if n in gp)
            (loss + 0.005 * prox).backward()
            opt.step()

    m, s = timeit(one_epoch, 3, warmup=1)
    rows.append({"operation": "FedProx local epoch (27,000 samples, batch 512)",
                 "mean_ms": m * 1e3, "std_ms": s * 1e3, "unit": "per epoch"})

    df = pd.DataFrame(rows)
    print("\n" + df.to_string(index=False))

    # ---- footprints ---------------------------------------------------------
    fp32_bytes = os.path.getsize(os.path.join(C.MODELS, "federated_global_model.pt"))
    n_params = sum(p.numel() for p in mlp.parameters())
    foot = {
        "trainable_parameters": int(n_params),
        "state_dict_float32_bytes": int(fp32_bytes),
        "state_dict_int8_bytes": int(int8_bytes) if int8_bytes else None,
        "shap_matrix_50x18_float32_bytes": 50 * 18 * 4,
        "esi_state_bytes_B50_k5": 50 * 5 * 2,
        "uplink_per_round_bytes": int(fp32_bytes) + 50 * 18 * 4,
        "downlink_per_round_bytes": int(n_params * 4) + 4,
    }
    print("\n  Footprints:", json.dumps(foot, indent=2))

    # ---- end-to-end per-round budget for one cluster head -------------------
    d = {r["operation"]: r["mean_ms"] for r in rows}
    ch_round_ms = (d["FedProx local epoch (27,000 samples, batch 512)"] * 5
                   + d["KernelSHAP, CH training path (50 inst., nsamples = 50)"]
                   + d["Laplace DP perturbation (50 x 18 matrix)"])
    bs_round_ms = (d["FedAvg aggregation (C = 10 clients, 11,013 params)"]
                   + d["ESI@5 (B = 50, n = 50 instances)"])
    breakdown = {
        "cluster_head_round_ms": ch_round_ms,
        "base_station_round_ms": bs_round_ms,
        "esi_share_of_base_station_pct": 100 * d["ESI@5 (B = 50, n = 50 instances)"] / bs_round_ms,
        "esi_share_of_full_round_pct": 100 * d["ESI@5 (B = 50, n = 50 instances)"] / (ch_round_ms + bs_round_ms),
        "shap_share_of_cluster_head_pct": 100 * d["KernelSHAP, CH training path (50 inst., nsamples = 50)"] / ch_round_ms,
        "training_share_of_cluster_head_pct": 100 * d["FedProx local epoch (27,000 samples, batch 512)"] * 5 / ch_round_ms,
    }
    print("\n  Per-round budget:", json.dumps(breakdown, indent=2))

    df.to_csv(os.path.join(C.OUT, "e6_runtime.csv"), index=False)
    C.jsave({"operations": rows, "footprints": foot, "round_breakdown": breakdown}, "e6_runtime.json")
    try:
        os.remove(os.path.join(C.OUT, "_q.pt"))
    except OSError:
        pass


# ============================================================== E9
def effective_thresholds(base, tau, alpha, esi):
    adapt = 1.0 + alpha * max(0.0, tau - esi)
    return np.clip(np.asarray(base) * adapt, 0.0, 0.999)


def triage_eval(proba, y, base, tau, alpha, esi):
    th = effective_thresholds(base, tau, alpha, esi)
    cls = proba.argmax(axis=1)
    conf = proba.max(axis=1)
    accept = conf >= th[cls]
    cov = accept.mean()
    if accept.sum() == 0:
        return dict(coverage=0.0, f05=0.0, f1=0.0, accuracy=0.0, mcc=0.0,
                    n_uncertain=int(len(y)), threshold=float(th[0]))
    yc, pc = y[accept], cls[accept]
    return dict(coverage=float(cov),
                f05=float(fbeta_score(yc, pc, beta=0.5, average="macro", zero_division=0)),
                f1=float(f1_score(yc, pc, average="macro", zero_division=0)),
                accuracy=float(accuracy_score(yc, pc)),
                mcc=float(matthews_corrcoef(yc, pc)),
                n_uncertain=int((~accept).sum()),
                threshold=float(th[0]))


def run_e9():
    print("\n" + "=" * 70)
    print("E9  Adaptive-triage sensitivity (tau_ESI x alpha)")
    print("=" * 70)
    proba = np.load(os.path.join(C.RESULTS, "fed_probabilities.npy"))
    y = np.load(os.path.join(C.RESULTS, "y_test_fed.npy"))
    base = [0.95] * C.NUM_CLASSES

    rows = []
    for tau in [0.6, 0.7, 0.8, 0.9, 0.95]:
        for alpha in [0.1, 0.25, 0.5, 0.75, 1.0]:
            for esi_lab, esi in [("stable (0.949)", 0.949), ("moderate (0.60)", 0.60),
                                 ("degraded (0.30)", 0.30), ("collapsed (0.174 = chance)", 0.174)]:
                r = triage_eval(proba, y, base, tau, alpha, esi)
                rows.append({"tau_esi": tau, "alpha": alpha, "esi_scenario": esi_lab,
                             "esi": esi, **r})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.OUT, "e9_triage_sensitivity.csv"), index=False)

    print("\n  Coverage (%) at tau_ESI = 0.8:")
    sub = df[df.tau_esi == 0.8].pivot_table(index="alpha", columns="esi_scenario",
                                            values="coverage") * 100
    print(sub.round(2).to_string())
    print("\n  F0.5 at tau_ESI = 0.8:")
    sub2 = df[df.tau_esi == 0.8].pivot_table(index="alpha", columns="esi_scenario", values="f05")
    print(sub2.round(4).to_string())
    print("\n  Coverage (%) at alpha = 0.5 across tau_ESI:")
    sub3 = df[df.alpha == 0.5].pivot_table(index="tau_esi", columns="esi_scenario",
                                           values="coverage") * 100
    print(sub3.round(2).to_string())

    # base-threshold sweep for completeness
    rows2 = []
    for th in [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]:
        r = triage_eval(proba, y, [th] * C.NUM_CLASSES, 0.8, 0.5, 0.949)
        rows2.append({"base_theta": th, **r})
    df2 = pd.DataFrame(rows2)
    print("\n  Base-threshold sweep (stable regime):")
    print(df2.round(4).to_string(index=False))
    df2.to_csv(os.path.join(C.OUT, "e9_base_threshold.csv"), index=False)

    C.jsave({"grid": rows, "base_threshold_sweep": rows2}, "e9_triage.json")


if __name__ == "__main__":
    run_e6()
    run_e9()
    print("\nDONE E6 + E9")
