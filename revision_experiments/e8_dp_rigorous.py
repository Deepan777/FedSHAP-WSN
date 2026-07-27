"""E8 - From approximate to provable DP-SHAP (Reviewer 2: "differential privacy
analysis is only approximate"; Reviewer 1 comment on cumulative budget).

Three mechanisms are compared on the SAME per-client SHAP matrices produced by
the ten converged FedSHAP-WSN cluster-head models:

  M-A  Heuristic sensitivity (as in the original submission):
       Delta_hat = 2 max|Phi|, Laplace(Delta_hat/eps) per entry.
       No formal guarantee - the bound is not a valid global sensitivity.

  M-B  Provable clipped-matrix release:
       each instance row is clipped to ||phi_j||_1 <= c, hence for
       replace-one neighbouring datasets ||Phi - Phi'||_1 <= 2c exactly,
       so Laplace(2c/eps) per entry is eps-DP by the Laplace mechanism.

  M-C  Provable reduced (mean-vector) release:
       only the per-client mean attribution vector phibar in R^d is uplinked;
       row replacement moves phibar by at most 2c/n in L1, giving
       Delta_1 = 2c/n and Laplace(2c/(n eps)) - an n-fold noise reduction.

Also: cumulative privacy accounting over G = 30 rounds under (i) basic
sequential composition, (ii) advanced composition, and (iii) a Gaussian
variant with Renyi-DP accounting.
"""
import os, sys, time, pickle
import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import shap
import pandas as pd

torch.set_num_threads(2)
EPSILONS = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
G_ROUNDS = C.CONFIG["fed_rounds"]
DELTA = 1e-5


# --------------------------------------------------------------- client SHAP
def compute_client_shap():
    cache = os.path.join(C.OUT, "client_shap.npy")
    if os.path.exists(cache):
        return np.load(cache)
    Xtr, _ = C.load_split("train")
    Xte, yte = C.load_split("test")
    np.random.seed(C.SEED)
    bg = Xtr[np.random.choice(len(Xtr), C.CONFIG["shap_background_size"], replace=False)]
    ev = Xte[np.random.choice(len(Xte), 200, replace=False)]
    out = []
    for i in range(C.CONFIG["fed_num_clients"]):
        m = C.load_mlp(os.path.join(C.MODELS, "federated_local_models", f"client_{i:02d}_model.pt"))

        def pf(x, _m=m):
            with torch.no_grad():
                return torch.softmax(_m(torch.FloatTensor(x)), 1).numpy()

        sv = shap.KernelExplainer(pf, bg).shap_values(ev, nsamples=50, silent=True)
        if isinstance(sv, list):
            a = np.mean([np.abs(s) for s in sv], axis=0)
        elif np.ndim(sv) == 3:
            a = np.abs(sv).mean(axis=2)
        else:
            a = np.abs(sv)
        out.append(a)
        print(f"  client {i:02d} SHAP {a.shape}", flush=True)
    arr = np.array(out)
    np.save(cache, arr)
    return arr


def clip_rows_l1(M, c):
    """Scale each row down so that ||row||_1 <= c."""
    norms = np.abs(M).sum(axis=1, keepdims=True)
    factor = np.minimum(1.0, c / np.maximum(norms, 1e-12))
    return M * factor


def topk(v, k=5):
    return set(np.argsort(v)[-k:].tolist())


# ------------------------------------------------------------------ accounting
def advanced_composition(eps, G, delta_prime):
    return np.sqrt(2 * G * np.log(1 / delta_prime)) * eps + G * eps * (np.exp(eps) - 1)


def gaussian_rdp_total(eps0, G, delta, delta0=1e-5):
    """Per-round Gaussian mechanism calibrated to (eps0, delta0)-DP, i.e. noise
    multiplier z = sqrt(2 ln(1.25/delta0))/eps0.  Renyi-DP of the Gaussian
    mechanism is (alpha, alpha/(2 z^2)); G rounds compose additively in RDP.
    Convert to (eps, delta) with the standard bound and optimise over alpha."""
    z = np.sqrt(2 * np.log(1.25 / delta0)) / eps0
    best = np.inf
    best_a = None
    for a in np.linspace(1.01, 256, 40000):
        rdp = G * a / (2 * z * z)
        e = rdp + np.log1p(-1.0 / a) - (np.log(delta) + np.log(a)) / (a - 1.0)
        if e < best:
            best, best_a = e, a
    return float(best), float(best_a), float(z)


def main():
    print("Computing per-client SHAP matrices from the converged CH models ...", flush=True)
    client_shap = compute_client_shap()           # (C, n, d)
    n_clients, n_inst, d = client_shap.shape
    print(f"  client SHAP tensor: {client_shap.shape}")

    ref_global = client_shap.mean(axis=0)          # no-DP aggregate matrix
    ref_imp = ref_global.mean(axis=0)
    ref_top5 = topk(ref_imp)
    esi_ref = C.compute_esi(ref_global, 5, 50, C.SEED)[0]
    print(f"  no-DP top-5: {[C.FEATURE_NAMES[i] for i in np.argsort(ref_imp)[-5:][::-1]]}")
    print(f"  no-DP ESI@5 = {esi_ref:.4f}")

    row_l1 = np.abs(client_shap).sum(axis=2)
    print(f"  row L1 norms: median={np.median(row_l1):.4f} "
          f"p95={np.percentile(row_l1, 95):.4f} max={row_l1.max():.4f}")
    print(f"  max |entry| = {np.abs(client_shap).max():.4f}")

    # clipping thresholds: median, 90th and 99th percentile of the row L1 norms
    c_grid = {"c=median": float(np.median(row_l1)),
              "c=p90": float(np.percentile(row_l1, 90)),
              "c=p99": float(np.percentile(row_l1, 99))}
    print(f"  clip grid: {c_grid}")

    rows = []
    N_REP = 20     # repetitions to average out noise draws

    for eps in EPSILONS:
        # ---------------- M-A: heuristic sensitivity (original submission)
        jac, spear, esis = [], [], []
        for rep in range(N_REP):
            rng = np.random.RandomState(1000 + rep)
            noisy = []
            for ci in range(n_clients):
                sens = 2.0 * np.abs(client_shap[ci]).max()
                noisy.append(client_shap[ci] + rng.laplace(0, sens / eps, size=(n_inst, d)))
            agg = np.maximum(np.mean(noisy, axis=0), 0)
            imp = agg.mean(axis=0)
            jac.append(len(topk(imp) & ref_top5) / len(topk(imp) | ref_top5))
            spear.append(spearmanr(imp, ref_imp).statistic)
            esis.append(C.compute_esi(agg, 5, 50, C.SEED)[0])
        rows.append({"mechanism": "M-A heuristic (as submitted)", "clip": "none",
                     "epsilon": eps, "formal_guarantee": False,
                     "jaccard_top5": float(np.mean(jac)), "jaccard_std": float(np.std(jac)),
                     "spearman": float(np.mean(spear)), "esi_at_5": float(np.mean(esis))})

        # ---------------- M-B and M-C: provable clipped mechanisms
        for cname, c in c_grid.items():
            for mech, scale_fn in (("M-B clipped matrix", lambda c=c: 2 * c / eps),
                                   ("M-C reduced (mean vector)", lambda c=c: 2 * c / (n_inst * eps))):
                jac, spear, esis = [], [], []
                for rep in range(N_REP):
                    rng = np.random.RandomState(2000 + rep)
                    if mech.startswith("M-B"):
                        noisy = []
                        for ci in range(n_clients):
                            Mc = clip_rows_l1(client_shap[ci], c)
                            noisy.append(Mc + rng.laplace(0, scale_fn(), size=(n_inst, d)))
                        agg = np.maximum(np.mean(noisy, axis=0), 0)
                        imp = agg.mean(axis=0)
                        esis.append(C.compute_esi(agg, 5, 50, C.SEED)[0])
                    else:
                        vecs = []
                        for ci in range(n_clients):
                            Mc = clip_rows_l1(client_shap[ci], c)
                            vecs.append(Mc.mean(axis=0) + rng.laplace(0, scale_fn(), size=d))
                        imp = np.maximum(np.mean(vecs, axis=0), 0)
                        # ESI under reduced release: bootstrap over the C client vectors
                        esis.append(C.compute_esi(np.maximum(np.array(vecs), 0), 5, 50, C.SEED)[0])
                    jac.append(len(topk(imp) & ref_top5) / len(topk(imp) | ref_top5))
                    spear.append(spearmanr(imp, ref_imp).statistic)
                rows.append({"mechanism": mech, "clip": cname, "clip_value": c,
                             "epsilon": eps, "formal_guarantee": True,
                             "jaccard_top5": float(np.mean(jac)), "jaccard_std": float(np.std(jac)),
                             "spearman": float(np.mean(spear)), "esi_at_5": float(np.mean(esis))})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.OUT, "e8_dp_mechanisms.csv"), index=False)

    print("\n--- Utility vs epsilon (Jaccard of top-5 against the no-DP ranking) ---")
    piv = df[df["clip"].isin(["none", "c=p90"])].pivot_table(
        index="epsilon", columns="mechanism", values="jaccard_top5")
    print(piv.round(3).to_string())
    print("\n--- ESI@5 ---")
    piv2 = df[df["clip"].isin(["none", "c=p90"])].pivot_table(
        index="epsilon", columns="mechanism", values="esi_at_5")
    print(piv2.round(3).to_string())

    # smallest epsilon achieving perfect top-5 recovery
    thresholds = {}
    for mech in df.mechanism.unique():
        for cl in df[df.mechanism == mech]["clip"].unique():
            sub = df[(df.mechanism == mech) & (df["clip"] == cl) & (df.jaccard_top5 >= 0.999)]
            thresholds[f"{mech} | {cl}"] = float(sub.epsilon.min()) if len(sub) else None
    print("\n--- Smallest epsilon with Jaccard@5 = 1.000 ---")
    for k, v in thresholds.items():
        print(f"  {k:45s} {v}")

    # ---------------- cumulative privacy accounting
    acc = []
    for eps0 in [0.5, 1.0, 2.0, 5.0]:
        basic = G_ROUNDS * eps0
        adv = advanced_composition(eps0, G_ROUNDS, DELTA)
        rdp, a_star, z = gaussian_rdp_total(eps0, G_ROUNDS, DELTA)
        acc.append({"per_round_epsilon": eps0, "G": G_ROUNDS,
                    "basic_sequential": basic,
                    "advanced_composition": adv,
                    "gaussian_rdp": rdp, "rdp_optimal_alpha": a_star,
                    "gaussian_noise_multiplier_z": z,
                    "delta": DELTA,
                    "reduction_vs_basic": basic / rdp})
    adf = pd.DataFrame(acc)
    adf.to_csv(os.path.join(C.OUT, "e8_composition.csv"), index=False)
    print("\n--- Cumulative privacy budget over G = 30 rounds (delta = 1e-5) ---")
    print(adf.round(3).to_string(index=False))

    C.jsave({"mechanisms": rows, "composition": acc,
             "eps_for_perfect_jaccard": thresholds,
             "no_dp_esi_at_5": float(esi_ref),
             "no_dp_top5": [C.FEATURE_NAMES[i] for i in np.argsort(ref_imp)[-5:][::-1]],
             "row_l1_stats": {"median": float(np.median(row_l1)),
                              "p90": float(np.percentile(row_l1, 90)),
                              "p95": float(np.percentile(row_l1, 95)),
                              "p99": float(np.percentile(row_l1, 99)),
                              "max": float(row_l1.max())},
             "max_abs_entry": float(np.abs(client_shap).max()),
             "clip_grid": c_grid}, "e8_dp.json")
    print("\nDONE E8")


if __name__ == "__main__":
    main()
