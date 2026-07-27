"""E1-E4 for the FedSHAP-WSN revision.

E1  Exact hypergeometric random baseline for ESI, U-statistic variance /
    corrected confidence interval, and a distribution-free Hoeffding bound.
E2  Top-k sensitivity: k in {3, 5, 10, 15}.
E3  Bootstrap-size sensitivity: B in {5 ... 500}, with CI width and runtime.
E4  Head-to-head comparison of ESI against established feature-selection
    stability measures (Kuncheva, Lustgarten, Dice, Nogueira-Brown,
    Spearman, Kendall) on identical bootstrap replicates.
"""
import os, sys, time, json, itertools
import numpy as np
from scipy.stats import hypergeom, wilcoxon, spearmanr, kendalltau, pearsonr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

import pandas as pd

RESULTS = {}
FED_SHAP = None  # filled in main


# ====================================================================== E1
def exact_baseline(k, F):
    ms = np.arange(0, k + 1)
    p = hypergeom.pmf(ms, F, k, k)
    return float(np.sum(p * (ms / (2 * k - ms))))


def approx_baseline(k, F):
    return k ** 2 / (2 * k * F - k ** 2)


def ustat_ci(sets, alpha=0.05):
    """U-statistic mean, first-order projection variance zeta1, and CI.

    ESI@k = (B choose 2)^-1 sum_{b<b'} J(S_b,S_b') is a U-statistic of order 2
    with kernel J in [0,1].  Var(U) = 4 zeta1 / B + O(B^-2), where
    zeta1 = Var( E[J(S_1,S_2) | S_1] ).  zeta1 is estimated from the leave-one-out
    projections hbar_b = (B-1)^-1 sum_{j != b} J(S_b, S_j).
    """
    B = len(sets)
    Jm = np.zeros((B, B))
    for i in range(B):
        for j in range(i + 1, B):
            inter = len(sets[i] & sets[j])
            uni = len(sets[i] | sets[j])
            v = inter / uni if uni else 0.0
            Jm[i, j] = Jm[j, i] = v
    iu = np.triu_indices(B, 1)
    U = Jm[iu].mean()
    hbar = (Jm.sum(axis=1)) / (B - 1)
    zeta1 = hbar.var(ddof=1)
    se_u = 2.0 * np.sqrt(max(zeta1, 0.0) / B)
    z = 1.959963985
    # legacy (published) interval: sd of pairwise scores / sqrt(B)
    se_legacy = Jm[iu].std() / np.sqrt(B)
    # distribution-free Hoeffding bound for U-statistics (Hoeffding 1963):
    # P(|U - theta| >= t) <= 2 exp(-2 floor(B/2) t^2)
    m = B // 2
    t_hoeff = np.sqrt(np.log(2 / alpha) / (2 * m))
    return dict(esi=float(U), zeta1=float(zeta1), se_ustat=float(se_u),
                ci_ustat=[float(U - z * se_u), float(min(1.0, U + z * se_u))],
                se_legacy=float(se_legacy),
                ci_legacy=[float(U - z * se_legacy), float(min(1.0, U + z * se_legacy))],
                hoeffding_halfwidth=float(t_hoeff),
                ci_hoeffding=[float(max(0.0, U - t_hoeff)), float(min(1.0, U + t_hoeff))])


def run_e1(matrices):
    print("\n" + "=" * 70)
    print("E1  Exact ESI random baseline and U-statistic inference")
    print("=" * 70)
    base_rows = []
    for k in [3, 5, 10, 15]:
        ex, ap = exact_baseline(k, C.N_FEATURES), approx_baseline(k, C.N_FEATURES)
        base_rows.append({"k": k, "F": C.N_FEATURES, "approx_baseline": ap,
                          "exact_baseline": ex,
                          "relative_error_pct": 100 * (ap - ex) / ex})
        print(f"  k={k:2d}: approx={ap:.4f}  exact={ex:.4f}  "
              f"rel.err={100*(ap-ex)/ex:+.2f}%")

    # Monte-Carlo confirmation of the exact baseline
    rng = np.random.RandomState(C.SEED)
    mc = {}
    for k in [3, 5, 10, 15]:
        vals = []
        for _ in range(20000):
            a = set(rng.choice(C.N_FEATURES, k, replace=False).tolist())
            b = set(rng.choice(C.N_FEATURES, k, replace=False).tolist())
            vals.append(len(a & b) / len(a | b))
        mc[k] = float(np.mean(vals))
        print(f"  k={k:2d}: Monte-Carlo (20k draws) = {mc[k]:.4f}")

    ci_rows = []
    for name, M in matrices.items():
        for k in [5, 10]:
            sets = C.topk_sets(M, k, 50, C.SEED)
            d = ustat_ci(sets)
            ex = exact_baseline(k, C.N_FEATURES)
            j = C.pairwise_jaccard(sets)
            diffs = j - ex
            if np.allclose(diffs, diffs[0]):
                p = 0.0 if diffs[0] > 0 else 1.0
                stat = float("nan")
            else:
                stat, p = wilcoxon(diffs, alternative="greater")
            ci_rows.append({"model": name, "k": k, **d,
                            "exact_baseline": ex,
                            "ratio_exact": d["esi"] / ex,
                            "wilcoxon_p_vs_exact": float(p)})
            print(f"  {name:14s} ESI@{k:<2d}={d['esi']:.4f}  zeta1={d['zeta1']:.5f}  "
                  f"U-stat CI=[{d['ci_ustat'][0]:.4f},{d['ci_ustat'][1]:.4f}]  "
                  f"legacy CI=[{d['ci_legacy'][0]:.4f},{d['ci_legacy'][1]:.4f}]  "
                  f"Hoeffding +-{d['hoeffding_halfwidth']:.4f}  ratio(exact)={d['esi']/ex:.2f}x")
    RESULTS["e1_baselines"] = base_rows
    RESULTS["e1_monte_carlo"] = mc
    RESULTS["e1_ci"] = ci_rows


# ====================================================================== E2
def run_e2(matrices):
    print("\n" + "=" * 70)
    print("E2  Top-k sensitivity")
    print("=" * 70)
    rows = []
    for name, M in matrices.items():
        for k in [3, 5, 10, 15]:
            sets = C.topk_sets(M, k, 50, C.SEED)
            d = ustat_ci(sets)
            ex = exact_baseline(k, C.N_FEATURES)
            j = C.pairwise_jaccard(sets)
            diffs = j - ex
            if np.allclose(diffs, diffs[0]):
                p = 0.0 if diffs[0] > 0 else 1.0
            else:
                _, p = wilcoxon(diffs, alternative="greater")
            kunch = mean_pairwise(sets, kuncheva, k, C.N_FEATURES)
            rows.append({"model": name, "k": k, "esi": d["esi"],
                         "ci_lo": d["ci_ustat"][0], "ci_hi": d["ci_ustat"][1],
                         "exact_baseline": ex, "approx_baseline": approx_baseline(k, C.N_FEATURES),
                         "ratio_vs_exact": d["esi"] / ex,
                         "kuncheva": kunch,
                         "wilcoxon_p": float(p)})
            print(f"  {name:14s} k={k:2d}: ESI={d['esi']:.4f} "
                  f"[{d['ci_ustat'][0]:.3f},{d['ci_ustat'][1]:.3f}] "
                  f"base={ex:.4f} ratio={d['esi']/ex:.2f}x  Kuncheva={kunch:.4f}  p={p:.2e}")
    RESULTS["e2_topk"] = rows


# ====================================================================== E3
def run_e3(matrices):
    print("\n" + "=" * 70)
    print("E3  Bootstrap size B sensitivity (value, CI width, runtime)")
    print("=" * 70)
    rows = []
    Bs = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500]
    for name, M in matrices.items():
        for k in [5, 10]:
            for B in Bs:
                t0 = time.perf_counter()
                sets = C.topk_sets(M, k, B, C.SEED)
                d = ustat_ci(sets)
                el = time.perf_counter() - t0
                # runtime split: resampling+ranking vs pairwise Jaccard
                t1 = time.perf_counter(); _ = C.topk_sets(M, k, B, C.SEED)
                t_boot = time.perf_counter() - t1
                rows.append({"model": name, "k": k, "B": B, "esi": d["esi"],
                             "se_ustat": d["se_ustat"],
                             "ci_width": d["ci_ustat"][1] - d["ci_ustat"][0],
                             "hoeffding_halfwidth": d["hoeffding_halfwidth"],
                             "n_pairs": B * (B - 1) // 2,
                             "time_total_s": el, "time_bootstrap_s": t_boot,
                             "time_pairwise_s": max(el - t_boot, 0.0)})
            sub = [r for r in rows if r["model"] == name and r["k"] == k]
            ref = sub[-1]["esi"]
            print(f"  {name} k={k}:")
            for r in sub:
                print(f"    B={r['B']:4d}  ESI={r['esi']:.4f}  |dev vs B=500|={abs(r['esi']-ref):.4f}  "
                      f"CIw={r['ci_width']:.4f}  t={r['time_total_s']*1000:.2f} ms")
    RESULTS["e3_bootstrap"] = rows


# ============================================================ stability metrics
def kuncheva(A, B, k, F):
    """Kuncheva (2007) consistency index; 0 = chance, 1 = identical."""
    r = len(A & B)
    denom = k - k * k / F
    return (r - k * k / F) / denom if denom else 1.0


def lustgarten(A, B, k, F):
    """Lustgarten et al. (2009) adjusted stability."""
    r = len(A & B)
    denom = min(k, k) - max(0, 2 * k - F)
    return (r - k * k / F) / denom if denom else 1.0


def dice(A, B, k=None, F=None):
    return 2 * len(A & B) / (len(A) + len(B))


def jaccard(A, B, k=None, F=None):
    u = len(A | B)
    return len(A & B) / u if u else 0.0


def mean_pairwise(sets, fn, k, F):
    vals = [fn(sets[i], sets[j], k, F) for i, j in itertools.combinations(range(len(sets)), 2)]
    return float(np.mean(vals))


def nogueira(sets, F):
    """Nogueira, Sechidis & Brown (JMLR 2018) stability estimator.
    Phi = 1 - (mean_f s_f^2) / ( (kbar/F)(1 - kbar/F) ), 0 = chance, 1 = perfect."""
    M = len(sets)
    Z = np.zeros((M, F))
    for i, s in enumerate(sets):
        Z[i, list(s)] = 1.0
    pf = Z.mean(axis=0)
    sf2 = (M / (M - 1)) * pf * (1 - pf)          # unbiased per-feature variance
    kbar = Z.sum(axis=1).mean()
    denom = (kbar / F) * (1 - kbar / F)
    return float(1 - sf2.mean() / denom) if denom > 0 else 1.0


def rank_stability(shap_abs, B, seed, kind="spearman"):
    """Mean pairwise rank correlation between bootstrap importance vectors
    (uses the FULL feature ranking, not a top-k set)."""
    rng = np.random.RandomState(seed)
    n = shap_abs.shape[0]
    imps = []
    for _ in range(B):
        idx = rng.choice(n, size=n, replace=True)
        imps.append(np.abs(shap_abs[idx]).mean(axis=0))
    vals = []
    for i, j in itertools.combinations(range(B), 2):
        if kind == "spearman":
            v = spearmanr(imps[i], imps[j]).statistic
        else:
            v = kendalltau(imps[i], imps[j]).statistic
        vals.append(v)
    return float(np.mean(vals))


def canberra_stability(shap_abs, B, seed):
    """Normalised Canberra rank distance converted to a similarity in [0,1]
    (Jurman et al. 2008).  1 = identical rankings."""
    rng = np.random.RandomState(seed)
    n, F = shap_abs.shape
    ranks = []
    for _ in range(B):
        idx = rng.choice(n, size=n, replace=True)
        imp = np.abs(shap_abs[idx]).mean(axis=0)
        ranks.append(np.argsort(np.argsort(-imp)) + 1)
    # expected Canberra distance between two random permutations of length F
    rr = np.random.RandomState(0)
    exp_d = np.mean([np.sum(np.abs(a - b) / (a + b)) for a, b in
                     ((rr.permutation(F) + 1, rr.permutation(F) + 1) for _ in range(2000))])
    vals = []
    for i, j in itertools.combinations(range(B), 2):
        a, b = ranks[i], ranks[j]
        d = np.sum(np.abs(a - b) / (a + b))
        vals.append(1 - d / exp_d)
    return float(np.clip(np.mean(vals), -1, 1))


def all_stability_metrics(shap_abs, k=5, B=50, seed=42):
    sets = C.topk_sets(shap_abs, k, B, seed)
    F = shap_abs.shape[1]
    return {
        "ESI (Jaccard)": mean_pairwise(sets, jaccard, k, F),
        "Dice-Sorensen": mean_pairwise(sets, dice, k, F),
        "Kuncheva IC": mean_pairwise(sets, kuncheva, k, F),
        "Lustgarten": mean_pairwise(sets, lustgarten, k, F),
        "Nogueira Phi": nogueira(sets, F),
        "Spearman rho": rank_stability(shap_abs, B, seed, "spearman"),
        "Kendall tau": rank_stability(shap_abs, B, seed, "kendall"),
        "Canberra sim.": canberra_stability(shap_abs, B, seed),
    }


def run_e4(matrices):
    print("\n" + "=" * 70)
    print("E4  ESI vs established stability measures")
    print("=" * 70)

    # (a) values on the real SHAP matrices
    rows = []
    for name, M in matrices.items():
        d = all_stability_metrics(M, 5, 50, C.SEED)
        rows.append({"model": name, **d})
        print(f"  {name:14s} " + "  ".join(f"{k}={v:.3f}" for k, v in d.items()))

    # (b) chance level of every metric under uniformly random top-k selection
    rng = np.random.RandomState(C.SEED)
    rand_sets = [set(rng.choice(C.N_FEATURES, 5, replace=False).tolist()) for _ in range(50)]
    rand_imps = rng.rand(50, C.N_FEATURES)
    chance = {
        "ESI (Jaccard)": mean_pairwise(rand_sets, jaccard, 5, C.N_FEATURES),
        "Dice-Sorensen": mean_pairwise(rand_sets, dice, 5, C.N_FEATURES),
        "Kuncheva IC": mean_pairwise(rand_sets, kuncheva, 5, C.N_FEATURES),
        "Lustgarten": mean_pairwise(rand_sets, lustgarten, 5, C.N_FEATURES),
        "Nogueira Phi": nogueira(rand_sets, C.N_FEATURES),
        "Spearman rho": float(np.mean([spearmanr(rand_imps[i], rand_imps[j]).statistic
                                       for i, j in itertools.combinations(range(50), 2)])),
        "Kendall tau": float(np.mean([kendalltau(rand_imps[i], rand_imps[j]).statistic
                                      for i, j in itertools.combinations(range(50), 2)])),
    }
    print("\n  Empirical chance level (uniform random selection, 50 replicates):")
    for k_, v in chance.items():
        print(f"    {k_:16s} {v:+.4f}")

    # (c) degradation continuum: inject increasing multiplicative noise into the
    #     SHAP matrix and track every metric.  Establishes that ESI is monotone
    #     in explanation degradation and agrees with established measures.
    M = matrices["MLP (KernelSHAP)"]
    scale = np.abs(M).mean()
    cont = []
    for sigma in [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]:
        r = np.random.RandomState(C.SEED)
        Mn = np.abs(M + r.normal(0, sigma * scale, size=M.shape))
        d = all_stability_metrics(Mn, 5, 50, C.SEED)
        cont.append({"noise_sigma_rel": sigma, **d})
        print(f"  sigma={sigma:4.2f}  " + "  ".join(f"{a}={b:.3f}" for a, b in d.items()))

    cdf = pd.DataFrame(cont)
    corr = {}
    for m in cdf.columns:
        if m == "noise_sigma_rel" or m == "ESI (Jaccard)":
            continue
        corr[m] = {
            "pearson_vs_ESI": float(pearsonr(cdf["ESI (Jaccard)"], cdf[m]).statistic),
            "spearman_vs_ESI": float(spearmanr(cdf["ESI (Jaccard)"], cdf[m]).statistic),
        }
    print("\n  Agreement with ESI across the degradation continuum:")
    for m, v in corr.items():
        print(f"    {m:16s} Pearson r={v['pearson_vs_ESI']:+.3f}  "
              f"Spearman rho={v['spearman_vs_ESI']:+.3f}")

    RESULTS["e4_metrics_on_data"] = rows
    RESULTS["e4_chance_levels"] = chance
    RESULTS["e4_degradation_continuum"] = cont
    RESULTS["e4_agreement_with_esi"] = corr
    cdf.to_csv(os.path.join(C.OUT, "e4_degradation_continuum.csv"), index=False)


# ====================================================================== main
def main():
    rf = np.load(os.path.join(C.RESULTS, "rf_shap_abs.npy"))
    mlp = np.load(os.path.join(C.RESULTS, "mlp_shap_abs.npy"))
    matrices = {"RF (TreeSHAP)": rf, "MLP (KernelSHAP)": mlp}

    fed = os.path.join(C.OUT, "shap_abs_alpha0.5.npy")
    if os.path.exists(fed):
        matrices["FedSHAP-WSN"] = np.load(fed)

    run_e1(matrices)
    run_e2(matrices)
    run_e3(matrices)
    run_e4(matrices)

    C.jsave(RESULTS, "e1_e4_results.json")
    for key in ["e1_baselines", "e1_ci", "e2_topk", "e3_bootstrap",
                "e4_metrics_on_data", "e4_degradation_continuum"]:
        pd.DataFrame(RESULTS[key]).to_csv(os.path.join(C.OUT, f"{key}.csv"), index=False)
    print("\nDONE E1-E4")


if __name__ == "__main__":
    main()
