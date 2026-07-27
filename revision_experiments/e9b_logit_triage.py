"""E9b - The linear threshold-adaptation rule of Eq. (14) saturates.

With a base threshold of 0.95, theta_eff = theta * (1 + alpha * gap) exceeds the
clipping ceiling of 0.999 for almost every (tau, alpha, ESI) combination, so the
mechanism degenerates to a two-state switch.  This script quantifies that
saturation and evaluates a logit-space alternative that stays graded:

    logit(theta_eff) = logit(theta_y) + lambda * max(0, tau_ESI - ESI)

which maps to (0,1) by construction and therefore needs no clipping.
"""
import os, sys
import numpy as np
from sklearn.metrics import fbeta_score, f1_score, accuracy_score, matthews_corrcoef

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import pandas as pd


def logit(p):
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def linear_theta(base, tau, alpha, esi):
    return float(np.clip(base * (1 + alpha * max(0.0, tau - esi)), 0.0, 0.999))


def logit_theta(base, tau, lam, esi):
    return float(sigmoid(logit(base) + lam * max(0.0, tau - esi)))


def evaluate(proba, y, th):
    cls = proba.argmax(axis=1)
    conf = proba.max(axis=1)
    acc = conf >= th
    if acc.sum() == 0:
        return dict(coverage=0.0, f05=0.0, f1=0.0, accuracy=0.0, mcc=0.0)
    yc, pc = y[acc], cls[acc]
    return dict(coverage=float(acc.mean()),
                f05=float(fbeta_score(yc, pc, beta=0.5, average="macro", zero_division=0)),
                f1=float(f1_score(yc, pc, average="macro", zero_division=0)),
                accuracy=float(accuracy_score(yc, pc)),
                mcc=float(matthews_corrcoef(yc, pc)),
                n_uncertain=int((~acc).sum()))


def main():
    proba = np.load(os.path.join(C.RESULTS, "fed_probabilities.npy"))
    y = np.load(os.path.join(C.RESULTS, "y_test_fed.npy"))
    base, tau = 0.95, 0.8

    esis = [0.949, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.174]

    rows = []
    for esi in esis:
        r = {"esi": esi, "gap": max(0.0, tau - esi)}
        for alpha in [0.1, 0.5, 1.0]:
            th = linear_theta(base, tau, alpha, esi)
            m = evaluate(proba, y, th)
            r[f"lin_a{alpha}_theta"] = th
            r[f"lin_a{alpha}_cov"] = m["coverage"]
            r[f"lin_a{alpha}_f05"] = m["f05"]
        for lam in [2.0, 5.0, 10.0]:
            th = logit_theta(base, tau, lam, esi)
            m = evaluate(proba, y, th)
            r[f"log_l{lam}_theta"] = th
            r[f"log_l{lam}_cov"] = m["coverage"]
            r[f"log_l{lam}_f05"] = m["f05"]
        rows.append(r)

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("--- Effective threshold as ESI degrades (base = 0.95, tau = 0.8) ---")
    print(df[["esi", "gap", "lin_a0.1_theta", "lin_a0.5_theta", "lin_a1.0_theta",
              "log_l2.0_theta", "log_l5.0_theta", "log_l10.0_theta"]].round(4).to_string(index=False))
    print("\n--- Coverage (%) ---")
    cov = df[["esi", "lin_a0.1_cov", "lin_a0.5_cov", "lin_a1.0_cov",
              "log_l2.0_cov", "log_l5.0_cov", "log_l10.0_cov"]].copy()
    for c in cov.columns[1:]:
        cov[c] = cov[c] * 100
    print(cov.round(2).to_string(index=False))
    print("\n--- F0.5 on covered instances ---")
    print(df[["esi", "lin_a0.1_f05", "lin_a0.5_f05", "lin_a1.0_f05",
              "log_l2.0_f05", "log_l5.0_f05", "log_l10.0_f05"]].round(4).to_string(index=False))

    # saturation statistics
    n_sat = 0
    tot = 0
    for tau_ in [0.6, 0.7, 0.8, 0.9, 0.95]:
        for alpha in [0.1, 0.25, 0.5, 0.75, 1.0]:
            for esi in esis:
                tot += 1
                raw = base * (1 + alpha * max(0.0, tau_ - esi))
                if raw > 0.999:
                    n_sat += 1
    print(f"\nLinear rule hits the 0.999 ceiling in {n_sat}/{tot} "
          f"({100*n_sat/tot:.1f}%) of the (tau, alpha, ESI) grid.")
    print("Logit rule saturates in 0/%d (it is bounded by construction)." % tot)

    df.to_csv(os.path.join(C.OUT, "e9b_logit_triage.csv"), index=False)
    C.jsave({"rows": rows, "linear_saturation_fraction": n_sat / tot}, "e9b_logit.json")


if __name__ == "__main__":
    main()
