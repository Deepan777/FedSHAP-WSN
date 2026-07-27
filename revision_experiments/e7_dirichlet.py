"""E7 - Severe non-IID heterogeneity sweep (Reviewer 1, comment 26).

Re-runs the complete FedSHAP-WSN FedProx training loop at Dirichlet
concentration alpha in {0.1, 0.3, 0.5, 1.0}, keeping every other setting
identical to the primary experiment (C=10, G=30, E=5, lr=1e-3, mu=0.01, seed 42).

Reports: global accuracy/macro-F1/MCC/macro-AUC, per-client spread, a
heterogeneity index, and the global ESI@5 of the converged model.
"""
import os, sys, time, copy, json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                             roc_auc_score, balanced_accuracy_score)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

torch.set_num_threads(max(1, os.cpu_count() - 1))

ALPHAS = [0.1, 0.3, 0.5, 1.0]
NUM_CLIENTS = C.CONFIG["fed_num_clients"]
ROUNDS = C.CONFIG["fed_rounds"]
LOCAL_EPOCHS = C.CONFIG["fed_local_epochs"]
LR = C.CONFIG["fed_lr"]
MU = C.CONFIG["fed_mu"]
BS = C.CONFIG["mlp_batch_size"]


def partition_data_dirichlet(X, y, num_clients, alpha, seed=42):
    """Identical to NB3 partitioning."""
    rng = np.random.RandomState(seed)
    n_classes = len(np.unique(y))
    client_indices = [[] for _ in range(num_clients)]
    for cls in range(n_classes):
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        proportions = rng.dirichlet(np.ones(num_clients) * alpha)
        proportions = proportions / proportions.sum()
        splits = (proportions * len(cls_indices)).astype(int)
        splits[-1] = len(cls_indices) - splits[:-1].sum()
        cur = 0
        for cid in range(num_clients):
            end = cur + splits[cid]
            client_indices[cid].extend(cls_indices[cur:end].tolist())
            cur = end
    for i in range(num_clients):
        rng.shuffle(client_indices[i])
    return client_indices


def local_update_fedprox(model, global_model, loader, lr, epochs, mu):
    model.train()
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    crit = nn.CrossEntropyLoss()
    gp = {n: p.clone().detach() for n, p in global_model.named_parameters()}
    for _ in range(epochs):
        for Xb, yb in loader:
            opt.zero_grad()
            loss = crit(model(Xb), yb)
            if mu > 0:
                prox = 0.0
                for n, p in model.named_parameters():
                    if n in gp:
                        prox = prox + ((p - gp[n]) ** 2).sum()
                loss = loss + (mu / 2.0) * prox
            loss.backward()
            opt.step()


def aggregate(global_model, client_models, sizes):
    total = sum(sizes)
    gs = global_model.state_dict()
    for k in gs:
        gs[k] = torch.zeros_like(gs[k], dtype=torch.float32)
    for cm, sz in zip(client_models, sizes):
        w = sz / total
        cs = cm.state_dict()
        for k in gs:
            gs[k] += w * cs[k].float()
    global_model.load_state_dict(gs)
    return global_model


def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        logits = model(torch.FloatTensor(X))
        proba = torch.softmax(logits, 1).numpy()
        pred = logits.argmax(1).numpy()
    out = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
    }
    try:
        out["macro_auc"] = roc_auc_score(y, proba, multi_class="ovr", average="macro")
    except Exception:
        out["macro_auc"] = float("nan")
    return out, pred, proba


def heterogeneity_index(client_indices, y, n_classes):
    """Mean total-variation distance between each client's label distribution
    and the global label distribution. 0 = IID, ->1 = fully disjoint."""
    glob = np.bincount(y, minlength=n_classes) / len(y)
    tvs = []
    for idx in client_indices:
        if len(idx) == 0:
            continue
        p = np.bincount(y[idx], minlength=n_classes) / len(idx)
        tvs.append(0.5 * np.abs(p - glob).sum())
    return float(np.mean(tvs))


def main():
    Xtr, ytr = C.load_split("train")
    Xv, yv = C.load_split("val")
    Xte, yte = C.load_split("test")
    print(f"data: {Xtr.shape} train / {Xte.shape} test", flush=True)

    import shap
    bg_rng = np.random.RandomState(C.SEED)
    X_bg = Xtr[bg_rng.choice(len(Xtr), C.CONFIG["shap_background_size"], replace=False)]
    shap_eval_idx = bg_rng.choice(len(Xte), 300, replace=False)
    X_shap_eval = Xte[shap_eval_idx]

    all_rows, conv_rows, client_rows = [], [], []

    for alpha in ALPHAS:
        t_alpha = time.time()
        print(f"\n{'='*60}\nDirichlet alpha = {alpha}\n{'='*60}", flush=True)
        torch.manual_seed(C.SEED)
        np.random.seed(C.SEED)

        client_indices = partition_data_dirichlet(Xtr, ytr, NUM_CLIENTS, alpha, C.SEED)
        het = heterogeneity_index(client_indices, ytr, C.NUM_CLASSES)
        sizes = [len(ix) for ix in client_indices]
        print(f"  client sizes: {sizes}")
        print(f"  heterogeneity index (mean TV distance): {het:.4f}", flush=True)

        loaders = []
        for ix in client_indices:
            ds = TensorDataset(torch.FloatTensor(Xtr[ix]), torch.LongTensor(ytr[ix]))
            loaders.append(DataLoader(ds, batch_size=BS, shuffle=True, drop_last=False))

        gm = C.WSN_MLP(C.N_FEATURES, C.NUM_CLASSES, C.CONFIG["mlp_hidden_1"],
                       C.CONFIG["mlp_hidden_2"], C.CONFIG["mlp_dropout"])

        round_times = []
        for r in range(ROUNDS):
            t0 = time.time()
            cms = []
            for cid in range(NUM_CLIENTS):
                lm = C.WSN_MLP(C.N_FEATURES, C.NUM_CLASSES, C.CONFIG["mlp_hidden_1"],
                               C.CONFIG["mlp_hidden_2"], C.CONFIG["mlp_dropout"])
                lm.load_state_dict(copy.deepcopy(gm.state_dict()))
                local_update_fedprox(lm, gm, loaders[cid], LR, LOCAL_EPOCHS, MU)
                cms.append(lm)
            gm = aggregate(gm, cms, sizes)
            rt = time.time() - t0
            round_times.append(rt)
            m, _, _ = evaluate(gm, Xte, yte)
            conv_rows.append({"alpha": alpha, "round": r + 1, **m, "round_time_s": rt})
            if (r + 1) % 5 == 0 or r == 0:
                print(f"  round {r+1:2d}/{ROUNDS}: acc={m['accuracy']:.4f} "
                      f"f1={m['macro_f1']:.4f} mcc={m['mcc']:.4f} ({rt:.1f}s)", flush=True)

        final, pred, proba = evaluate(gm, Xte, yte)

        # per-client (last-round local models) performance spread
        caccs = []
        for i, cm in enumerate(cms):
            cmet, _, _ = evaluate(cm, Xte, yte)
            caccs.append(cmet["accuracy"])
            client_rows.append({"alpha": alpha, "client": i, "n_samples": sizes[i],
                                **cmet})

        # ESI of the converged global model under this heterogeneity level
        gm.eval()

        def predict_fn(x):
            with torch.no_grad():
                return torch.softmax(gm(torch.FloatTensor(x)), 1).numpy()

        t_shap = time.time()
        expl = shap.KernelExplainer(predict_fn, X_bg)
        sv = expl.shap_values(X_shap_eval, nsamples=C.CONFIG["shap_nsamples"], silent=True)
        shap_time = time.time() - t_shap
        if isinstance(sv, list):
            shap_abs = np.mean([np.abs(s) for s in sv], axis=0)
        elif np.ndim(sv) == 3:
            shap_abs = np.abs(sv).mean(axis=2)
        else:
            shap_abs = np.abs(sv)

        esi5 = C.compute_esi(shap_abs, 5, 50, C.SEED)
        esi10 = C.compute_esi(shap_abs, 10, 50, C.SEED)
        top5 = [C.FEATURE_NAMES[i] for i in np.argsort(shap_abs.mean(0))[-5:][::-1]]

        row = {
            "alpha": alpha,
            "heterogeneity_tv": het,
            "min_client_samples": int(min(sizes)),
            "max_client_samples": int(max(sizes)),
            **{k: float(v) for k, v in final.items()},
            "client_acc_min": float(np.min(caccs)),
            "client_acc_max": float(np.max(caccs)),
            "client_acc_mean": float(np.mean(caccs)),
            "client_acc_std": float(np.std(caccs)),
            "esi_at_5": float(esi5[0]),
            "esi_at_5_ci_lo": float(esi5[2]),
            "esi_at_5_ci_hi": float(esi5[3]),
            "esi_at_10": float(esi10[0]),
            "top5_features": top5,
            "mean_round_time_s": float(np.mean(round_times)),
            "total_train_time_s": float(np.sum(round_times)),
            "shap_time_s": float(shap_time),
        }
        all_rows.append(row)
        np.save(os.path.join(C.OUT, f"shap_abs_alpha{alpha}.npy"), shap_abs)
        torch.save(gm.state_dict(), os.path.join(C.OUT, f"fed_model_alpha{alpha}.pt"))
        print(f"  FINAL alpha={alpha}: acc={final['accuracy']:.4f} "
              f"f1={final['macro_f1']:.4f} mcc={final['mcc']:.4f} "
              f"auc={final['macro_auc']:.4f} ESI@5={esi5[0]:.4f} "
              f"[{time.time()-t_alpha:.0f}s]", flush=True)

    C.jsave({"alpha_sweep": all_rows}, "e7_dirichlet.json")
    import pandas as pd
    pd.DataFrame(all_rows).to_csv(os.path.join(C.OUT, "e7_dirichlet_summary.csv"), index=False)
    pd.DataFrame(conv_rows).to_csv(os.path.join(C.OUT, "e7_dirichlet_convergence.csv"), index=False)
    pd.DataFrame(client_rows).to_csv(os.path.join(C.OUT, "e7_dirichlet_perclient.csv"), index=False)
    print("\nDONE E7")


if __name__ == "__main__":
    main()
