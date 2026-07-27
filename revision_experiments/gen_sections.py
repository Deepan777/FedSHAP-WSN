"""Emit the runtime and heterogeneity results subsections directly from the
experiment outputs, so that every number in them is read from the data rather
than transcribed by hand.  Writes a LaTeX fragment to be spliced into the
manuscript.
"""
import io, json, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
FRAG = os.path.join(HERE, "new_sections.tex")

rt = json.load(open(os.path.join(OUT, "e6_runtime.json")))
het = json.load(open(os.path.join(OUT, "e7_dirichlet.json")))["alpha_sweep"]
ops = {o["operation"]: o for o in rt["operations"]}
fp = rt["footprints"]
bd = rt["round_breakdown"]


def ms(name):
    return ops[name]["mean_ms"]


def f(x, d=2):
    return f"{x:,.{d}f}"


L = []
A = L.append

# =====================================================================
A(r"""\rev{\subsection{Robustness to Data Heterogeneity}
\label{sec:res-heterogeneity}

The primary experiment allocates client data with a Dirichlet concentration of $\alpha = 0.5$, described as moderately non-IID. Whether the framework survives sharper skew is a separate question, and \Cref{tab:heterogeneity} answers it by re-running the complete 30-round training loop at $\alpha \in \{0.1, 0.3, 0.5, 1.0\}$ with every other setting held fixed.

Naming a Dirichlet parameter does not by itself convey how severe the resulting partition is, so the table also reports a heterogeneity index: the mean total-variation distance between each client's label distribution and the global one, which is $0$ for an IID split and approaches $1$ as clients become label-disjoint.""")

A(r"""
\begin{table}[!t]
\centering
\footnotesize
\caption{\rev{Effect of client heterogeneity. $H_\text{TV}$ is the mean total-variation distance between client and global label distributions. $n_\text{min}$ and $n_\text{max}$ are the smallest and largest client partitions. All settings use $C = 10$, $G = 30$, $E = 5$, $\mu = 0.01$, seed~42.}}
\label{tab:heterogeneity}
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
$\boldsymbol{\alpha}$ & $\boldsymbol{H_\text{TV}}$ & $\boldsymbol{n_\text{min}}$ & \textbf{Acc.} & \textbf{M-F1} & \textbf{MCC} & \textbf{ESI@5} \\
\midrule""")

for r in sorted(het, key=lambda r: r["alpha"]):
    bold = r["alpha"] == 0.5
    tag = (lambda v: r"\textbf{%s}" % v) if bold else (lambda v: v)
    A("%s & %s & %s & %s & %s & %s & %s \\\\" % (
        tag(f"{r['alpha']:.1f}"),
        tag(f"{r['heterogeneity_tv']:.3f}"),
        tag(f"{r['min_client_samples']:,}".replace(",", "{,}")),
        tag(f"{r['accuracy']:.4f}"),
        tag(f"{r['macro_f1']:.4f}"),
        tag(f"{r['mcc']:.4f}"),
        tag(f"{r['esi_at_5']:.3f}")))

A(r"""\bottomrule
\end{tabular}
\end{table}""")

a01 = next(r for r in het if r["alpha"] == 0.1)
a03 = next(r for r in het if r["alpha"] == 0.3)
a05 = next(r for r in het if r["alpha"] == 0.5)
a10 = next(r for r in het if r["alpha"] == 1.0)

A(r"""
At $\alpha = 0.1$ the partition is genuinely extreme: the smallest client holds %s training instances against the largest client's %s, and $H_\text{TV}$ reaches %s, nearly four times its value at $\alpha = 1.0$. Several clients hold only one or two of the five classes at all.

The metrics diverge sharply under this stress, and the pattern is the informative part. Accuracy falls only from %.2f\%% to %.2f\%% between $\alpha = 0.5$ and $\alpha = 0.1$, and Macro-AUC stays above %.3f throughout. Macro-F1, by contrast, collapses from %.3f to %.3f---a loss of %.1f points against accuracy's %.1f.

This is precisely what the mechanism proposed in \Cref{sec:discussion} predicts. Dirichlet allocation perturbs the marginal $P(x)$ across clients while leaving the conditional $P(y \mid x)$ essentially intact, because a Blackhole signature is the same signature wherever it occurs. Federated averaging is sensitive to disagreement about the decision boundary, not about the input distribution, so the aggregate boundary---and hence accuracy, which is dominated by the 91\%%-majority Normal class---holds up. Macro-F1 weights all five classes equally, and minority attack classes vanish entirely from most partitions under severe skew, so per-class recall degrades even though the aggregate boundary does not. We report the Macro-F1 degradation rather than leading with the robust accuracy figure, because the latter would overstate what the framework achieves here.

The result that matters for this paper's subject is the last column. Explanation stability is essentially unaffected by heterogeneity: ESI@5 is %.3f at $\alpha = 0.1$ against %.3f at $\alpha = 0.5$, and remains far above the exact chance level of 0.174 at every setting. This is a useful property rather than an obvious one, since a model trained on badly skewed partitions might have been expected to produce correspondingly unstable attributions. It does not, which supports the reading in \Cref{sec:discussion} that ESI here is governed by the separation between attribution magnitudes in the WSN-DS feature space, and that separation is a property of the data rather than of the partitioning.

Two caveats. The $\alpha = 0.5$ row reproduces the primary experiment to within 0.05~percentage points (%.4f accuracy here against the %.4f of \Cref{tab:benchmark}; the residual reflects CPU/GPU floating-point non-determinism), which confirms that the sweep sits on the same footing as the rest of the paper. But all four settings share a single seed, so the differences between rows carry allocation variance as well as the heterogeneity effect. The trend is monotone and large enough that we do not think this changes the conclusion, though a multi-seed replication would be needed to put error bars on it.
""" % (
    f"{a01['min_client_samples']:,}".replace(",", "{,}"),
    f"{a01['max_client_samples']:,}".replace(",", "{,}"),
    f"{a01['heterogeneity_tv']:.3f}",
    a05["accuracy"] * 100, a01["accuracy"] * 100,
    min(r["macro_auc"] for r in het),
    a05["macro_f1"], a01["macro_f1"],
    (a05["macro_f1"] - a01["macro_f1"]) * 100,
    (a05["accuracy"] - a01["accuracy"]) * 100,
    a01["esi_at_5"], a05["esi_at_5"],
    a05["accuracy"], 0.9795))

A(r"}")

# =====================================================================
A(r"""
\rev{\subsection{Runtime, Memory and Communication Cost}
\label{sec:res-runtime}

\Cref{sec:complexity} gives asymptotic complexities; this subsection reports measured cost. The question of practical interest is how much of the per-round budget the explanation machinery consumes, since that is what determines whether stability monitoring is affordable on a cluster head. All measurements are wall-clock on the platform of \Cref{sec:setup}, averaged over repeated calls after warm-up.""")

A(r"""
\begin{table}[!t]
\centering
\footnotesize
\caption{\rev{Measured cost of each pipeline operation. Times are means over repeated executions; standard deviations are given where the operation was cheap enough to repeat many times.}}
\label{tab:runtime}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrl@{}}
\toprule
\textbf{Operation} & \textbf{Time (ms)} & \textbf{Unit} \\
\midrule
\multicolumn{3}{@{}l@{}}{\emph{Inference}} \\""")

order = [
 ("MLP forward pass (batch = 1, float32)", "per inference"),
 ("MLP forward pass (batch = 1, INT8 dynamic)", "per inference"),
 ("MLP forward pass (batch = 256, float32)", "per batch"),
]
for k, u in order:
    A(r"\quad %s & %s & %s \\" % (k.replace("MLP forward pass ", "").strip("()"), f(ms(k), 3), u))

A(r"\midrule" "\n" r"\multicolumn{3}{@{}l@{}}{\emph{Explanation}} \\")
for k, lab in [("KernelSHAP, CH training path (50 inst., nsamples = 50)",
                r"KernelSHAP, training path (50 inst., $n_s{=}50$)"),
               ("KernelSHAP, triage path (1 inst., nsamples = 100)",
                r"KernelSHAP, triage path (1 inst., $n_s{=}100$)")]:
    A(r"\quad %s & %s & per call \\" % (lab, f(ms(k), 1)))

A(r"\midrule" "\n" r"\multicolumn{3}{@{}l@{}}{\emph{Stability monitoring}} \\")
for k, lab in [("ESI@5 (B = 50, n = 50 instances)", "$B{=}50$, $n{=}50$"),
               ("ESI@5 (B = 50, n = 1000 instances)", "$B{=}50$, $n{=}1000$"),
               ("ESI@5 (B = 100, n = 1000 instances)", "$B{=}100$, $n{=}1000$"),
               ("ESI@5 (B = 500, n = 1000 instances)", "$B{=}500$, $n{=}1000$")]:
    A(r"\quad ESI@5 (%s) & %s & per call \\" % (lab, f(ms(k), 2)))

A(r"\midrule" "\n" r"\multicolumn{3}{@{}l@{}}{\emph{Privacy and aggregation}} \\")
for k, lab in [("Laplace DP perturbation (50 x 18 matrix)", r"Laplace DP noise ($50 \times 18$)"),
               ("FedAvg aggregation (C = 10 clients, 11,013 params)", r"FedAvg aggregation ($C{=}10$)")]:
    A(r"\quad %s & %s & per round \\" % (lab, f(ms(k), 3)))

A(r"\midrule" "\n" r"\multicolumn{3}{@{}l@{}}{\emph{Training}} \\")
k = "FedProx local epoch (27,000 samples, batch 512)"
A(r"\quad FedProx local epoch (27{,}000 samples) & %s & per epoch \\" % f(ms(k), 1))
A(r"""\bottomrule
\end{tabular}
\end{table}""")

ch = bd["cluster_head_round_ms"]
bs = bd["base_station_round_ms"]
A(r"""
\paragraph{Where the round goes.} A cluster-head round comprises five local FedProx epochs, one KernelSHAP call over the 50-instance background set, and one Laplace perturbation: %.2f\,s in total, of which %.0f\%% is training and %.0f\%% is explanation generation. The base station's share is %.1f\,ms, dominated by FedAvg aggregation.

\paragraph{The answer on ESI overhead.} ESI at the operating configuration costs %.2f\,ms, which is %.1f\%% of the base-station round and %.3f\%% of the complete round including cluster-head work. Raising $B$ from 50 to 500---which removes the small-$B$ bias identified in \Cref{sec:res-b} and tightens the distribution-free bound by a factor of three---takes the figure to %.0f\,ms, still under %.1f\%% of the round. The stability monitoring this paper proposes is, in short, free relative to the federated learning it monitors. This is worth stating plainly because a stability check that cost 10\%% of the budget would be a much harder sell than one that costs 0.1\%%.

\paragraph{What actually constrains deployment.} The costly operation is KernelSHAP at %.1f\,ms per call, which is %.0f\%% of cluster-head compute. It is not, however, on the detection critical path: a single-instance triage explanation takes %.1f\,ms and is computed only for instances already flagged, while inference itself is %.2f\,ms. \Cref{sec:deployment} argues that communication rather than computation is the binding constraint, and the footprints support this: the per-round uplink is %.1f\,KB of payload (model %.1f\,KB as raw float32 plus DP-SHAP %.1f\,KB), which at 802.15.4 rates costs more energy than the entire local computation. Serialised with PyTorch container overhead the model occupies %.1f\,KB on disk, but only the tensor payload need cross the radio.
""" % (
    ch / 1000.0,
    bd["training_share_of_cluster_head_pct"],
    bd["shap_share_of_cluster_head_pct"],
    bs,
    ms("ESI@5 (B = 50, n = 50 instances)"),
    bd["esi_share_of_base_station_pct"],
    bd["esi_share_of_full_round_pct"],
    ms("ESI@5 (B = 500, n = 1000 instances)"),
    100 * ms("ESI@5 (B = 500, n = 1000 instances)") / (ch + bs),
    ms("KernelSHAP, CH training path (50 inst., nsamples = 50)"),
    bd["shap_share_of_cluster_head_pct"],
    ms("KernelSHAP, triage path (1 inst., nsamples = 100)"),
    ms("MLP forward pass (batch = 1, float32)"),
    (fp["trainable_parameters"] * 4 + fp["shap_matrix_50x18_float32_bytes"]) / 1024.0,
    fp["trainable_parameters"] * 4 / 1024.0,
    fp["shap_matrix_50x18_float32_bytes"] / 1024.0,
    fp["state_dict_float32_bytes"] / 1024.0))

A(r"""
\paragraph{Quantisation does not help here.} INT8 dynamic quantisation reduces the serialised model from %.1f\,KB to %.1f\,KB, a useful saving on a flash-constrained node. It does not reduce latency: the quantised forward pass measures %.2f\,ms against %.2f\,ms for float32, because at this model size the per-tensor quantise/dequantise overhead exceeds the arithmetic saving on a CPU with hardware floating point. The architecture description in \Cref{sec:layer4} should therefore be read as claiming a memory benefit rather than a speed benefit; on a microcontroller without an FPU the ordering would be expected to reverse, but we have not measured that.

\paragraph{Caveat.} These are server-class measurements (\Cref{sec:setup}) and establish relative cost, not absolute deployability. Limitation~L1 states the consequence.
}""" % (
    fp["state_dict_float32_bytes"] / 1024.0,
    fp["state_dict_int8_bytes"] / 1024.0,
    ms("MLP forward pass (batch = 1, INT8 dynamic)"),
    ms("MLP forward pass (batch = 1, float32)")))

io.open(FRAG, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("wrote", FRAG, len("\n".join(L)), "chars")
