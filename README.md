# FedSHAP-WSN

[![DOI](https://img.shields.io/badge/DOI-pending--Zenodo--archival-lightgrey)]()

Code accompanying:

> A. Helen Sharmila, P. Deepanramkumar, "Explanation Stability Assessment for Federated Explainable Intrusion Detection in Wireless Sensor Networks," *Array* (under review, major revision).

Repository: https://github.com/Deepan777/FedSHAP-WSN

FedSHAP-WSN is a federated explainable intrusion detection framework for LEACH-topology wireless sensor networks. Its principal contribution is the **Explanation Stability Index (ESI)**, a bootstrap Jaccard statistic that quantifies whether SHAP feature-attribution rankings are reproducible under resampling, together with an exact chance-level baseline, a $U$-statistic confidence interval, and a distribution-free finite-sample bound. ESI is coupled to a per-class detection threshold and combined with a clipped differentially private SHAP-release mechanism and a leakage-aware evaluation protocol (WSN-DS-LAE) for the WSN-DS benchmark.

## Repository structure

```
GitHub/
├── notebooks/              Six-stage pipeline used to produce the paper's primary results
│   ├── NB1_Setup_Data.ipynb            Data loading, WSN-DS-LAE identity-grouped split, preprocessing
│   ├── NB2_Baselines_SHAP.ipynb        LR/RF/XGBoost/MLP baselines, SHAP, ESI (Table 8-10)
│   ├── NB3_Federated_DP.ipynb          FedProx/FedAvg training, DP-SHAP sweep (Table 9, 15)
│   ├── NB4_Threshold_Multi.ipynb       Adaptive ESI threshold, UNSW-NB15/N-BaIoT transfer (Table 18, 25)
│   ├── NB5_Ablations_Stats.ipynb       Ablations, McNemar/Friedman/bootstrap-CI tests (Table 20, 24)
│   └── NB6_Figures_Repro.ipynb         Figure generation, reproducibility checksums
├── src/
│   └── utils.py             Shared utilities: WSN_MLP model, evaluate_model, compute_esi,
│                             esi_random_baseline (approximate form), add_laplace_noise, training loop
├── config/
│   └── config.json          Single configuration shared across all notebooks (seed, hyperparameters,
│                             label maps, directory layout)
├── revision_experiments/    Added during the major-revision round; each script is self-contained
│   ├── common.py                    Shared loaders; exact ESI baseline, U-statistic CI, Hoeffding bound
│   ├── e1_theory_k_b_metrics.py     Exact chance level, top-k sweep, bootstrap-B sweep,
│   │                                 comparison against 7 established stability measures (Sec. 5.7-5.9)
│   ├── e5_explainers.py             Six attribution methods under one protocol (Sec. 5.10, Table 14)
│   ├── e6_e9_runtime_triage.py      Runtime/memory/communication profiling; triage (τ,α) grid
│   │                                 (Sec. 5.14, 5.17)
│   ├── e7_dirichlet.py              Dirichlet α ∈ {0.1,0.3,0.5,1.0} heterogeneity sweep (Sec. 5.16)
│   ├── e8_dp_rigorous.py            Clipped DP-SHAP mechanisms (M-A/M-B/M-C) + Renyi accounting
│   │                                 (Thm. 1, Sec. 5.12)
│   ├── e9b_logit_triage.py          Log-odds threshold reformulation, saturation analysis (Eq. 18)
│   ├── e10_extra.py                 Per-class recall under heterogeneity; ESI computational scaling
│   └── gen_sections.py              Emits manuscript LaTeX fragments directly from result files
├── results/summary_tables/  Small CSV/JSON outputs of the revision_experiments scripts (the
│                             manuscript's Tables 10-23 are generated from these files)
├── requirements.txt
└── LICENSE
```

## Reproducing the primary results (NB1-NB6)

The notebooks were developed and run on Kaggle (single NVIDIA Tesla P100, Python 3.10). Each notebook's first cell copies the previous notebook's output dataset from `/kaggle/input/...`; see the markdown cell at the top of each notebook for the exact "Add Data" step. To run outside Kaggle, replace the `PREV_OUTPUT` / `WORKING_DIR` paths in the first code cell of each notebook with local paths, place `config/config.json` and `src/utils.py` at `<working_dir>/config/config.json` and `<working_dir>/utils.py`, and supply the WSN-DS dataset (Almomani et al., 2016) at the path referenced by `config["input_paths"]["wsn_ds"]`.

Run order: `NB1 → NB2 → NB3 → NB4 → NB5 → NB6`. Each notebook's markdown header states its estimated runtime and which prior notebook's output it requires.

## Reproducing the revision-round experiments (E1-E10)

These scripts run against the processed data and saved model checkpoints produced by NB1-NB3 and read/write via `common.py`. From a directory containing the extracted `fedshap_wsn/` working tree (processed_data, models, results, config):

```bash
pip install -r requirements.txt
cd revision_experiments
python e1_theory_k_b_metrics.py   # Sections 5.7-5.9 (Tables 10-13)
python e5_explainers.py           # Section 5.10 (Table 14)
python e7_dirichlet.py            # Section 5.16 (Tables 21-22); ~30 min per alpha on CPU
python e8_dp_rigorous.py          # Section 5.12 (Tables 16-17)
python e6_e9_runtime_triage.py    # Sections 5.13-5.14, 5.17 (Tables 18-19, 23)
python e9b_logit_triage.py        # Section 5.14, Eq. (18) comparison
python e10_extra.py               # Section 5.16 per-class table; Section 5.17 scaling paragraph
```

All experiments fix the global seed to 42 (`config["seed"]`) and reproduce the paper's baseline quantities exactly: centralised MLP accuracy 0.99133, federated accuracy 0.97953, RF ESI@5 = 1.000, MLP ESI@5 = 0.94911.

## Data

The WSN-DS dataset (Almomani, I., Al-Kasasbeh, B., AL-Akhras, M., 2016, *Journal of Sensors*, https://doi.org/10.1155/2016/4731953) is not redistributed in this repository; it is publicly available from the original authors. UNSW-NB15 and N-BaIoT (used only for the zero-shot cross-dataset evaluation in Section 5.19) are likewise third-party benchmarks obtained from their respective sources.

## Citation

If you use this code, please cite the paper above. A citable software release (with DOI) is available via the archived Zenodo record linked in the manuscript's Data and Code Availability statement.

## License

MIT License — see `LICENSE`.
