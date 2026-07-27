
"""
FedSHAP-WSN Shared Utilities
Used across all notebooks in the FedSHAP-WSN pipeline.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import json
import os
import time
from sklearn.metrics import (
    accuracy_score, f1_score, matthews_corrcoef, cohen_kappa_score,
    roc_auc_score, average_precision_score, classification_report,
    confusion_matrix, balanced_accuracy_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# Configuration Loading
# ============================================================================
def load_config(config_path="/kaggle/working/fedshap_wsn/config/config.json"):
    with open(config_path, 'r') as f:
        return json.load(f)

# ============================================================================
# MLP Model Definition (shared across centralized and federated)
# ============================================================================
class WSN_MLP(nn.Module):
    """MLP for WSN intrusion detection. Architecture: input -> 128 -> 64 -> num_classes."""
    def __init__(self, input_dim, num_classes=5, hidden1=128, hidden2=64, dropout=0.3):
        super(WSN_MLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, num_classes)
        )

    def forward(self, x):
        return self.net(x)

    def predict_proba(self, x):
        """Numpy-compatible prediction for SHAP."""
        self.eval()
        with torch.no_grad():
            if isinstance(x, np.ndarray):
                x = torch.FloatTensor(x)
            if next(self.parameters()).is_cuda:
                x = x.cuda()
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=1)
        return probs.cpu().numpy()

# ============================================================================
# Comprehensive Evaluation
# ============================================================================
def evaluate_model(y_true, y_pred, y_proba=None, label_names=None, prefix=""):
    """Compute comprehensive classification metrics."""
    results = {}
    results[f"{prefix}accuracy"] = accuracy_score(y_true, y_pred)
    results[f"{prefix}balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)
    results[f"{prefix}macro_f1"] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    results[f"{prefix}weighted_f1"] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    results[f"{prefix}mcc"] = matthews_corrcoef(y_true, y_pred)
    results[f"{prefix}kappa"] = cohen_kappa_score(y_true, y_pred)

    if y_proba is not None:
        try:
            results[f"{prefix}macro_auc"] = roc_auc_score(
                y_true, y_proba, multi_class='ovr', average='macro'
            )
        except Exception:
            results[f"{prefix}macro_auc"] = float('nan')
        try:
            from sklearn.preprocessing import label_binarize
            n_classes = y_proba.shape[1]
            y_bin = label_binarize(y_true, classes=list(range(n_classes)))
            pr_aucs = []
            for c in range(n_classes):
                pr_aucs.append(average_precision_score(y_bin[:, c], y_proba[:, c]))
            results[f"{prefix}macro_pr_auc"] = np.mean(pr_aucs)
        except Exception:
            results[f"{prefix}macro_pr_auc"] = float('nan')

    return results

def print_metrics(results, title="Evaluation Results"):
    """Pretty-print metrics dictionary."""
    print(f"\n{'='*50}")
    print(f" {title}")
    print(f"{'='*50}")
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k:35s}: {v:.4f}")
        else:
            print(f"  {k:35s}: {v}")
    print(f"{'='*50}")

# ============================================================================
# Confusion Matrix Plot
# ============================================================================
def plot_confusion_matrix(y_true, y_pred, label_names, title="Confusion Matrix",
                         save_path=None, normalize=True):
    """Plot and optionally save a confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm_plot = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        fmt = '.2%'
    else:
        cm_plot = cm
        fmt = 'd'

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm_plot, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=label_names, yticklabels=label_names, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    plt.close()
    return cm

# ============================================================================
# Training Loop for MLP
# ============================================================================
def train_mlp(model, train_loader, val_loader, epochs=50, lr=1e-3,
              patience=10, device='cpu', verbose=True):
    """Train MLP with early stopping. Returns training history."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    model.to(device)
    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}

    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * X_batch.size(0)
        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                val_loss += loss.item() * X_batch.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == y_batch).sum().item()
        val_loss /= len(val_loader.dataset)
        val_acc = val_correct / len(val_loader.dataset)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        scheduler.step(val_loss)

        if verbose and (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs}: train_loss={train_loss:.4f}, "
                  f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                if verbose:
                    print(f"  Early stopping at epoch {epoch+1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history

# ============================================================================
# ESI Computation
# ============================================================================
def compute_esi(shap_values, top_k=5, B=50, seed=42):
    """
    Compute Explanation Stability Index using bootstrap Jaccard similarity.

    Args:
        shap_values: np.array of shape (n_samples, n_features) - absolute SHAP values
        top_k: number of top features to compare
        B: number of bootstrap resamples
        seed: random seed

    Returns:
        esi_mean: mean ESI
        esi_std: standard deviation
        esi_ci_low, esi_ci_high: 95% confidence interval bounds
        pairwise_jaccards: list of all pairwise Jaccard values
    """
    rng = np.random.RandomState(seed)
    n_samples = shap_values.shape[0]

    # Generate B bootstrap top-k sets
    bootstrap_topk_sets = []
    for b in range(B):
        indices = rng.choice(n_samples, size=n_samples, replace=True)
        boot_mean = np.abs(shap_values[indices]).mean(axis=0)
        topk_indices = set(np.argsort(boot_mean)[-top_k:])
        bootstrap_topk_sets.append(topk_indices)

    # Compute pairwise Jaccard similarities
    pairwise_jaccards = []
    for i in range(B):
        for j in range(i + 1, B):
            intersection = len(bootstrap_topk_sets[i] & bootstrap_topk_sets[j])
            union = len(bootstrap_topk_sets[i] | bootstrap_topk_sets[j])
            jacc = intersection / union if union > 0 else 0.0
            pairwise_jaccards.append(jacc)

    pairwise_jaccards = np.array(pairwise_jaccards)
    esi_mean = pairwise_jaccards.mean()
    esi_std = pairwise_jaccards.std()
    n_pairs = len(pairwise_jaccards)
    ci_margin = 1.96 * esi_std / np.sqrt(n_pairs)
    esi_ci_low = esi_mean - ci_margin
    esi_ci_high = esi_mean + ci_margin

    return esi_mean, esi_std, esi_ci_low, esi_ci_high, pairwise_jaccards

def esi_random_baseline(k, F):
    """Theoretical ESI for random feature assignment: k^2 / (2k*F - k^2)."""
    return (k ** 2) / (2 * k * F - k ** 2)

# ============================================================================
# Differential Privacy Utilities
# ============================================================================
def add_laplace_noise(shap_values, epsilon, sensitivity=None):
    """
    Add Laplace noise to SHAP values for differential privacy.

    Args:
        shap_values: np.array of SHAP values
        epsilon: privacy budget (smaller = more private)
        sensitivity: global sensitivity Delta_f. If None, estimated from data.

    Returns:
        noisy_shap: perturbed SHAP values
        actual_sensitivity: the sensitivity used
    """
    if sensitivity is None:
        # Estimate sensitivity as 2 * max absolute SHAP value (conservative bound)
        sensitivity = 2.0 * np.max(np.abs(shap_values))

    scale = sensitivity / epsilon
    noise = np.random.laplace(loc=0, scale=scale, size=shap_values.shape)
    noisy_shap = shap_values + noise
    return noisy_shap, sensitivity

# ============================================================================
# Result Saving Utilities
# ============================================================================
def save_results(results_dict, filepath):
    """Save results dictionary to JSON."""
    # Convert numpy types to Python types
    clean = {}
    for k, v in results_dict.items():
        if isinstance(v, (np.floating, np.integer)):
            clean[k] = float(v)
        elif isinstance(v, np.ndarray):
            clean[k] = v.tolist()
        else:
            clean[k] = v
    with open(filepath, 'w') as f:
        json.dump(clean, f, indent=2)
    print(f"  Results saved to {filepath}")

def load_results(filepath):
    """Load results dictionary from JSON."""
    with open(filepath, 'r') as f:
        return json.load(f)

# ============================================================================
# Data Loading Helpers
# ============================================================================
def load_processed_data(data_dir="/kaggle/working/fedshap_wsn/processed_data"):
    """Load preprocessed train/val/test splits."""
    data = {}
    for split in ['train', 'val', 'test']:
        X = np.load(os.path.join(data_dir, f"X_{split}.npy"))
        y = np.load(os.path.join(data_dir, f"y_{split}.npy"))
        data[f"X_{split}"] = X
        data[f"y_{split}"] = y
        print(f"  Loaded {split}: X={X.shape}, y={y.shape}")
    return data

def make_dataloaders(X_train, y_train, X_val, y_val, batch_size=512):
    """Create PyTorch DataLoaders from numpy arrays."""
    train_ds = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    val_ds = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader

from torch.utils.data import DataLoader, TensorDataset
