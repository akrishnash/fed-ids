import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

warnings.filterwarnings('ignore')

dfs = {s: pd.read_csv(f"data/station_{s}.csv") for s in ['a', 'b', 'c']}
all_df = pd.concat(dfs.values(), ignore_index=True)


def lr_f1(X_tr, y_tr, X_te, y_te) -> float:
    sc = StandardScaler().fit(X_tr)
    m  = LogisticRegression(max_iter=500, solver='lbfgs')
    m.fit(sc.transform(X_tr), y_tr)
    return f1_score(y_te, m.predict(sc.transform(X_te)), average='binary', zero_division=0)


# ── Local-only (each station trains & tests on its own split) ──────────────
local_f1 = {}
for s, df in dfs.items():
    df_s = df.sample(frac=1, random_state=42)   # shuffle before split
    X, y = df_s.drop('label', axis=1).values, df_s['label'].values
    cut  = int(len(df_s) * 0.8)
    local_f1[f"Local {s.upper()}"] = lr_f1(X[:cut], y[:cut], X[cut:], y[cut:])

# ── Centralized LR (all data pooled) ──────────────────────────────────────
X_all, y_all = all_df.drop('label', axis=1).values, all_df['label'].values
cut = int(len(X_all) * 0.8)
central_f1 = lr_f1(X_all[:cut], y_all[:cut], X_all[cut:], y_all[cut:])

# ── Federated (load aggregated weights from server) ────────────────────────
fed_f1 = {}
try:
    w = np.load("data/federated_final.npz")
    coef, intercept = w['coef'].reshape(1, -1), w['intercept'].reshape(1)
    for s, df in dfs.items():
        df_s = df.sample(frac=1, random_state=42)
        X, y = df_s.drop('label', axis=1).values, df_s['label'].values
        cut  = int(len(df_s) * 0.8)
        sc   = StandardScaler().fit(X[:cut])
        m    = LogisticRegression(max_iter=1)
        m.fit(np.zeros((2, X.shape[1])), [0, 1])   # init shape
        m.coef_ = coef; m.intercept_ = intercept
        fed_f1[f"Fed {s.upper()}"] = f1_score(
            y[cut:], m.predict(sc.transform(X[cut:])), average='binary', zero_division=0)
except FileNotFoundError:
    print("Warning: federated_final.npz not found — run run_poc.sh first.")
    fed_f1 = {f"Fed {s.upper()}": 0.0 for s in ['a', 'b', 'c']}

# ── RF baseline ───────────────────────────────────────────────────────────
try:
    rf_f1 = float(np.load("data/baseline_f1.npy")[0])
except FileNotFoundError:
    rf_f1 = 0.0
    print("Warning: baseline_f1.npy not found — run baseline.py first.")

# ── Plot ──────────────────────────────────────────────────────────────────
labels = list(local_f1) + list(fed_f1) + ["Central LR", "RF Baseline"]
values = list(local_f1.values()) + list(fed_f1.values()) + [central_f1, rf_f1]
colors = ['#42A5F5']*3 + ['#66BB6A']*3 + ['#FFA726', '#EF5350']

fig, ax = plt.subplots(figsize=(11, 6))
bars = ax.bar(labels, values, color=colors, edgecolor='black', linewidth=0.6, width=0.6)
ax.set_ylim(0, 1.12)
ax.set_ylabel("F1 Score (Binary: Normal vs Attack)", fontsize=11)
ax.set_title(
    "Satellite Ground Station IDS — Local vs Federated vs Centralized\n"
    "Dataset: KDDCup99  |  FL: FedAvg 10 rounds  |  Model: LogisticRegression",
    fontsize=11)
ax.bar_label(bars, fmt='%.3f', padding=4, fontsize=9, fontweight='bold')
ax.tick_params(axis='x', rotation=25, labelsize=10)
ax.axhline(rf_f1, color='#EF5350', linestyle='--', linewidth=1, alpha=0.6, label=f"RF Baseline ({rf_f1:.3f})")
ax.legend(fontsize=9)
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
plt.tight_layout()
plt.savefig("results.png", dpi=150, bbox_inches='tight')
print("Saved results.png\n")

print(f"{'Label':<20}  F1")
print("-" * 30)
for l, v in zip(labels, values):
    marker = " << best" if v == max(values) else ""
    print(f"  {l:<18}  {v:.4f}{marker}")
