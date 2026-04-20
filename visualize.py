"""
Multi-panel visual analysis of the FL-IDS experiment.
Panels:
  A  F1 comparison — local / federated / centralized / RF baseline
  B  FedAvg convergence — distributed loss per round + per-station local F1
  C  Non-IID distribution — attack composition per station (stacked bar)
  D  Privacy vs accuracy trade-off radar (conceptual overlay)
"""
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator

# ── Colour palette ─────────────────────────────────────────────────────────
C_LOCAL  = '#42A5F5'
C_FED    = '#66BB6A'
C_CENT   = '#FFA726'
C_RF     = '#EF5350'
C_GRID   = '#E0E0E0'

# ── Hard-coded observed metrics ────────────────────────────────────────────
ROUNDS = list(range(1, 11))
SERVER_LOSS = [0.270, 0.343, 0.317, 0.354, 0.351,
               0.345, 0.295, 0.352, 0.295, 0.349]

PER_ROUND_F1 = {
    'A': [1.0000]*10,
    'B': [0.9825,0.9831,0.9799,0.9806,0.9799,0.9799,0.9799,0.9799,0.9806,0.9799],
    'C': [0.9715,0.9734,0.9728,0.9728,0.9722,0.9728,0.9722,0.9722,0.9728,0.9728],
}

FINAL_F1 = {
    'Local A':    0.9972, 'Local B':    0.9774, 'Local C':    0.9653,
    'Fed A':      0.8506, 'Fed B':      0.7050, 'Fed C':      0.6540,
    'Central LR': 0.5997, 'RF Baseline':0.9948,
}

# ── Attack composition per station ─────────────────────────────────────────
STATION_ATTACKS = {
    'A': {'normal': 32426, 'neptune': 800},
    'B': {'normal': 32426, 'portsweep': 400, 'ipsweep': 400},
    'C': {'normal': 32426, 'satan': 400, 'smurf': 400},
}
ATTACK_COLORS = {
    'normal':    '#90CAF9',
    'neptune':   '#EF5350',
    'portsweep': '#FF9800',
    'ipsweep':   '#FFC107',
    'satan':     '#AB47BC',
    'smurf':     '#26C6DA',
}

# ═══════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(16, 12), facecolor='#FAFAFA')
fig.suptitle(
    'Federated Learning IDS — Satellite Ground Station Anomaly Detection\n'
    'Dataset: KDDCup99 (10%)  |  FedAvg 10 rounds  |  3 non-IID stations',
    fontsize=14, fontweight='bold', y=0.98)

gs = GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.35,
              left=0.07, right=0.97, top=0.91, bottom=0.07)

# ── Panel A — F1 comparison ────────────────────────────────────────────────
ax_a = fig.add_subplot(gs[0, 0])
labels = list(FINAL_F1.keys())
vals   = list(FINAL_F1.values())
colors = [C_LOCAL]*3 + [C_FED]*3 + [C_CENT, C_RF]
bars = ax_a.bar(labels, vals, color=colors, edgecolor='white',
                linewidth=0.8, width=0.65, zorder=3)
ax_a.set_ylim(0, 1.14)
ax_a.set_ylabel('F1 Score', fontsize=10)
ax_a.set_title('A  |  F1 Score Comparison', fontsize=11, fontweight='bold', loc='left')
ax_a.yaxis.set_minor_locator(MultipleLocator(0.05))
ax_a.grid(axis='y', color=C_GRID, zorder=0, linewidth=0.6)
ax_a.grid(axis='y', which='minor', color=C_GRID, zorder=0, linewidth=0.3)
ax_a.set_axisbelow(True)
ax_a.tick_params(axis='x', rotation=30, labelsize=8)
ax_a.bar_label(bars, fmt='%.3f', padding=3, fontsize=8, fontweight='bold')
# legend
patches = [mpatches.Patch(color=C_LOCAL, label='Local-only'),
           mpatches.Patch(color=C_FED,   label='Federated (FedAvg)'),
           mpatches.Patch(color=C_CENT,  label='Centralized LR'),
           mpatches.Patch(color=C_RF,    label='RF Baseline')]
ax_a.legend(handles=patches, fontsize=7.5, loc='lower right',
            framealpha=0.9, edgecolor='#BDBDBD')
for spine in ['top', 'right']:
    ax_a.spines[spine].set_visible(False)

# ── Panel B — Convergence ──────────────────────────────────────────────────
ax_b = fig.add_subplot(gs[0, 1])
ax_b2 = ax_b.twinx()

ax_b.plot(ROUNDS, SERVER_LOSS, color='#455A64', marker='o', ms=5,
          lw=1.8, label='Server loss (1-F1, distributed)', zorder=3)
ax_b.fill_between(ROUNDS, SERVER_LOSS, alpha=0.12, color='#455A64')
ax_b.set_ylabel('Distributed loss (1 - F1)', fontsize=9, color='#455A64')
ax_b.set_ylim(0, 0.6)
ax_b.tick_params(axis='y', labelcolor='#455A64', labelsize=8)

station_cols = {'A': C_LOCAL, 'B': C_FED, 'C': C_CENT}
for st, col in station_cols.items():
    ax_b2.plot(ROUNDS, PER_ROUND_F1[st], color=col, marker='s', ms=4,
               lw=1.5, linestyle='--', label=f'Station {st} local F1', zorder=4)
ax_b2.set_ylabel('Local train F1', fontsize=9)
ax_b2.set_ylim(0.92, 1.02)
ax_b2.tick_params(labelsize=8)

ax_b.set_xlabel('FL Round', fontsize=9)
ax_b.set_xticks(ROUNDS)
ax_b.set_title('B  |  FedAvg Convergence (10 rounds)', fontsize=11, fontweight='bold', loc='left')
ax_b.grid(color=C_GRID, zorder=0, linewidth=0.6)
ax_b.set_axisbelow(True)
lines1, labs1 = ax_b.get_legend_handles_labels()
lines2, labs2 = ax_b2.get_legend_handles_labels()
ax_b.legend(lines1 + lines2, labs1 + labs2, fontsize=7.5,
            loc='upper right', framealpha=0.9, edgecolor='#BDBDBD')
for spine in ['top']:
    ax_b.spines[spine].set_visible(False)

# ── Panel C — Non-IID distribution (attacks only, grouped bars) ────────────
ax_c = fig.add_subplot(gs[1, 0])
atk_types = ['neptune', 'portsweep', 'ipsweep', 'satan', 'smurf']
station_keys = ['A', 'B', 'C']
station_labels = ['Station A\n(neptune)', 'Station B\n(scan)', 'Station C\n(satan/smurf)']
x = np.arange(len(station_keys))
w = 0.14

for i, atk in enumerate(atk_types):
    counts = [STATION_ATTACKS[k].get(atk, 0) for k in station_keys]
    offset = (i - len(atk_types)/2 + 0.5) * w
    bars_c = ax_c.bar(x + offset, counts, w,
                      label=atk, color=ATTACK_COLORS[atk],
                      edgecolor='white', linewidth=0.6, zorder=3)
    for bar, val in zip(bars_c, counts):
        if val > 0:
            ax_c.text(bar.get_x() + bar.get_width()/2, val + 15,
                      str(val), ha='center', va='bottom', fontsize=7.5, fontweight='bold')

# Add normal count annotation on right axis
ax_c2 = ax_c.twinx()
ax_c2.set_ylim(0, 36000)
ax_c2.axhline(32426, color='#90CAF9', linestyle='--', lw=1.4, alpha=0.8, label='normal (32 426 each)')
ax_c2.set_ylabel('Normal traffic count', fontsize=8, color='#5C8FB5')
ax_c2.tick_params(labelsize=7, labelcolor='#5C8FB5')
ax_c2.set_yticks([0, 10000, 20000, 32426])

ax_c.set_ylim(0, 1100)
ax_c.set_ylabel('Attack sample count', fontsize=9)
ax_c.set_title('C  |  Non-IID Attack Mix per Station (why FL is hard)',
               fontsize=11, fontweight='bold', loc='left')
ax_c.set_xticks(x)
ax_c.set_xticklabels(station_labels, fontsize=9)
ax_c.grid(axis='y', color=C_GRID, zorder=0, linewidth=0.6)
ax_c.set_axisbelow(True)
lines_c, labs_c = ax_c.get_legend_handles_labels()
lines_c2, labs_c2 = ax_c2.get_legend_handles_labels()
ax_c.legend(lines_c + lines_c2, labs_c + labs_c2,
            fontsize=7.5, loc='upper right', framealpha=0.9, edgecolor='#BDBDBD')
for spine in ['top']:
    ax_c.spines[spine].set_visible(False)

# ── Panel D — FL benefit: delta F1 over Central LR ────────────────────────
ax_d = fig.add_subplot(gs[1, 1])

categories = ['Station A', 'Station B', 'Station C']
delta_local = [FINAL_F1['Local A'] - FINAL_F1['Central LR'],
               FINAL_F1['Local B'] - FINAL_F1['Central LR'],
               FINAL_F1['Local C'] - FINAL_F1['Central LR']]
delta_fed   = [FINAL_F1['Fed A']   - FINAL_F1['Central LR'],
               FINAL_F1['Fed B']   - FINAL_F1['Central LR'],
               FINAL_F1['Fed C']   - FINAL_F1['Central LR']]

x    = np.arange(len(categories))
w    = 0.32
b1   = ax_d.bar(x - w/2, delta_local, w, label='Local vs Central LR',
                color=C_LOCAL, edgecolor='white', linewidth=0.8, zorder=3)
b2   = ax_d.bar(x + w/2, delta_fed,   w, label='Federated vs Central LR',
                color=C_FED,   edgecolor='white', linewidth=0.8, zorder=3)
ax_d.axhline(0, color='#333', linewidth=1.0, linestyle='-')

# Annotate privacy cost arrow
ax_d.annotate('', xy=(2.48, delta_local[2]), xytext=(2.48, delta_fed[2]),
              arrowprops=dict(arrowstyle='<->', color='#E53935', lw=1.5))
ax_d.text(2.58, (delta_local[2]+delta_fed[2])/2, 'Privacy\ncost',
          fontsize=7.5, color='#E53935', va='center')

ax_d.set_ylabel('F1 improvement over Central LR', fontsize=9)
ax_d.set_title('D  |  FL Benefit vs Privacy Baseline', fontsize=11, fontweight='bold', loc='left')
ax_d.set_xticks(x)
ax_d.set_xticklabels(categories, fontsize=9)
ax_d.set_ylim(-0.02, 0.50)
ax_d.grid(axis='y', color=C_GRID, zorder=0, linewidth=0.6)
ax_d.set_axisbelow(True)
ax_d.bar_label(b1, fmt='+%.3f', padding=3, fontsize=7.5)
ax_d.bar_label(b2, fmt='+%.3f', padding=3, fontsize=7.5)
ax_d.legend(fontsize=8, framealpha=0.9, edgecolor='#BDBDBD')
for spine in ['top', 'right']:
    ax_d.spines[spine].set_visible(False)

# ── Save ───────────────────────────────────────────────────────────────────
plt.savefig('results_detailed.png', dpi=160, bbox_inches='tight', facecolor=fig.get_facecolor())
print("Saved results_detailed.png")
