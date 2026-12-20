"""Forest plot of RAVEN-I minus two heuristics in 17 settings (95% percentile-bootstrap intervals, 50,000 resamples)."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
f = pd.read_csv(sys.argv[1]); out = sys.argv[2]
plt.rcParams.update({'font.size': 7.5, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False})
y = np.arange(len(f))[::-1]
fig, ax = plt.subplots(figsize=(3.5, 4.0))
ax.axvline(0, color='#6B6B6B', lw=0.8)
ax.errorbar(f.d, y + 0.16, xerr=[f.d - f.lo, f.hi - f.d], fmt='o', ms=4, color='#1f5fa8', elinewidth=1, capsize=0, label='vs weighted adaptive RTD')
ax.errorbar(f.dr, y - 0.16, xerr=[f.dr - f.rlo, f.rhi - f.dr], fmt='o', ms=4, mfc='white', color='#1f5fa8', elinewidth=1, capsize=0, label='vs RTD')
ax.set_yticks(y); ax.set_yticklabels(f.label); ax.axhline(2.5, color='#BBBBBB', lw=0.6, ls=':')
ax.set_xlabel('RAVEN-I minus heuristic\n(points of damaged weight)')
ax.legend(loc='lower center', bbox_to_anchor=(0.35, 1.0), ncol=2, fontsize=7, borderaxespad=0.1, frameon=False); ax.margins(y=0.02)
fig.tight_layout(); fig.savefig(out, dpi=400); plt.close(fig)
