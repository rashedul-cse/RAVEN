"""Figure: gain in weighted restoration over no audit against audit budget B (round-4 R6)."""
import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S = pd.read_csv('results/v4/budget_sweep.csv')
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'serif'})
sty = {'rtd': ('RTD', '#9a9a9a', 's', ':'), 'artd': ('Adaptive RTD', '#6a8caf', '^', '--'),
       'wartd': ('Weighted adaptive RTD', '#2f5d8a', 'v', '-'), 'ravenS': ('RAVEN-S', '#c98a2b', 'D', '-.'),
       'ravenP': ('RAVEN-P', '#8a5a1a', 'x', (0, (1, 1))), 'ravenI': ('RAVEN-I', '#b2182b', 'o', '-')}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
for ax, tag, title in zip(axs, ['budget_default', 'budget_lust60'], ['(a) Grid default, 300 rounds', '(b) LuST, 60 vehicles, 200 rounds']):
    d = S[S.tag == tag]
    r = d[d.policy == 'ravenI'].sort_values('B'); ax.fill_between(r.B, r.glo, r.ghi, color='#b2182b', alpha=.12, lw=0)
    for p, (lab, c, m, ls) in sty.items():
        g = d[d.policy == p].sort_values('B')
        ax.plot(g.B, g.gain, ls=ls, marker=m, ms=3.5, color=c, lw=1.6 if p == 'ravenI' else 1.0, label=lab, zorder=3 if p == 'ravenI' else 2)
    ax.set_xscale('log', base=2); ax.set_xticks([1, 2, 3, 4, 6, 8, 12]); ax.set_xticklabels(['1', '2', '3', '4', '6', '8', '12'])
    ax.set_xlabel('Audit budget $B$ per round'); ax.set_title(title, loc='left', fontsize=8); ax.axhline(0, color='k', lw=.5)
axs[0].set_ylabel('Gain over no audit\n(points of damaged weight)')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7, loc='upper center', ncol=6, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig('figures/fig_budget.png', dpi=400); plt.close(fig)
