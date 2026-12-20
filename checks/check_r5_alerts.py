"""How often an event-triggered alert reaches the controller by T_c while no scheduled periodic report does
(the only case where the arrival of an alert, not a report, would carry connectivity information)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import raven4 as r4
from raven4_eval import RoundEval
for tag, kw, s0 in [('default', {}, 31000000), ('cap50', dict(local_frac=0.5), 33000000), ('loss', dict(loss=True, rate_decay=True), 32000000)]:
    c = r4.Cfg(**kw); n_alert = n_alert_only = n_dmg_cap = 0
    for r in range(30):
        sd = s0 + 1000 * r; rd = r4.round_data_grid(c, np.random.default_rng(sd)); ev = RoundEval(c, rd, sd + 1)
        Lc = ev.L('P10'); a = Lc['alert'][0]; arr = Lc['arr'][0]
        n_alert += a.sum(); n_alert_only += (a & ~arr).sum(); n_dmg_cap += (ev.flt['C'][0] & rd['cap']).sum()
    print(tag, 'damaged self-scanning replicas', n_dmg_cap, 'alerts received', n_alert, 'alerts with no periodic report', n_alert_only)
