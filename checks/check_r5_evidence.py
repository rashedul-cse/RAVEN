"""Round-5 check (R1, R2): how the implemented evidence step treats unaudited replicas, timeouts,
scheduled local reports and event-triggered alerts. Runs a few rounds and asserts the stated definitions."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import raven4 as r4, raven2 as r2
from raven4_eval import RoundEval

def check(kw, seeds, policies, local=None):
    c = r4.Cfg(**kw); stats = dict(unaud=0, aud_t=0, aud_l=0, cap_arr=0, cap_noarr=0, nocap=0, noarr_noalert_prior=0,
                                   alert_without_report=0, damaged_cap=0)
    for sd in seeds:
        rng = np.random.default_rng(sd); rd = r4.round_data_grid(c, rng); ev = RoundEval(c, rd, sd + 1)
        for p in policies:
            A = ev.select(p); loc = ev.hyb if p.startswith('L_') else None
            post, rh, alert = ev.evidence(np.array([0]), A, loc)
            aud = {i: d for i, d in A}
            if loc: Lc = ev.L(loc); arr = Lc['arr'][0]
            for i in range(ev.N):
                if i in aud:
                    cc = ev.col(i, aud[i]); exp = cc['rho1'] if cc['tm'][0] else cc['rho0']
                    assert rh[0, i] == exp; stats['aud_t' if cc['tm'][0] else 'aud_l'] += 1
                elif loc is None:
                    assert rh[0, i] == ev.rbase[i]; stats['unaud'] += 1
                else:
                    if not rd['cap'][i]:
                        assert not arr[i] and abs(rh[0, i] - ev.rbase[i]) < 1e-12; stats['nocap'] += 1
                    else:
                        exp = Lc['rho1'][i] if arr[i] else Lc['rho0'][i]; assert rh[0, i] == exp
                        stats['cap_arr' if arr[i] else 'cap_noarr'] += 1
                        if ev.flt['C'][0, i]: stats['damaged_cap'] += 1
                        if not arr[i] and not alert[0, i]:
                            # no scheduled report arrived and no alert: posterior must equal the prior (nothing inferred)
                            p0 = r2.posterior(c, rd, np.zeros((1, ev.N), bool), np.ones((1, ev.N)), np.ones((1, ev.N)))[0, i]
                            assert abs(post[0, i] - p0) < 1e-12; stats['noarr_noalert_prior'] += 1
                        if alert[0, i] and not arr[i]: stats['alert_without_report'] += 1
    return stats

print('remote-only, default grid:', check({}, [31000000 + 1000 * r for r in range(4)], ['ravenI', 'wartd', 'ravenS']))
print('hybrid, half of the fleet self-scans:', check(dict(local_frac=0.5), [33000000 + 1000 * r for r in range(4)], ['L_ravenI', 'L_wartd']))
