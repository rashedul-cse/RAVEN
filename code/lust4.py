"""LuST environment for simulator v4 (explicit true-future messages)."""
import numpy as np
import lust, raven4 as r4
from lust import FAR

class Lust4(lust.Lust):
    def round_data(s, c, rng, windows):
        nstep = int(c.T / c.dt)
        for _ in range(50):
            t0 = float(rng.choice(windows)); fl = s.fleet_at(t0)
            if len(fl) >= c.N: break
        veh = rng.choice(fl, c.N, replace=False)
        pos = np.empty((c.M + 1, c.N, nstep + 1, 2), np.float32)
        for i, v in enumerate(veh):
            tr = s.track(v, t0, nstep, c.dt)
            tr[tr[:, 0] >= FAR] = FAR + 5000. * i
            pos[0, i] = tr
            pos[1:, i] = s.forecast(v, t0, c.M, nstep, c.dt, rng)
        rsu = s.tls[rng.choice(len(s.tls), c.n_rsu, replace=False)]
        size, D, p, w, grp = r4.draw_round_params(c, rng)
        rd = r4.build_round(c, rsu, pos, rng, size, D, p, w, grp)
        rd['t0'] = t0
        return rd
