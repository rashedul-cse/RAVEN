"""Trace-driven environment from the Luxembourg SUMO Traffic (LuST) scenario.
True futures are the SUMO floating-car traces; the controller's M futures come from a map-based
Markov route forecaster on the same road network (it does not know routes or destinations)."""
import os, sys, numpy as np
import raven3 as r3

WD = os.environ.get('CS_WORKDIR', '.')
FAR = 1e6

class Lust:
    def __init__(s, npz=WD + '/.cache/lust_out/box.npz', netfile=WD + '/.cache/lust/scenario/lust.net.xml'):
        z = np.load(npz, allow_pickle=True)
        s.t = z['t']; s.vid = z['vid']; s.x = z['x']; s.y = z['y']; s.sp = z['speed']
        s.lane = z['lane']; s.lpos = z['lpos']; s.lane_names = list(z['lane_names'])
        s.box = z['box']                                    # x0, y0, x1, y1 (net coordinates)
        s.dt_fcd = float(z['dt'])
        order = np.lexsort((s.t, s.vid)); [setattr(s, k, getattr(s, k)[order]) for k in ('t', 'vid', 'x', 'y', 'sp', 'lane', 'lpos')]
        s.vstart = np.searchsorted(s.vid, np.arange(s.vid.max() + 2))   # rows of vehicle v: vstart[v]:vstart[v+1]
        s._net(netfile)

    # ---------------- road network ----------------
    def _net(s, netfile):
        try:
            import sumolib
        except ImportError:
            from sumo import SUMO_HOME
            sys.path.append(os.path.join(SUMO_HOME, 'tools'))
            import sumolib
        net = sumolib.net.readNet(netfile, withInternal=False)
        edges = [e for e in net.getEdges() if e.allows('passenger')]
        s.eid = {e.getID(): k for k, e in enumerate(edges)}
        s.shape = []; s.cum = []; s.succ = []; s.elen = np.zeros(len(edges))
        for k, e in enumerate(edges):
            sh = np.array(e.getShape(), float); d = np.r_[0, np.cumsum(np.hypot(*np.diff(sh, axis=0).T))]
            s.shape.append(sh); s.cum.append(d); s.elen[k] = d[-1]
        for k, e in enumerate(edges):
            fr, to = e.getFromNode().getID(), e.getToNode().getID()
            nx = [s.eid[o.getID()] for o in e.getOutgoing() if o.getID() in s.eid and o.getToNode().getID() != fr]
            if not nx: nx = [s.eid[o.getID()] for o in e.getOutgoing() if o.getID() in s.eid]
            s.succ.append(nx)
        # turn preference: successors weighted by exp(-|heading change| / 45 deg), so going straight is most likely
        def hd(sh, end):
            a, b = (sh[-2], sh[-1]) if end else (sh[0], sh[1])
            return np.arctan2(b[1] - a[1], b[0] - a[0])
        s.sw = []
        for k in range(len(edges)):
            if not s.succ[k]: s.sw.append(np.array([])); continue
            h0 = hd(s.shape[k], True)
            dth = np.array([abs((hd(s.shape[j], False) - h0 + np.pi) % (2 * np.pi) - np.pi) for j in s.succ[k]])
            wgt = np.exp(-dth / (np.pi / 4)); s.sw.append(np.cumsum(wgt / wgt.sum()))
        x0, y0, x1, y1 = s.box
        tl = [n.getCoord() for n in net.getNodes() if n.getType().startswith('traffic_light')]
        tl = np.array([c for c in tl if x0 + 100 < c[0] < x1 - 100 and y0 + 100 < c[1] < y1 - 100])
        s.tls = tl
        s.lane_edge = np.array([s.eid.get(n.rsplit('_', 1)[0], -1) if not n.startswith(':') else -1 for n in s.lane_names])

    # ---------------- traces ----------------
    def track(s, v, t0, nstep, dt):
        """True positions of vehicle v at t0, t0+dt, ...; parked at last position after its trip ends;
        FAR outside the stored region (beyond the box margin) or before departure."""
        a, b = s.vstart[v], s.vstart[v + 1]; tt = s.t[a:b]
        want = t0 + dt * np.arange(nstep + 1)
        idx = np.searchsorted(tt, want - 1e-6)
        ok = (idx < len(tt)) & (np.abs(tt[np.minimum(idx, len(tt) - 1)] - want) < 1e-6)
        P = np.full((nstep + 1, 2), FAR, np.float32)
        P[ok, 0] = s.x[a:b][idx[ok]]; P[ok, 1] = s.y[a:b][idx[ok]]
        # parked after its last record if the last record lies inside the stored region and before the window ends
        if tt[-1] < want[-1] and not ok[-1]:
            last = np.searchsorted(want, tt[-1] + 1e-6)
            if ok[:last].any(): P[last:] = (s.x[b - 1], s.y[b - 1])
        return P

    def fleet_at(s, t0, need=None):
        """Vehicles recorded inside the box at t0 with at least 60 s of history and on a normal edge."""
        x0, y0, x1, y1 = s.box
        m = (np.abs(s.t - t0) < 1e-6) & (s.x > x0) & (s.x < x1) & (s.y > y0) & (s.y < y1)
        cand = np.unique(s.vid[m]); keep = []
        for v in cand:
            a, b = s.vstart[v], s.vstart[v + 1]
            if s.t[a] > t0 - 60: continue
            keep.append(v)
        return np.array(keep)

    def state(s, v, t0):
        a, b = s.vstart[v], s.vstart[v + 1]; tt = s.t[a:b]
        k = np.searchsorted(tt, t0 + 1e-6) - 1
        h = (tt > t0 - 60) & (tt <= t0)
        spd = float(np.clip(s.sp[a:b][h].mean(), 2., 25.))
        j = k
        while j >= 0 and s.lane_edge[s.lane[a + j]] < 0: j -= 1        # last normal edge
        e = int(s.lane_edge[s.lane[a + j]]) if j >= 0 else -1
        off = float(s.lpos[a + j]) if j >= 0 else 0.
        if j < k and e >= 0: off = s.elen[e]                              # already past it (in a junction)
        return e, off, spd, (s.x[a + k], s.y[a + k])

    # ---------------- forecaster ----------------
    def forecast(s, v, t0, F, nstep, dt, rng):
        e0, off0, spd, xy0 = s.state(v, t0)
        out = np.empty((F, nstep + 1, 2), np.float32)
        if e0 < 0:
            out[:] = xy0; return out
        tgrid = dt * np.arange(nstep + 1)
        for f in range(F):
            vv = spd * rng.uniform(0.8, 1.2); need = vv * tgrid[-1] + off0
            path = [e0]; tot = s.elen[e0]
            while tot < need:
                nx = s.succ[path[-1]]
                if not nx: break
                e = nx[min(int(np.searchsorted(s.sw[path[-1]], rng.random())), len(nx) - 1)]; path.append(e); tot += s.elen[e]
            xs = []; ys = []; ds = []; base = 0.
            for e in path:
                ds.append(base + s.cum[e]); xs.append(s.shape[e][:, 0]); ys.append(s.shape[e][:, 1]); base += s.elen[e]
            ds = np.concatenate(ds); xs = np.concatenate(xs); ys = np.concatenate(ys)
            q = np.minimum(off0 + vv * tgrid, ds[-1])
            out[f, :, 0] = np.interp(q, ds, xs); out[f, :, 1] = np.interp(q, ds, ys)
        return out

    # ---------------- round ----------------
    def round_data(s, c, rng, windows):
        nstep = int(c.T / c.dt)
        for _ in range(50):
            t0 = float(rng.choice(windows)); fl = s.fleet_at(t0)
            if len(fl) >= c.N: break
        veh = rng.choice(fl, c.N, replace=False)
        pos = np.empty((c.M + 1, c.N, nstep + 1, 2), np.float32)
        for i, v in enumerate(veh):
            tr = s.track(v, t0, nstep, c.dt)
            tr[tr[:, 0] >= FAR] = FAR + 5000. * i          # distinct far-away points: no spurious V2V links
            pos[0, i] = tr
            pos[1:, i] = s.forecast(v, t0, c.M, nstep, c.dt, rng)
        rsu = s.tls[rng.choice(len(s.tls), c.n_rsu, replace=False)]
        size, D, p, w, grp = r3.draw_round_params(c, rng)
        rd = r3.build_round(c, rsu, pos, rng, size, D, p, w, grp)
        rd['t0'] = t0
        return rd
