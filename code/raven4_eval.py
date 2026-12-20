"""Evaluation for simulator v4 (third revision): explicit true-future messages, fixed-depth variants,
RAVEN-P (greedy with pairwise lookahead), per-audit cost metrics and contention measurements."""
import numpy as np
import raven3_eval as E3
from raven3_eval import pos
from raven4 import share_sim, knap_greedy, contention_stats, nohit

REMOTE = E3.REMOTE + ['ravenP']
DEPTHV = ['rtd_d16', 'rtd_d256', 'wrtd_d16', 'wrtd_d256', 'ravenI_d16', 'ravenI_d256']
LOCAL = E3.LOCAL
HYBRID = E3.HYBRID + ['L_ravenP']
POLICIES = REMOTE + DEPTHV + LOCAL + HYBRID + ['oracle']

class RoundEval(E3.RoundEval):
    PAIR_K = 12          # RAVEN-P: pairs are searched among the K best candidates by the index

    # ---- detection slot of the realised damage for the true row's local scan ----
    def _tdet0(s):
        if hasattr(s, '_td'): return s._td
        c, rd = s.c, s.rd; nc = int(c.Tc / c.dt); nb = rd['nblk']
        blocks = lambda t: np.minimum(nb, np.floor(t * c.dt * s.scan / c.blk))
        td = np.full(s.N, 10**6)
        C = s.flt['C'][0]; U = s.flt['Ul'][0]; m = s.flt['m'][0]
        for i in np.nonzero(C)[0]:
            for t in range(nc + 1):
                k = blocks(t)[i]
                if k > 0 and U[i] < 1 - nohit(nb[i], m[i], k): td[i] = t; break
        s._td = td; return td

    def L(s, kind):
        if kind in s.loc: return s.loc[kind]
        out = super().L(kind)
        rd, c = s.rd, s.c
        if 'rep_ok' not in rd or kind not in ('P2', 'P10', 'P30', 'fc', 'full'): return out
        nc = int(c.Tc / c.dt); nb = rd['nblk']; ok = rd['rep_ok']; cap = rd['cap']; td = s._tdet0()
        blocks = lambda t: np.minimum(nb, np.floor(np.maximum(t, 0) * c.dt * s.scan / c.blk))
        arr = np.zeros(s.N, bool); kneg = np.zeros(s.N); alert = np.zeros(s.N, bool)
        for i in np.nonzero(cap)[0]:
            if kind.startswith('P'):
                step = int(round(float(kind[1:]) / c.dt)); slots = np.arange(0, nc + 1, step)
                okk = slots[ok[i, slots]]
                if len(okk): arr[i] = True; kneg[i] = blocks(okk.max())[i]
                if td[i] <= nc:   # alert sent at detection; later periodic reports also carry it
                    alert[i] = ok[i, td[i]] or ok[i, slots[slots >= td[i]]].any()
            else:
                ts = int(rd['t_fc'][i]) if kind == 'fc' else int(np.ceil(rd['size'][i] / s.scan / c.dt))
                if ts > nc: continue
                arr[i] = ok[i, ts]; kneg[i] = blocks(ts)[i] if kind == 'fc' else nb[i]
                alert[i] = arr[i] and td[i] <= ts
        alert &= s.flt['C'][0]
        nh0 = np.ones((s.N, len(s.wth)))
        neg = arr & ~alert & (kneg > 0)
        for i in np.nonzero(neg)[0]: nh0[i] = nohit(nb[i], s.mth[i], kneg[i])
        out['alert'][0] = alert; out['nh'][0] = nh0; out['arr'][0] = arr
        return out

    def local_flood_cost(s, kind='P10', nsample=None, rng=None):
        rd, c = s.rd, s.c; nc = int(c.Tc / c.dt); caps = np.nonzero(rd['cap'])[0]
        if len(caps) == 0: return np.nan
        if kind == 'fc':
            ts = np.minimum(rd['t_fc'][caps], nc); return float(np.nanmean(rd['rep_tx'][caps, ts]))
        step = int(round(float(kind[1:]) / c.dt)); slots = np.arange(0, nc + 1, step)
        return float(np.nanmean(rd['rep_tx'][np.ix_(caps, slots)]))

    # ---- fixed-depth and pairwise-lookahead policies ----
    def index(s, variant, local=None):
        if isinstance(variant, str) and variant.startswith('d') and variant[1:].isdigit():
            keep = s.c.depths; s.c.depths = (int(variant[1:]),)
            try: return super().index('full', local)
            finally: s.c.depths = keep
        return super().index(variant, local)

    def select(s, name):
        c = s.c; B = c.B; w = s.rd['w']
        top = lambda sc: [int(j) for j in np.argsort(-sc, kind='stable')[:B]]
        if '_d' in name and name.split('_d')[-1].isdigit():
            base, d = name.rsplit('_d', 1); d = int(d)
            if base == 'rtd': return [(i, d) for i in top(s.pm * s.shat[d] * s.qhat[d] * s.rbase)]
            if base == 'wrtd': return [(i, d) for i in top(w * s.pm * s.shat[d] * s.qhat[d] * s.rbase)]
            if base == 'ravenI':
                g, db = s.index('d%d' % d)
                return [(int(i), int(db[i])) for i in np.argsort(-g, kind='stable')[:B] if g[i] > 1e-12]
        if name in ('ravenP', 'L_ravenP'):
            local = s.hyb if name.startswith('L_') else None
            return s.pairwise(local)
        return super().select(name)

    def pairwise(s, local, value=None, K=None):
        """Greedy on scenario value; when no single audit has positive marginal value and >=2 slots remain,
        evaluate pairs among the K best candidates (by RAVEN-I index) and add the best positive pair."""
        B = s.c.B; K = K or s.PAIR_K
        g, db = s.index('full', local)
        val = value or (lambda A: s.scen_value(A, local))
        cand = [(int(i), int(db[i])) for i in range(s.N) if s.rd['size'][i] <= s.c.W]
        A = []; cur = val(A); s.pair_used = 0
        while len(A) < B:
            free = [x for x in cand if all(x[0] != a for a, _ in A)]
            best = None; bv = cur
            for x in free:
                v = val(A + [x])
                if v > bv + 1e-9: bv = v; best = [x]
            if best is None and B - len(A) >= 2:
                order = sorted(free, key=lambda x: -g[x[0]])[:K]
                for a in range(len(order)):
                    for b in range(a + 1, len(order)):
                        v = val(A + [order[a], order[b]])
                        if v > bv + 1e-9: bv = v; best = [order[a], order[b]]
                if best is not None: s.pair_used += 1
            if best is None: break
            A += best; cur = bv
        return A

    # ---- outcome with explicit message accounting and audit cost metrics ----
    def true_outcome(s, audits, local):
        c, rd = s.c, s.rd; rows = np.array([0]); post, rh, alert = s.evidence(rows, audits, local)
        st = s.stage(post, rh)
        if s.rho_est == 'recompute':
            for _ in range(3):
                stm = np.repeat(st, len(s.est), 0)
                dS = share_sim(c, rd['rid'][s.est], rd['mult'][s.est], stm, rd['size'], rd['D']).mean(0)
                rh2 = rh.copy(); rh2[0, st[0]] = dS[st[0]]
                st2 = s.stage(post, rh2)
                if (st2 == st).all(): break
                st = st2
        dl = share_sim(c, rd['rid'][0:1], rd['mult'][0:1], st, rd['size'], rd['D'])
        C = s.flt['C'][0:1]; w = rd['w'][None, :]; nc = int(c.Tc / c.dt)
        timely = sum(int(s.col(i, d)['tm'][0]) for (i, d) in audits)
        tx = dup = 0.; blocks = 0.; proc = 0.
        for (i, d) in audits:
            tx += rd['ch_tx'][i]; dup += rd['ch_dup'][i]
            if rd['ready'][d][0, i] <= nc: tx += rd['proof_tx'][d][i]; dup += rd['proof_dup'][d][i]
            if rd['first0'][i] <= nc:      # the challenge reached the vehicle, so it read the blocks
                de = min(d, rd['nblk'][i]); blocks += de; proc += c.audit_overhead + de * c.blk / c.read_rate
        s.last_staged = st[0]
        return dict(wrest=float((w * (st & dl & C)).sum()), rest=int((st & dl & C).sum()), staged_bytes=float((st * rd['size'][None, :]).sum()),
                    unnec_bytes=float((st & ~C)[0].dot(rd['size'])), det=int(alert.sum()), naud=len(audits), timely_aud=timely,
                    audit_bytes=len(audits) * c.challenge_bytes + timely * c.proof_bytes, aud_v2v_tx=tx, aud_v2v_dup=dup,
                    depth_mean=float(np.mean([d for _, d in audits])) if audits else np.nan,
                    depth_sum=float(sum(d for _, d in audits)), blocks_read=blocks, proc_s=proc,
                    n16=sum(d == 16 for _, d in audits), n64=sum(d == 64 for _, d in audits), n256=sum(d == 256 for _, d in audits))

    def run(s, name):
        if name == 'oracle': return s.oracle()
        A = s.select(name)
        local = name[4:] if name.startswith('loc_') else (s.hyb if name.startswith('L_') else None)
        o = s.true_outcome(A, local)
        if local:
            L = s.L(local); o['local_msgs'] = L['nmsg']
        if name in ('ravenP', 'L_ravenP'): o['pair_used'] = s.pair_used
        return o
