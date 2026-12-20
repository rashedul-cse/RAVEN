"""Exact multi-audit validation (round-3 R8): exhaustive audit-set optimisation on small instances.
The controller's M model futures are taken as the true distribution. For an audit set A, the exact value
f(A) = E[ max over feasible staged sets S of sum_{j in S} w_j pi_j(E) rho_j(S | timeliness pattern) ],
where E is the realised evidence (which audits returned in time, and their results), damage is independent
across replicas, and rho_j(S | pattern) is j's delivery frequency with S staged (processor sharing), averaged
over the futures with the same timeliness pattern."""
import itertools, time, numpy as np, pandas as pd
import raven4 as r4
from raven4_eval import RoundEval

class Exact:
    def __init__(s, c, rd, ev):
        s.c, s.rd, s.ev = c, rd, ev; N = c.N; s.rows = ev.est; M = len(s.rows)
        b = rd['size']; s.w = rd['w']; s.p = ev.pm
        subsets = [S for r in range(N + 1) for S in itertools.combinations(range(N), r) if sum(b[j] for j in S) <= c.W]
        s.Smask = np.zeros((len(subsets), N), bool)
        for k, S in enumerate(subsets): s.Smask[k, list(S)] = True
        D = np.zeros((len(subsets), M, N), np.float32)
        for k in range(len(subsets)):
            if s.Smask[k].any():
                st = np.repeat(s.Smask[k][None, :], M, 0)
                D[k] = share_sim_rows(c, rd, s.rows, st)
        s.D = D.reshape(len(subsets), M * N)          # (nS, M*N)
        s.M = M; s.N = N; s.memo = {}
        s.tau = {(i, d): rd['aud'][d][s.rows, i] for i in range(N) for d in c.depths}
        s.sens = {(i, d): ev.shat[d][i] for i in range(N) for d in c.depths}

    def f(s, A):
        key = tuple(sorted(A))
        if key in s.memo: return s.memo[key]
        M, N = s.M, s.N
        if A:
            pat = np.zeros(M, int)
            for k, a in enumerate(key): pat += s.tau[a].astype(int) << k
        else:
            pat = np.zeros(M, int)
        val = 0.
        for g in np.unique(pat):
            rows = pat == g
            rho = s.D.reshape(-1, M, N)[:, rows, :].mean(1)            # (nS, N)
            V = s.Smask * rho * s.w[None, :]
            T = [a for k, a in enumerate(key) if (g >> k) & 1]
            if not T:
                val += rows.mean() * (V @ s.p).max(); continue
            outs = np.array(list(itertools.product((0, 1), repeat=len(T))))  # 1 = alert
            Pi = np.repeat(s.p[None, :], len(outs), 0); pr = np.ones(len(outs))
            for k, (i, d) in enumerate(T):
                sv = s.sens[(i, d)]; pi = s.p[i]; r = pi * (1 - sv) / (1 - pi * sv)
                Pi[:, i] = np.where(outs[:, k] == 1, 1.0, r)
                pr *= np.where(outs[:, k] == 1, pi * sv, 1 - pi * sv)
            best = (V @ Pi.T).max(0)
            val += rows.mean() * float(best @ pr)
        s.memo[key] = val
        return val

    def optimum(s, Bmax):
        N = s.N; ds = s.c.depths; best = {0: ((), s.f([]))}
        for k in range(1, Bmax + 1):
            bv, bs = -1, None
            for reps in itertools.combinations(range(N), k):
                for dd in itertools.product(ds, repeat=k):
                    A = tuple(zip(reps, dd)); v = s.f(A)
                    if v > bv: bv, bs = v, A
            best[k] = (bs, max(bv, best[k - 1][1]))
            if best[k - 1][1] > bv: best[k] = best[k - 1]
        return best

    def greedy(s, B, pairs=False):
        cand = [(i, d) for i in range(s.N) for d in s.c.depths]
        A = []; cur = s.f(A)
        while len(A) < B:
            free = [x for x in cand if all(x[0] != a for a, _ in A)]
            best, bv = None, cur
            for x in free:
                v = s.f(A + [x])
                if v > bv + 1e-12: best, bv = [x], v
            if best is None and pairs and B - len(A) >= 2:
                for x, y in itertools.combinations(free, 2):
                    if x[0] == y[0]: continue
                    v = s.f(A + [x, y])
                    if v > bv + 1e-12: best, bv = [x, y], v
            if best is None: break
            A += best; cur = bv
        return A

def share_sim_rows(c, rd, rows, staged):
    return r4.share_sim(c, rd['rid'][rows], rd['mult'][rows], staged, rd['size'], rd['D'])

METHODS = ['rtd', 'wartd', 'artd', 'ravenI', 'ravenS', 'ravenP']

def run_instance(N, seed, Bmax=4):
    c = r4.Cfg(N=N, L=1500., n_rsu=4, W=3000., rsu_rate=30., M=200, pa=0.6, pb=4.0)
    rd = r4.round_data_grid(c, np.random.default_rng(seed)); ev = RoundEval(c, rd, seed + 1)
    X = Exact(c, rd, ev); opt = X.optimum(Bmax); f0 = opt[0][1]; out = []
    for B in range(1, Bmax + 1):
        c.B = B; fstar = opt[B][1]
        sets = {m: ev.select(m) for m in METHODS}
        sets['exact_greedy'] = X.greedy(B); sets['exact_pair'] = X.greedy(B, pairs=True)
        for m, A in sets.items():
            out.append(dict(N=N, seed=seed, B=B, method=m, f0=f0, fstar=fstar, fA=X.f(A), size=len(A)))
    return out
