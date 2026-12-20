"""Exact enumeration for the complementary-audits proposition: one repair slot, q = rho = 1, independent damage.
Prints f(A) for A = {}, {a}, {b}, {a, b}; expected 0.8, 0.8, 0.8, 0.825."""
p = {'a': .8, 'b': .5}; w = {'a': 1., 'b': .75}; s = {'a': .5, 'b': 1.}
def f(aud):
    tot = 0.
    for da in (0, 1):
        for db in (0, 1):
            pr = (p['a'] if da else 1 - p['a']) * (p['b'] if db else 1 - p['b']); dmg = {'a': da, 'b': db}
            outs = [({}, 1.)]
            for x in aud:
                new = []
                for ev, po in outs:
                    if dmg[x]: new += [({**ev, x: 1}, po * s[x]), ({**ev, x: 0}, po * (1 - s[x]))]
                    else: new += [({**ev, x: 0}, po)]
                outs = new
            for ev, po in outs:
                post = {x: (1. if ev[x] else p[x] * (1 - s[x]) / (1 - p[x] * s[x])) if x in ev else p[x] for x in 'ab'}
                pick = max('ab', key=lambda x: (w[x] * post[x], x == 'a'))
                tot += pr * po * w[pick] * dmg[pick]
    return tot
for A in ([], ['a'], ['b'], ['a', 'b']): print(A, round(f(A), 6))
