
import itertools, numpy as np
def f_exact(P, S, Q, W, R, K, A):
    """Expected restored weight with audit set A: independent damage, accurate-when-positive audits,
    top-K plan ranked by w*posterior*r (r deterministic deliverability weight)."""
    N=len(P); tot=0.0
    for C in itertools.product([0,1],repeat=N):
        pc=float(np.prod([P[i] if C[i] else 1-P[i] for i in range(N)]))
        if pc==0: continue
        opts=[]
        for i in A:
            o=[('late',1-Q[i])]
            o+= [('alert',Q[i]*S[i]),('neg',Q[i]*(1-S[i]))] if C[i] else [('neg',Q[i])]
            opts.append(o)
        for combo in (itertools.product(*opts) if A else [()]):
            pr=pc*float(np.prod([x[1] for x in combo])) if combo else pc
            if pr==0: continue
            post=list(P)
            for i,(o,_) in zip(A,combo):
                if o=='alert': post[i]=1.0
                elif o=='neg': post[i]=P[i]*(1-S[i])/(1-P[i]*S[i])
            score=[W[i]*post[i]*R[i] - 1e-12*i for i in range(N)]
            pick=np.argsort(score)[::-1][:K]
            tot+=pr*sum(W[i]*C[i]*R[i] for i in pick)
    return tot
