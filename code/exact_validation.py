
import numpy as np, itertools, pandas as pd
from raven3 import *
from raven3_eval import RoundEval
from scipy.stats import spearmanr

def exact_knap(v, b, Wb, mask):
    idx=[j for j in range(len(v)) if mask[j] and v[j]>0]; best=0.
    for r in range(len(idx)+1):
        for S in itertools.combinations(idx, r):
            if sum(b[j] for j in S)<=Wb: best=max(best, sum(v[j] for j in S))
    return best

def validate_round(c, seed):
    rd=round_data_grid(c, np.random.default_rng(seed)); ev=RoundEval(c, rd, seed+777)
    N=c.N; b=rd['size']; w=rd['w']; p=ev.pm; est=ev.est
    subsets=[S for r in range(N+1) for S in itertools.combinations(range(N),r) if sum(b[j] for j in S)<=c.W]
    Dsub=[]
    for S in subsets:
        st=np.zeros((ev.F,N),bool); st[:,list(S)]=True
        Dsub.append(share_sim(c, rd['rid'], rd['mult'], st, b, rd['D']) if S else np.zeros((ev.F,N),bool))
    Dsub=np.stack(Dsub)            # (nS, F, N)
    Smask=np.zeros((len(subsets),N),bool)
    for k,S in enumerate(subsets): Smask[k,list(S)]=True
    def best_value(post, rows):
        rho=Dsub[:,rows,:].mean(1)                     # (nS,N) delivery prob of each member given the subset
        vals=(Smask*rho*(w*post)[None,:]).sum(1); k=vals.argmax(); return vals[k], k, vals
    out=dict(seed=seed)
    # --- A: staging estimators vs exact optimum (no evidence) ---
    vstar,kstar,vals=best_value(p, est)
    def plan_value(rho_hat):
        st=stage_rows((w*p*rho_hat)[None,:], b, c.W)[0]
        k=[i for i,S in enumerate(Smask) if (S==st).all()][0]; return vals[k], st
    for name,rho in [('alone',rd['dl_alone'][est].mean(0)),('S0',rd['dlc'][est].mean(0)),('insert',ev._insert_dl()[est].mean(0))]:
        v,st=plan_value(rho); out['stage_'+name]=v/vstar if vstar>0 else np.nan
        if name=='S0': st_S0=st; rho_S0=rho
    st=st_S0.copy(); rho_r=rho_S0.copy()
    for _ in range(3):
        k=[i for i,S in enumerate(Smask) if (S==st).all()][0]; rho_r=rho_r.copy(); rho_r[st]=Dsub[k][est].mean(0)[st]
        st2=stage_rows((w*p*rho_r)[None,:], b, c.W)[0]
        if (st2==st).all(): break
        st=st2
    k=[i for i,S in enumerate(Smask) if (S==st).all()][0]; out['stage_recompute']=vals[k]/vstar if vstar>0 else np.nan
    # --- B: exact single-audit value (depth 64) vs indices ---
    d=c.d_fixed; Gx=np.zeros(N)
    for i in range(N):
        tm=rd['aud'][d][:,i]; rows1=est[tm[est]]; rows0=est[~tm[est]]; q=len(rows1)/len(est)
        s_i=ev.shat[d][i]; ps=p[i]*s_i; r=p[i]*(1-s_i)/(1-ps)
        val=0.
        if len(rows1):
            pa=p.copy(); pa[i]=1.; pn=p.copy(); pn[i]=r
            val+=q*(ps*best_value(pa,rows1)[0]+(1-ps)*best_value(pn,rows1)[0])
        if len(rows0): val+=(1-q)*best_value(p,rows0)[0]
        Gx[i]=val-vstar
    idx={}
    gI,_=ev.index('full'); idx['ravenI']=gI
    gInt,_=ev.index('int'); idx['ravenI_int']=gInt
    idx['wrtd']=w*p*ev.shat[d]*ev.qhat[d]*ev.rbase; idx['rtd']=p*ev.shat[d]*ev.qhat[d]*ev.rbase; idx['risk']=p.copy()
    for k_,sc in idx.items():
        out['rho_'+k_]=spearmanr(sc,Gx).correlation if np.std(sc)>0 and np.std(Gx)>0 else np.nan
        out['top1_'+k_]=Gx[int(np.argmax(sc))]/Gx.max() if Gx.max()>0 else np.nan
    out['Gmax']=Gx.max(); out['n_pos']=int((Gx>1e-9).sum())
    # --- C: greedy vs exact displaced reward ---
    v=w*p*ev.rbase; ch=[]; ce=[]; neg=0
    for i in range(N):
        if b[i]>c.W: continue
        m=np.ones(N,bool); m[i]=False
        cg=knap_greedy(v,b,c.W,m)-knap_greedy(v,b,c.W-b[i],m); neg+=cg<0
        cx=exact_knap(v,b,c.W,m)-exact_knap(v,b,c.W-b[i],m); ch.append(max(cg,0)); ce.append(cx)
    ch=np.array(ch); ce=np.array(ce)
    out['c_mae']=float(np.mean(np.abs(ch-ce))); out['c_rel']=float(np.mean(np.abs(ch-ce))/max(np.mean(ce),1e-12)); out['c_negfrac']=neg/len(ch)
    out['n_subsets']=len(subsets)
    return out
