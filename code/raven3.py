
"""RAVEN simulator v3 (second revision).
Changes vs v2: exact mixture likelihood for several negative checks of one replica (R1);
connectivity + integrity audit value (R2); explicit delivery estimators (R3); fair RTD variants (R6);
causal / forecast-based incremental scanning (R7); capability sweep and correlated capability (R8);
packet loss (Gilbert-Elliott), distance-dependent RSU rate and trace-driven mobility (R9);
clipped greedy displaced reward (R10); flooding traffic accounting (R12)."""
import numpy as np
from scipy.special import gammaln
import raven2 as r2
from raven2 import nohit, init_state, futures, knap_greedy, stage_rows

class Cfg(r2.Cfg):
    def __init__(s, **kw):
        r2.Cfg.__init__(s)
        s.loss=False; s.ge_pgb=0.05; s.ge_pbg=0.30; s.hop_loss=0.10; s.bad_rate=0.2
        s.rate_decay=False; s.rate_floor=0.25; s.rate_full=50.
        s.local_period=10.; s.cap_corr=False; s.rho_est='S0'; s.est_split=False
        s.n_theta=40
        for k,v in kw.items(): setattr(s,k,v)

# ---------- damage-fraction mixture (shared latent theta per replica) ----------
def theta_mix(c, nblk):
    """Return per-vehicle damaged-block counts m (N,G+1) and mixture weights w (G+1,): sparse grid + update point."""
    th=np.exp(np.linspace(np.log(c.rho_lo),np.log(c.rho_hi),c.n_theta))
    th=np.append(th, c.rho_update)
    w=np.append(np.full(c.n_theta,(1-c.p_update)/c.n_theta), c.p_update)
    m=np.maximum(1,np.round(th[None,:]*np.asarray(nblk)[:,None]))
    return m, w

# ---------- contacts with optional loss ----------
def ge_states(c, rng, F, N, S1):
    """Gilbert-Elliott channel state per vehicle and slot (True = good)."""
    st=np.ones((F,N,S1),bool)
    if not c.loss: return st
    pi_good=c.ge_pbg/(c.ge_pbg+c.ge_pgb)
    cur=rng.random((F,N))<pi_good
    for t in range(S1):
        st[:,:,t]=cur
        u=rng.random((F,N))
        cur=np.where(cur, u>=c.ge_pgb, u<c.ge_pbg)
    return st

def contacts(c, rsu, pos, rng, keep_true_adj=True):
    F,N,S1,_=pos.shape
    d2=((pos[:,:,:,None,:]-rsu[None,None,None].astype(np.float32))**2).sum(-1)
    near=d2.argmin(-1); dmin=np.sqrt(d2.min(-1)); rid=np.where(dmin<c.R_rsu, near, -1).astype(np.int16)
    del d2
    good=ge_states(c, rng, F, N, S1)
    # bulk-rate multiplier per vehicle and slot
    mult=np.ones((F,N,S1),np.float32)
    if c.rate_decay:
        g=np.clip(1-(1-c.rate_floor)*(dmin-50.)/(c.R_rsu-50.), c.rate_floor, 1.0)
        mult*=g.astype(np.float32)
    if c.loss: mult*=np.where(good,1.0,c.bad_rate).astype(np.float32)
    # message links: V2I if in range and good (and hop not lost); V2V if both good and hop not lost
    nc=int(c.Tc/c.dt); P=pos[:,:,:nc+1]
    def v2i(t):
        ok=(rid[:,:,t]>=0)
        if c.loss: ok&=good[:,:,t]&(rng.random((F,N))>=c.hop_loss)
        return ok
    def adj(t):
        A=((P[:,:,None,t,:]-P[:,None,:,t,:])**2).sum(-1)<c.R_v2v**2
        if c.loss:
            gg=good[:,:,t]; A&=gg[:,:,None]&gg[:,None,:]
            A&=rng.random(A.shape)>=c.hop_loss
        return A
    inR=np.zeros((F,N,nc+1),bool); Alist=[]
    for t in range(nc+1):
        inR[:,:,t]=v2i(t); A=adj(t); Alist.append(A)
    R=np.zeros((F,N,nc+1),bool); R[:,:,nc]=inR[:,:,nc]
    for t in range(nc-1,-1,-1):
        base=inR[:,:,t]|R[:,:,t+1]
        R[:,:,t]=base|(np.einsum('fij,fj->fi',Alist[t].astype(np.uint8),base.astype(np.uint8))>0)
    Fw=np.zeros((F,N,nc+1),bool); Fw[:,:,0]=inR[:,:,0]
    for t in range(1,nc+1):
        base=inR[:,:,t]|Fw[:,:,t-1]
        Fw[:,:,t]=base|(np.einsum('fij,fj->fi',Alist[t].astype(np.uint8),base.astype(np.uint8))>0)
    Atrue=np.stack([A[0] for A in Alist]) if keep_true_adj else None
    return rid, mult, R, Fw, inR[0], Atrue

def share_sim(c, rid, mult, staged, size, D):
    """Processor sharing: each RSU splits slot time equally among staged unfinished vehicles in range;
    a vehicle receives its time share at its own link rate (mult). Capacity left by a vehicle that
    finishes within a slot is not reassigned in that slot."""
    F,N,_=rid.shape; s0=int((c.Tc+c.sigma)/c.dt); Dst=(D/c.dt).astype(int)
    rem=np.where(staged, size[None,:], 0.).astype(float); done=np.zeros((F,N),bool)
    cap=c.rsu_rate*c.dt; fidx=np.repeat(np.arange(F)[:,None],N,1)
    for t in range(s0, int(Dst.max())+1):
        r=rid[:,:,t].astype(int)
        act=staged&~done&(r>=0)&(t<=Dst[None,:])
        if not act.any(): continue
        cnt=np.zeros((F,c.n_rsu)); np.add.at(cnt,(fidx[act],r[act]),1)
        share=np.zeros((F,N)); share[act]=cap/cnt[fidx[act],r[act]]*mult[:,:,t][act]
        rem=rem-share; done|=act&(rem<=1e-9)
    return done

def flood(c, Atrue, inR_true, src, t0, target=None, until_rsu=False):
    """Epidemic flooding on the true contact graph from vehicle set src at slot t0 until slot Tc.
    Every vehicle rebroadcasts once when it first receives. Returns (transmissions, duplicate receptions, delivered)."""
    nc=Atrue.shape[0]-1; N=Atrue.shape[1]
    inf=np.zeros(N,bool); inf[src]=True; newb=inf.copy(); tx=0; dup=0
    for t in range(t0, nc+1):
        if until_rsu and (inf&inR_true[:,t]).any(): return tx+1, dup, True
        if target is not None and inf[target]: return tx, dup, True
        A=Atrue[t]
        rec=A[newb].sum(0) if newb.any() else np.zeros(N,int)
        tx+=int(newb.sum()); dup+=int(rec[inf].sum())
        nxt=inf|(rec>0); newb=nxt&~inf; inf=nxt
        if not newb.any() and not until_rsu and target is None: break
    return tx, dup, False

# ---------- round data ----------
def build_round(c, rsu, pos, rng, size, D, p, w, grp):
    """pos: (M+1,N,S+1,2) with row 0 = true future. Everything the controller estimates uses rows 1..M."""
    rid,mult,R,Fw,inR_true,Atrue=contacts(c, rsu, pos, rng)
    nc=int(c.Tc/c.dt); F=pos.shape[0]; N=c.N
    nblk=np.round(size/c.blk)
    first=np.where(Fw.any(-1),Fw.argmax(-1),10**6)
    aud={}; ready={}
    for d in c.depths:
        delay=c.audit_overhead+d*c.blk/c.read_rate; stp=int(np.ceil(delay/c.dt))
        rd_=first+stp; a=np.zeros((F,N),bool); ok=rd_<=nc; fi,ni=np.nonzero(ok)
        a[fi,ni]=R[fi,ni,rd_[fi,ni]]; aud[d]=a; ready[d]=rd_
    stp=int(np.ceil(c.d_local*c.blk/c.read_rate/c.dt)); loc_s=R[:,:,stp] if stp<=nc else np.zeros((F,N),bool)
    anyR=R.any(-1); tstar=np.where(anyR, nc-np.argmax(R[:,:,::-1],axis=-1), -1)
    s0=int((c.Tc+c.sigma)/c.dt); Dst=(D/c.dt).astype(int)
    tt=np.arange(rid.shape[2]); win=(tt[None,:]>=s0)&(tt[None,:]<=Dst[:,None])
    bytes_alone=(((rid>=0)&win[None])*mult).sum(-1)*c.rsu_rate*c.dt
    dl_alone=bytes_alone>=size[None,:]
    est=slice(1,F)
    rA=dl_alone[est].mean(0); pmarg=c.gamma+(1-c.gamma)*p if c.group>0 else p
    S0=stage_rows((w*pmarg*rA)[None,:], size, c.W)[0]
    stS0=np.repeat(S0[None,:],F,0); dS0=share_sim(c, rid, mult, stS0, size, D)
    cnt=np.zeros((F,c.n_rsu,rid.shape[2]),np.int16)
    fI,iI,tI=np.nonzero((rid>=0)&stS0[:,:,None]&win[None]); np.add.at(cnt,(fI,rid[fI,iI,tI].astype(int),tI),1)
    rr=np.clip(rid.astype(int),0,None)
    occ=cnt[np.arange(F)[:,None,None], rr, np.arange(rid.shape[2])[None,None,:]]
    share=np.where((rid>=0)&win[None], c.rsu_rate*c.dt/(1+occ-(stS0[:,:,None]&(rid>=0)&win[None]).astype(int))*mult, 0.)
    dl_out=share.sum(-1)>=size[None,:]
    dlc=np.where(stS0, dS0, dl_out)
    # local-scan capability
    if c.cap_corr:
        conn=R[est,:,0].mean(0); u=(np.argsort(np.argsort(conn))+1)/N
        cap=rng.random(N)<np.clip(2*c.local_frac*u,0,1)
    else:
        cap=rng.random(N)<c.local_frac
    # forecast-based single local report time: maximise expected scanned blocks delivered
    ts_m=tstar[est]; tgrid=np.arange(nc+1)
    exp_cov=np.array([[ (tg*c.dt*c.scan_rate/c.blk)*np.mean(ts_m[:,i]>=tg) for tg in tgrid] for i in range(N)])
    t_fc=exp_cov.argmax(1)
    return dict(rid=rid, mult=mult, R=R, tstar=tstar, aud=aud, ready=ready, loc_s=loc_s, size=size, nblk=nblk, D=D,
                p=p, w=w, grp=grp, dl_alone=dl_alone, dlc=dlc, S0=S0, cap=cap, t_fc=t_fc, Atrue=Atrue, inR_true=inR_true, first=first)

def draw_round_params(c, rng):
    size=rng.uniform(c.size_min,c.size_max,c.N); D=rng.uniform(c.Tc+c.sigma+c.Dmin_after,c.T,c.N)
    p=np.clip(rng.beta(c.pa,c.pb,c.N),0.005,0.6)
    w=rng.choice(np.array(c.w_levels),c.N,p=np.array(c.w_probs))
    perm=rng.permutation(c.N); grp=np.empty(c.N,int); grp[perm]=np.arange(c.N)//c.group if c.group>0 else np.arange(c.N)
    return size, D, p, w, grp

def round_data_grid(c, rng):
    st=init_state(c, rng)
    pm=futures(c, st, c.M, rng, c.p_straight, 0.0)
    pt=futures(c, st, 1, rng, c.true_p_straight if c.true_p_straight is not None else c.p_straight, c.speed_noise)
    pos=np.concatenate([pt,pm],0); del pm, pt
    size,D,p,w,grp=draw_round_params(c, rng)
    return build_round(c, st['rsu'], pos, rng, size, D, p, w, grp)
