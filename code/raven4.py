"""RAVEN simulator v4 (third revision).
Adds to v3: explicit per-message simulation of every message in the TRUE future (audit challenges, proofs,
local reports and alerts) with independent per-transmission losses, replacing the retrospective reachability
indicators of v3 for the realised outcome (R6); transmission accounting for the same protocol; contention
measurements (R5). The controller's model futures (rows 1..M) are unchanged: it still predicts timeliness with
the reachability recursion. Without loss, the explicit simulation reproduces the v3 indicators exactly.

Forwarding protocol (store-carry-forward epidemic with summary vectors):
  each slot t, every holder of a message that has at least one neighbour not holding it broadcasts once;
  each neighbour that does not hold it receives it independently from each broadcasting neighbour with
  probability 1-hop_loss (both ends in the good channel state); then every holder in RSU range and in the
  good state attempts an upload, which succeeds with probability 1-hop_loss. Undelivered messages are
  carried and retried in later slots until T_c. Without loss every attempt succeeds.
"""
import numpy as np
import raven2 as r2
import raven3 as r3
from raven3 import Cfg, theta_mix, share_sim, draw_round_params, nohit, knap_greedy, stage_rows

def contacts4(c, rsu, pos, rng):
    """Identical random draws to raven3.contacts; additionally returns the true row's geometric adjacency
    and channel states for the explicit message simulation."""
    F,N,S1,_=pos.shape
    d2=((pos[:,:,:,None,:]-rsu[None,None,None].astype(np.float32))**2).sum(-1)
    near=d2.argmin(-1); dmin=np.sqrt(d2.min(-1)); rid=np.where(dmin<c.R_rsu, near, -1).astype(np.int16)
    del d2
    good=r3.ge_states(c, rng, F, N, S1)
    mult=np.ones((F,N,S1),np.float32)
    if c.rate_decay:
        g=np.clip(1-(1-c.rate_floor)*(dmin-50.)/(c.R_rsu-50.), c.rate_floor, 1.0)
        mult*=g.astype(np.float32)
    if c.loss: mult*=np.where(good,1.0,c.bad_rate).astype(np.float32)
    nc=int(c.Tc/c.dt); P=pos[:,:,:nc+1]
    def v2i(t):
        ok=(rid[:,:,t]>=0)
        if c.loss: ok&=good[:,:,t]&(rng.random((F,N))>=c.hop_loss)
        return ok
    Ageo0=[]
    def adj(t):
        A=((P[:,:,None,t,:]-P[:,None,:,t,:])**2).sum(-1)<c.R_v2v**2
        Ageo0.append(A[0].copy())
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
    sd=int(np.ceil(getattr(c,'decision_delay',0.)/c.dt))    # audits are issued after the controller's decision delay
    Fw=np.zeros((F,N,nc+1),bool); Fw[:,:,sd]=inR[:,:,sd]
    for t in range(sd+1,nc+1):
        base=inR[:,:,t]|Fw[:,:,t-1]
        Fw[:,:,t]=base|(np.einsum('fij,fj->fi',Alist[t].astype(np.uint8),base.astype(np.uint8))>0)
    for t in range(nc+1): np.fill_diagonal(Ageo0[t], False)
    true=dict(Ageo=np.stack(Ageo0), good=good[0,:,:nc+1].copy(), inrange=(rid[0,:,:nc+1]>=0))
    return rid, mult, R, Fw, true

# ---------------- explicit message simulation (true future only) ----------------
def simulate_to_rsu(c, true, src, start, rng):
    """K independent messages; message k created at vehicle src[k] in slot start[k]; forwarded to any RSU.
    Returns delivered (K,), delivery slot (K,), transmissions (K,), duplicate receptions (K,)."""
    Ag=true['Ageo']; good=true['good']; inr=true['inrange']; nc=Ag.shape[0]-1; N=Ag.shape[1]
    K=len(src); hold=np.zeros((K,N),bool); done=np.zeros(K,bool); dslot=np.full(K,-1); tx=np.zeros(K); dup=np.zeros(K)
    pl=c.hop_loss if c.loss else 0.0
    for t in range(int(start.min()) if K else 0, nc+1):
        new=(start==t); hold[np.nonzero(new)[0], src[new]]=True
        act=hold.any(1)&~done
        if not act.any(): continue
        G=Ag[t]&good[:,t][:,None]&good[:,t][None,:] if c.loss else Ag[t]
        if t==nc: G=np.zeros_like(G)                    # last slot: upload only (as in the reachability recursion)
        Gf=G.astype(np.float32)
        H=hold[act].astype(np.float32)
        nb_hold=H@Gf                                   # number of holder neighbours per node
        need=(1-H)@Gf                                  # number of non-holder neighbours per node
        bcast=(H>0)&(need>0)
        tx[act]+=bcast.sum(1)
        cand=(H==0)&(nb_hold>0)
        if pl>0:
            nsucc=rng.binomial(nb_hold.astype(int), 1-pl)*cand
        else:
            nsucc=np.where(cand, nb_hold, 0)
        got=nsucc>0
        dup[act]+=np.maximum(nsucc-1,0).sum(1)
        Hn=(H>0)|got
        hold[act]=Hn
        # uploads
        up=Hn&(inr[:,t]&good[:,t])[None,:] if c.loss else Hn&inr[:,t][None,:]
        nup=up.sum(1)
        tx[act]+=nup
        ok=(rng.random(len(nup))>=pl**nup) if pl>0 else (nup>0)
        ok&=nup>0
        idx=np.nonzero(act)[0][ok]; done[idx]=True; dslot[idx]=t
    return done, dslot, tx, dup

def simulate_from_rsu(c, true, targets, rng):
    """One challenge per target vehicle, offered by every RSU in every slot from slot 0; forwarded by V2V.
    Returns first slot at which the target holds it (10**6 if never by T_c), transmissions, duplicates."""
    Ag=true['Ageo']; good=true['good']; inr=true['inrange']; nc=Ag.shape[0]-1; N=Ag.shape[1]
    K=len(targets); hold=np.zeros((K,N),bool); first=np.full(K,10**6); tx=np.zeros(K); dup=np.zeros(K)
    pl=c.hop_loss if c.loss else 0.0; done=np.zeros(K,bool)
    sd=int(np.ceil(getattr(c,'decision_delay',0.)/c.dt))
    for t in range(sd, nc+1):
        act=~done
        if not act.any(): break
        dl=(inr[:,t]&good[:,t]) if c.loss else inr[:,t]
        att=np.repeat(dl[None,:],act.sum(),0)&~hold[act]
        tx[act]+=att.sum(1)                            # RSU transmissions to in-range vehicles that lack it
        recv=att&(rng.random(att.shape)>=pl) if pl>0 else att
        H=hold[act]|recv
        G=Ag[t]&good[:,t][:,None]&good[:,t][None,:] if c.loss else Ag[t]
        if t==sd: G=np.zeros_like(G)                    # first slot: RSU delivery only (as in the forward recursion)
        Gf=G.astype(np.float32); Hf=H.astype(np.float32)
        nb_hold=Hf@Gf; need=(1-Hf)@Gf
        tx[act]+=((Hf>0)&(need>0)).sum(1)
        cand=(Hf==0)&(nb_hold>0)
        nsucc=rng.binomial(nb_hold.astype(int),1-pl)*cand if pl>0 else np.where(cand,nb_hold,0)
        dup[act]+=np.maximum(nsucc-1,0).sum(1)
        H=H|(nsucc>0); hold[act]=H
        ai=np.nonzero(act)[0]; reached=H[np.arange(len(ai)),targets[ai]]
        first[ai[reached]]=t; done[ai[reached]]=True
    return first, tx, dup

def explicit_tables(c, rd, true, rng, report_slots=None):
    """Explicit outcomes for the true future: report delivery for every (vehicle, creation slot),
    challenge arrival per vehicle, proof delivery per (vehicle, depth)."""
    nc=int(c.Tc/c.dt); N=c.N
    if report_slots is None: report_slots=np.arange(nc+1)
    vv,ss=np.meshgrid(np.arange(N),report_slots,indexing='ij'); vv=vv.ravel(); ss=ss.ravel()
    ok,dsl,tx,dup=simulate_to_rsu(c, true, vv, ss, rng)
    rep_ok=np.zeros((N,nc+1),bool); rep_tx=np.full((N,nc+1),np.nan); rep_dup=np.full((N,nc+1),np.nan)
    rep_ok[vv,ss]=ok; rep_tx[vv,ss]=tx; rep_dup[vv,ss]=dup
    first,ctx,cdup=simulate_from_rsu(c, true, np.arange(N), rng)
    aud0={}; ready0={}; ptx={}; pdup={}
    nblk=np.round(rd['size']/c.blk)
    for d in c.depths:
        stp=np.ceil((c.audit_overhead+np.minimum(d,nblk)*c.blk/c.read_rate)/c.dt).astype(int)
        rdy=first+stp; feas=rdy<=nc
        a=np.zeros(N,bool); t_=np.zeros(N); u_=np.zeros(N)
        if feas.any():
            ok2,_,tx2,dup2=simulate_to_rsu(c, true, np.nonzero(feas)[0], rdy[feas], rng)
            a[feas]=ok2; t_[feas]=tx2; u_[feas]=dup2
        aud0[d]=a; ready0[d]=rdy; ptx[d]=t_; pdup[d]=u_
    return dict(rep_ok=rep_ok, rep_tx=rep_tx, rep_dup=rep_dup, first0=first, ch_tx=ctx, ch_dup=cdup,
                aud0=aud0, ready0=ready0, proof_tx=ptx, proof_dup=pdup)

def build_round(c, rsu, pos, rng, size, D, p, w, grp, xseed=None):
    """As raven3.build_round (identical random draws), plus explicit true-future message outcomes (drawn from a
    separate generator) that replace row 0 of the timeliness indicators."""
    rid,mult,R,Fw,true=contacts4(c, rsu, pos, rng)
    rd=_assemble(c, rid, mult, R, Fw, rng, size, D, p, w, grp)
    xr=np.random.default_rng(xseed if xseed is not None else rng.integers(2**62))
    ex=explicit_tables(c, rd, true, xr)
    rd.update(ex); rd['true']=true
    rd['R_reach0']=R[0].copy(); rd['aud_reach0']={d:rd['aud'][d][0].copy() for d in c.depths}
    nc=int(c.Tc/c.dt)
    for d in c.depths:
        rd['aud'][d][0]=ex['aud0'][d]; rd['ready'][d][0]=ex['ready0'][d]
    # realised 'latest successful report slot' (oracle reference) and sampled-check / full-scan arrivals
    anyok=ex['rep_ok'].any(1)
    rd['tstar'][0]=np.where(anyok, nc-np.argmax(ex['rep_ok'][:,::-1],axis=1), -1)
    stp=int(np.ceil(c.d_local*c.blk/c.read_rate/c.dt))
    rd['loc_s'][0]=ex['rep_ok'][:,stp] if stp<=nc else False
    return rd

def _assemble(c, rid, mult, R, Fw, rng, size, D, p, w, grp):
    """Body of raven3.build_round after contacts (copied so that random draws are identical)."""
    nc=int(c.Tc/c.dt); F=rid.shape[0]; N=c.N
    nblk=np.round(size/c.blk)
    first=np.where(Fw.any(-1),Fw.argmax(-1),10**6)
    aud={}; ready={}
    for d in c.depths:
        deff=np.minimum(d,nblk)                       # effective depth: at most the bundle's blocks (R1, round 4)
        stp=np.ceil((c.audit_overhead+deff*c.blk/c.read_rate)/c.dt).astype(int)
        rd_=first+stp[None,:]; a=np.zeros((F,N),bool); ok=rd_<=nc; fi,ni=np.nonzero(ok)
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
    if c.cap_corr:
        conn=R[est,:,0].mean(0); u=(np.argsort(np.argsort(conn))+1)/N
        cap=rng.random(N)<np.clip(2*c.local_frac*u,0,1)
    else:
        cap=rng.random(N)<c.local_frac
    ts_m=tstar[est]; tgrid=np.arange(nc+1)
    exp_cov=np.array([[ (tg*c.dt*c.scan_rate/c.blk)*np.mean(ts_m[:,i]>=tg) for tg in tgrid] for i in range(N)])
    t_fc=exp_cov.argmax(1)
    return dict(rid=rid, mult=mult, R=R, tstar=tstar, aud=aud, ready=ready, loc_s=loc_s, size=size, nblk=nblk, D=D,
                p=p, w=w, grp=grp, dl_alone=dl_alone, dlc=dlc, S0=S0, cap=cap, t_fc=t_fc, first=first)

def round_data_grid(c, rng):
    st=r2.init_state(c, rng)
    pm=r2.futures(c, st, c.M, rng, c.p_straight, 0.0)
    pt=r2.futures(c, st, 1, rng, c.true_p_straight if c.true_p_straight is not None else c.p_straight, c.speed_noise)
    pos=np.concatenate([pt,pm],0); del pm, pt
    size,D,p,w,grp=draw_round_params(c, rng)
    return build_round(c, st['rsu'], pos, rng, size, D, p, w, grp)

# ---------------- contention measurement on the true future ----------------
def contention_stats(c, rd, staged):
    """staged: (N,) bool staged set. Measures, on the true future, how often staged transfers share an RSU."""
    rid=rd['rid'][0]; mult=rd['mult'][0]; size=rd['size']; D=rd['D']
    s0=int((c.Tc+c.sigma)/c.dt); Dst=(D/c.dt).astype(int); N=len(size)
    rem=np.where(staged,size,0.).astype(float); done=np.zeros(N,bool); cap=c.rsu_rate*c.dt
    cslots=0; shared=0; busy=0; total_rsu_slots=0; used_air=0.
    for t in range(s0, int(Dst.max())+1):
        r=rid[:,t].astype(int)
        act=staged&~done&(r>=0)&(t<=Dst)
        total_rsu_slots+=c.n_rsu
        if not act.any(): continue
        cnt=np.bincount(r[act],minlength=c.n_rsu)
        cslots+=act.sum(); shared+=(cnt[r[act]]>=2).sum(); busy+=(cnt>0).sum()
        share=np.zeros(N); share[act]=cap/cnt[r[act]]*mult[act,t]
        need=rem[act]; got=np.minimum(share[act],need)
        used_air+=(got/np.maximum(share[act],1e-12)/cnt[r[act]]).sum()   # fraction of each RSU slot actually used
        rem=rem-share; done|=act&(rem<=1e-9)
    dl_alone=rd['dl_alone'][0]
    return dict(contact_slots=int(cslots), shared_slots=int(shared), rsu_busy=int(busy), rsu_slots=int(total_rsu_slots),
                air_used=float(used_air), staged_n=int(staged.sum()), delivered_n=int(done.sum()),
                fail_contention=int((staged&dl_alone&~done).sum()), fail_mobility=int((staged&~dl_alone).sum()))
