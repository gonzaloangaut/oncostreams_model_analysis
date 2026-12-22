"""Frozen-frame elongation proposals for trabajo_final=True (oncostreams).

Physics reference: commit 16d299e7a533dc79acb01c8037f98c25af696125,
tumorsphere/core/elongation_grouped_numba.py and simulation.py.
All potentially rejecting neighbors are included (default grid covers them).
No simulation state is modified. Angular measure from trigonometric roots;
best-of-five orientation statistics use quadrature on feasible intervals.
"""
import numpy as np
from scipy.spatial import cKDTree

AR = 2.7
XI = np.exp(-1.)
M = 5
TAU = 2*np.pi
RANGE = 2*np.sqrt(AR*(-np.log(XI)))  # in units of undeformed radius
SHIFT = np.sqrt(AR)-1
THETA = np.arange(8)*TAU/8
BASIS = np.stack([np.ones(8), np.cos(THETA), np.sin(THETA),
                  np.cos(2*THETA), np.sin(2*THETA)], axis=1)
FIT = np.linalg.pinv(BASIS)


def _trig(c,t):
    t=np.asarray(t)
    return (c[...,0,None]+c[...,1,None]*np.cos(t)+c[...,2,None]*np.sin(t)
            +c[...,3,None]*np.cos(2*t)+c[...,4,None]*np.sin(2*t))


def _roots(c):
    a,b,d,e,f=c
    # tan(theta/2) substitution; pi is always a partition boundary.
    poly=np.array([a-b+e,2*d-4*f,2*a-6*e,2*d+4*f,a+b+e])
    scale=np.max(np.abs(poly))
    if scale==0: return np.empty(0)
    poly=poly/scale
    poly=np.trim_zeros(poly,'f')
    if len(poly)<=1: return np.empty(0)
    z=np.roots(poly)
    # Include nearly real roots; midpoint testing decides the sign.
    real=z.real[np.abs(z.imag)<=1e-7*(1+np.abs(z.real))]
    return np.mod(2*np.arctan(real),TAU)


def feasible_intervals(coeff):
    """Intersection of angular sets with all F_j(theta)>=0."""
    if not len(coeff): return np.array([[0.,TAU]])
    # Conservative harmonic-amplitude bound. Quickly reject impossible cells.
    radius=np.hypot(coeff[:,1],coeff[:,2])+np.hypot(coeff[:,3],coeff[:,4])
    scale=np.maximum(1,np.max(np.abs(coeff),axis=1))
    tol=1e-12*scale
    if np.any(coeff[:,0]+radius < -tol): return np.empty((0,2))
    idx=np.flatnonzero(coeff[:,0]-radius < tol)
    if not len(idx): return np.array([[0.,TAU]])
    # Most restrictive mean first; allows early termination.
    idx=idx[np.argsort(coeff[idx,0]/np.maximum(radius[idx],1e-30))]
    intervals=np.array([[0.,TAU]])
    for i in idx:
        c=coeff[i]
        cuts=np.unique(np.r_[0.,np.pi,TAU,_roots(c)])
        # Midpoint sign on every piece; exact boundary points have zero measure.
        mid=(cuts[:-1]+cuts[1:])/2
        ok=_trig(c,mid)>=0
        good=np.column_stack([cuts[:-1][ok],cuts[1:][ok]])
        if not len(good): return np.empty((0,2))
        lo=np.maximum(intervals[:,None,0],good[None,:,0]);hi=np.minimum(intervals[:,None,1],good[None,:,1])
        mask=hi>lo
        intervals=np.column_stack([lo[mask],hi[mask]])
        if not len(intervals): return intervals
    return intervals


def geometry(theta, dr, aj, bj, pj):
    """Trial overlap exponent and F=ds*quad+log(XI)*beta, dimensionless.
    dr is original center minus neighbor center, minimum image, in r0 units.
    The center is shifted by SHIFT along the polar trial angle.
    """
    theta=np.asarray(theta)[None,:]
    aj,bj,pj=(np.asarray(x)[:,None] for x in (aj,bj,pj))
    di=AR+1/AR; wi=AR-1/AR
    dj=aj**2+bj**2; wj=aj**2-bj**2; ds=di+dj
    beta=ds**2-(wi-wj)**2-4*wi*wj*np.cos(theta-pj)**2
    dx=dr[:,0,None]+SHIFT*np.cos(theta);dy=dr[:,1,None]+SHIFT*np.sin(theta)
    mx=(wi*np.cos(2*theta)+wj*np.cos(2*pj))/ds
    my=(wi*np.sin(2*theta)+wj*np.sin(2*pj))/ds
    quad=(1-mx)*dx**2+(1+mx)*dy**2-2*my*dx*dy
    assert np.all(beta>0)
    return ds*quad/beta, ds*quad+np.log(XI)*beta


def probability(q):
    q=np.clip(q,0,1)
    # 1-(1-q)^5, evaluated without cancellation for very narrow windows.
    s=1-q
    return q*(1+s+s*s+s**3+s**4)


def trial(dr,aj,bj,pj,reference=np.nan,quad_order=16):
    """Single round cell. q: admissible angular measure; p5: success chance.
    Alignment is conditional on winning a five-proposal draw; integrates the
    minimum-score selection, not uniform choice among admissible directions.
    """
    if len(dr):
        _, F=geometry(THETA,dr,aj,bj,pj)
        coeff=F@FIT.T
        # F is a degree-two trig polynomial, not an angular approximation.
        if not np.allclose(_trig(coeff,THETA),F,rtol=1e-10,atol=1e-9):
            raise AssertionError('Unexpected harmonic order')
        ints=feasible_intervals(coeff)
    else: ints=np.array([[0.,TAU]])
    q=float(np.clip(np.diff(ints,axis=1).sum()/TAU,0,1));p5=float(probability(q))
    result=(q,p5,np.nan,np.nan)
    if not q or not np.isfinite(reference): return result
    # Composite Gauss-Legendre integration within all admissible intervals.
    # Split at the alignment classification boundaries before quadrature.
    # Without this, an indicator can converge poorly even for a free cell.
    boundaries=np.mod([reference-np.pi/4,reference+np.pi/4],TAU)
    pieces=[]
    for lo,hi in ints:
        cuts=np.sort(np.r_[lo,boundaries[(boundaries>lo)&(boundaries<hi)],hi])
        pieces.extend(zip(cuts[:-1],cuts[1:]))
    ints=np.asarray(pieces)
    nodes,weights=np.polynomial.legendre.leggauss(quad_order)
    widths=(ints[:,1]-ints[:,0])/2
    t=((ints[:,1]+ints[:,0])[:,None]/2+widths[:,None]*nodes).ravel()
    w=(widths[:,None]*weights/TAU).ravel()
    if len(dr):
        ex,_=geometry(t,dr,aj,bj,pj)
        scores=np.exp(-ex.min(axis=0))
        if np.any(scores>XI+1e-9): raise AssertionError('Invalid angular interval')
    else: scores=np.zeros(len(t))
    # Treat quadrature nodes as weighted score atoms. For a tied score group,
    # P(group wins)=(1-F_before)^5-(1-F_after)^5, shared proportional to mass.
    idx=np.argsort(scores);s=scores[idx];w=w[idx];t=t[idx]
    start=np.r_[0,np.flatnonzero(np.diff(s)!=0)+1];end=np.r_[start[1:],len(s)]
    mass=np.add.reduceat(w,start);before=np.r_[0,np.cumsum(mass)[:-1]]
    a=1-before;b=np.maximum(0,a-mass)
    factor=a**4+a**3*b+a*a*b*b+a*b**3+b**4
    win=w*np.repeat(factor,end-start)
    assert np.isclose(win.sum(),p5,rtol=1e-10,atol=1e-14)
    cosine=np.cos(t-reference)
    return q,p5,float(np.dot(win,cosine)/p5),float(np.dot(win,cosine>=np.cos(np.pi/4))/p5)


def frame_trials(cfg, components, quad_order=16):
    """All round cells, with nearest elongated cell as local polar reference."""
    import pandas as pd
    r2=cfg.major*cfg.minor
    assert np.allclose(r2,r2[0],rtol=1e-8,atol=1e-10), 'Fixed-area assumption'
    r0=float(np.sqrt(r2[0]));ar=cfg.major/cfg.minor
    assert np.all(np.isclose(ar,1,atol=1e-7)|np.isclose(ar,AR,atol=1e-7))
    assert cfg.side>2*(RANGE+SHIFT)*r0, 'Unique relevant periodic image required'
    ids=np.flatnonzero(~cfg.elongated);E=np.flatnonzero(cfg.elongated)
    tree=cKDTree(cfg.xy,boxsize=cfg.side)
    labels=np.full(cfg.N,-1,int);sizes=np.zeros(cfg.N,int)
    labels[components.members]=components.labels;sizes[components.members]=components.sizes[components.labels]
    if len(E) and len(ids):
        distance,j=cKDTree(cfg.xy[E],boxsize=cfg.side).query(cfg.xy[ids]);nearest=E[j]
        dr=cfg.xy[ids]-cfg.xy[nearest];dr-=cfg.side*np.round(dr/cfg.side)
        proj=np.sum(dr*np.column_stack([np.cos(cfg.phi[nearest]),np.sin(cfg.phi[nearest])]),axis=1)/r0
    else:
        distance=np.full(len(ids),np.inf);nearest=np.full(len(ids),-1,int);proj=np.full(len(ids),np.nan)
    lists=tree.query_ball_point(cfg.xy[ids],(RANGE+SHIFT+1e-8)*r0)
    values=[]
    for i,j,neighbors in zip(ids,nearest,lists):
        ns=np.asarray(neighbors,int);ns=ns[ns!=i]
        dr=cfg.xy[i]-cfg.xy[ns];dr-=cfg.side*np.round(dr/cfg.side)
        ref=cfg.phi[j] if j>=0 else np.nan
        values.append(trial(dr/r0,cfg.major[ns]/r0,cfg.minor[ns]/r0,cfg.phi[ns],ref,quad_order))
    out=pd.DataFrame(values,columns=['q','p5','winner_cos','winner_aligned'])
    out['cell']=ids;out['x']=cfg.xy[ids,0]/cfg.side;out['y']=cfg.xy[ids,1]/cfg.side
    out['distance_E']=distance/r0;out['nearest_E']=nearest;out['longitudinal']=proj
    out['nearest_size']=np.where(nearest>=0,sizes[np.maximum(nearest,0)],0)
    out['nearest_is_largest']=np.isin(nearest,components.largest_members)&(nearest>=0)
    return out
