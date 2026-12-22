"""Rebuild cluster labels from fixed-N OVITO snapshots (state-diagram V1--V3).

This module reproduces Culture.calculate_clusters edges for instantaneous
round/elongated morphologies with PBC. It changes no simulation code or data.

Graph specs: phenotype in {round,elongated}; alignment in {spatial,polar,nematic}
(only spatial for round); range_factor = 1.0 (the sole factor recorded in V1--V3). Cell pairs link when
xi_ij > overlap_threshold_ratio**(range_factor**2), with theta_c = 45 deg.

Use the cluster Parquet summary for statistical analysis; labels are reconstructed
ONLY to highlight which cells belong to a component in selected OVITO frames.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

XI_C = float(np.exp(-1.0))
RANGE_FACTORS = (1.0,)
ALIGNMENT_DEGREES = 45.0
GRAPH_SPECS = tuple((phen, ali, a)
                    for a in RANGE_FACTORS
                    for phen, aligns in (("round", ("spatial",)),
                                          ("elongated", ("spatial", "polar", "nematic")))
                    for ali in aligns)

@dataclass(frozen=True)
class Configuration:
    side: float
    xy: np.ndarray        # shape (N,2), positions wrapped in [0,L)
    major: np.ndarray     # ellipse semi-major axis
    minor: np.ndarray     # ellipse semi-minor axis
    phi: np.ndarray       # body-axis angle
    elongated: np.ndarray # bool
    source: str = ""

    @property
    def N(self) -> int:
        return len(self.xy)

@dataclass(frozen=True)
class Components:
    members: np.ndarray     # global cell indices in this graph, ascending
    labels: np.ndarray      # component id for every member
    sizes: np.ndarray       # component size per id
    largest_members: np.ndarray
    n_edges: int

    @property
    def s1(self) -> int:
        return int(self.sizes.max()) if self.sizes.size else 0

    @property
    def s2(self) -> int:
        return int(np.partition(self.sizes,-2)[-2]) if self.sizes.size>1 else 0

    @property
    def n_clusters(self) -> int:
        return len(self.sizes)


def load_ovito(path: Path) -> Configuration:
    """Read exactly the extended-XYZ layout written by tumorsphere OvitoOutput."""
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        n = int(stream.readline().strip())
        header = stream.readline()
    lat = re.search(r'Lattice="([^"]+)"', header)
    if lat is None:
        raise ValueError(f"Missing Lattice header: {path}")
    dims = np.fromstring(lat.group(1), sep=" ")
    if dims.size != 9 or not np.isclose(dims[0],dims[4]) or dims[0]<=0:
        raise ValueError(f"Expected 2D square box: {path}: {dims}")
    side = float(dims[0])
    required = ("species:S:1", "pos:R:3", "aspherical_shape:R:3", "orientation:R:4")
    if not all(field in header for field in required):
        raise ValueError(f"Unexpected OVITO field layout: {path}")
    # species x y z a b c qx qy qz qw Color (order verified in tumorsphere output)
    values = np.loadtxt(path, skiprows=2, usecols=range(1,12), ndmin=2)
    if values.shape != (n, 11):
        raise ValueError(f"Wrong OVITO record count/shape in {path}: {values.shape}")
    a,b=values[:,3],values[:,4]
    if np.any(a<=0) or np.any(b<=0):
        raise ValueError("Nonpositive cell semi-axis")
    # The simulator writes q_z=sin(phi/2), q_w=cos(phi/2)
    phi = np.mod(2 * np.arctan2(values[:,8],values[:,9]), 2*np.pi)
    elongated = ~np.isclose(a,b,rtol=1e-6,atol=1e-6)
    return Configuration(side, np.mod(values[:,:2],side), a,b,phi,elongated,str(path))


def gaussian_overlap_edges(cfg: Configuration, range_factors=RANGE_FACTORS,
                           xi_c=XI_C):
    """Return candidate i,j, xi and cos(dphi); same normalized overlap as Culture.

    Computes the unnormalized Gaussian-overlap *ratio*, not the ratio of
    ellipsoid contour intersections. Uses cKDTree only to shortlist candidates.
    """
    if cfg.N==0:
        return (np.empty(0,int),np.empty(0,int),np.empty(0,float),np.empty(0,float))
    r0sq = cfg.major * cfg.minor  # constant and = radius**2 in fixed-area model
    if not np.allclose(r0sq,r0sq[0],rtol=2e-5,atol=1e-6):
        raise ValueError("Input cells do not have common fixed area")
    r0=float(np.sqrt(r0sq[0]))
    ar=cfg.major/cfg.minor
    max_ar=float(max(2.7, ar.max()))
    search_radius=2*r0*np.sqrt(max_ar*(-np.log(xi_c)))*max(range_factors)
    # Candidate search MUST be periodic too. Using minimum images only after
    # candidate selection silently loses all bonds across box boundaries.
    candidates=cKDTree(cfg.xy, boxsize=cfg.side).query_pairs(
        r=search_radius, output_type='ndarray')
    if candidates.size==0:
        return (np.empty(0,int),np.empty(0,int),np.empty(0,float),np.empty(0,float))
    i,j=candidates[:,0],candidates[:,1]
    dr=cfg.xy[i]-cfg.xy[j]
    dr-=cfg.side*np.round(dr/cfg.side)
    d=cfg.major**2+cfg.minor**2
    eps=(cfg.major**2-cfg.minor**2)/d
    weight=d*eps
    c=np.cos(cfg.phi[i]-cfg.phi[j])
    beta=(d[i]+d[j])**2-(weight[i]-weight[j])**2-4*weight[i]*weight[j]*c**2
    if np.any(beta<=0):
        raise ValueError("Nonpositive beta in Gaussian overlap")
    diag=d[i]+d[j]
    mx=(weight[i]*np.cos(2*cfg.phi[i])+weight[j]*np.cos(2*cfg.phi[j]))/diag
    my=(weight[i]*np.sin(2*cfg.phi[i])+weight[j]*np.sin(2*cfg.phi[j]))/diag
    quad=(1-mx)*dr[:,0]**2+(1+mx)*dr[:,1]**2-2*my*dr[:,0]*dr[:,1]
    exponent=diag/beta*quad
    xi=np.exp(-np.maximum(0,exponent))
    return i,j,xi,c


def _components(nodes: np.ndarray, ii: np.ndarray, jj: np.ndarray, n_all: int) -> Components:
    nodes=np.asarray(nodes,dtype=int)
    if not nodes.size:
        return Components(nodes,np.empty(0,int),np.empty(0,int),nodes,np.int64(0).item())
    # Remap global cell ids to phenotype-specific ids. All n_all cells are visited.
    mapping=np.full(n_all,-1,dtype=int)
    mapping[nodes]=np.arange(nodes.size)
    ia=mapping[ii];ja=mapping[jj]
    if np.any(ia<0) or np.any(ja<0):
        raise AssertionError("Cross-phenotype edge supplied to component builder")
    data=np.ones(2*len(ia),dtype=np.int8)
    sparse=coo_matrix((data,(np.r_[ia,ja],np.r_[ja,ia])),shape=(len(nodes),len(nodes))).tocsr()
    n_components,labels=connected_components(sparse,directed=False)
    sizes=np.bincount(labels,minlength=n_components)
    # Deterministic tie resolution: first component in input ascending index order.
    largest=int(np.argmax(sizes))
    return Components(nodes,labels,sizes,nodes[labels==largest],len(ia))


def rebuild_clusters(cfg: Configuration, *,range_factors=RANGE_FACTORS,
                     angle_deg=ALIGNMENT_DEGREES,xi_c=XI_C) -> dict:
    """Return all cluster assignments for requested range factors."""
    i,j,xi,c=gaussian_overlap_edges(cfg,range_factors,xi_c)
    one=np.where(~cfg.elongated)[0]
    elong=np.where(cfg.elongated)[0]
    cos_limit=np.cos(np.deg2rad(angle_deg))
    rr=(~cfg.elongated[i]) & (~cfg.elongated[j])
    ee=cfg.elongated[i] & cfg.elongated[j]
    results={}
    for a in range_factors:
        close=xi > xi_c**(a*a) # strict inequality exactly as calculate_clusters
        mask=rr&close
        results['round','spatial',float(a)]=_components(one,i[mask],j[mask],cfg.N)
        for alignment in ('spatial','polar','nematic'):
            mask=ee&close
            if alignment=='polar':mask=mask & (c >= cos_limit)
            elif alignment=='nematic':mask=mask & (np.abs(c) >= cos_limit)
            results['elongated',alignment,float(a)]=_components(elong,i[mask],j[mask],cfg.N)
    return results


def validate_against_summary(cfg,clusters,cluster_summary,rho,kappa,seed,time=2000.,
                             atol=0,rtol=0):
    """Require agreement of reconstructed S1/S2/count with recorded cluster summaries.

    The comparison is performed for selected seed+time, all requested graphs.
    Raises with a detailed mismatch list, never silently accepts different rules.
    """
    import pandas as pd
    subset=cluster_summary[
        np.isclose(cluster_summary['rho'],rho) &
        np.isclose(cluster_summary['kappa'],kappa) &
        cluster_summary['seed'].eq(seed) &
        np.isclose(cluster_summary['time'],time)
    ]
    records=[]
    for (phen,ali,a),result in clusters.items():
        source=subset[(subset.phenotype==phen)&(subset.alignment==ali)&
                      np.isclose(subset.range_factor,a)]
        if len(source)!=1:
            raise ValueError(f"Expected exactly one summary row for {(phen,ali,a)} at {(rho,kappa,seed,time)}; got {len(source)}")
        row=source.iloc[0]
        stats={'S1':result.s1,'S2':result.s2,'number_of_clusters':result.n_clusters,
               'number_of_cells_phenotype':len(result.members)}
        for col,val in stats.items():
            if col not in source.columns:
                raise KeyError(f"Required stored summary column {col} missing")
            if not np.isclose(float(row[col]),float(val),atol=atol,rtol=rtol):
                records.append((phen,ali,a,col,val,row[col]))
    if records:
        raise AssertionError(f"OVITO reconstructed clusters disagree with saved Parquet: {records[:12]}")
    return len(clusters)


def ellipse_render(ax,cfg,selected_indices,*,title=None,show_all=True):
    """Draw cell ellipses and PBC copies, using highlight for the chosen component."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Ellipse
    selected=np.zeros(cfg.N,bool)
    selected[np.asarray(selected_indices,int)]=True
    # Draw neutral cells first, colored largest component on top.
    for subset,color,edge,lw in ((~selected,(.77,.79,.81,1),(.28,.30,.32,.36),.13),
                                 (selected,(.10,.50,.77,1),(.03,.22,.36,.90),.35)):
        if not show_all and np.all(~subset):continue
        patches=[]
        for idx in np.flatnonzero(subset):
            x,y=cfg.xy[idx];a,b=cfg.major[idx],cfg.minor[idx]
            # Duplicate ellipses potentially crossing periodic seams.
            dx=[0.];dy=[0.]
            if x<max(a,b):dx.append(cfg.side)
            if x>cfg.side-max(a,b):dx.append(-cfg.side)
            if y<max(a,b):dy.append(cfg.side)
            if y>cfg.side-max(a,b):dy.append(-cfg.side)
            for ox in dx:
                for oy in dy:
                    patches.append(Ellipse((x+ox,y+oy),2*a,2*b,angle=np.rad2deg(cfg.phi[idx])))
        if patches:
            ax.add_collection(PatchCollection(patches,facecolor=color,edgecolor=edge,
                                            linewidths=lw,rasterized=True))
    ax.set_xlim(0,cfg.side);ax.set_ylim(0,cfg.side);ax.set_aspect('equal')
    ax.set_xticks([]);ax.set_yticks([])
    if title:ax.set_title(title,fontsize=10.5)
    return ax


def orientation_render(ax, cfg: Configuration, *, title=None):
    """Draw the original configuration with the same color rule as notebook 03.

    Elongated cells: polar angle phi on a circular HSV colormap, muted with
    neutral gray (strength 0.76). Round cells: gray. This is an observational
    rendering of OVITO geometry, not cluster membership or cell velocity.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Ellipse

    color_strength = 0.76
    neutral_gray = 0.46
    face = np.array(plt.get_cmap("hsv")(cfg.phi / (2 * np.pi)), copy=True)
    face[:, :3] = color_strength * face[:, :3] + (1 - color_strength) * neutral_gray
    face[~cfg.elongated] = (0.68, 0.68, 0.68, 1.0)

    patches, colors = [], []
    for i in range(cfg.N):
        x, y = cfg.xy[i]
        a, b = float(cfg.major[i]), float(cfg.minor[i])
        dx, dy = [0.0], [0.0]
        # Rotation can extend an ellipse beyond either unrotated semi-axis.
        # A conservative PBC bounding radius avoids clipped copies.
        extent = max(a, b)
        if x < extent: dx.append(cfg.side)
        if x > cfg.side - extent: dx.append(-cfg.side)
        if y < extent: dy.append(cfg.side)
        if y > cfg.side - extent: dy.append(-cfg.side)
        for ox in dx:
            for oy in dy:
                patches.append(Ellipse((x + ox, y + oy), 2*a, 2*b,
                                       angle=np.rad2deg(cfg.phi[i])))
                colors.append(face[i])

    if patches:
        ax.add_collection(PatchCollection(
            patches, facecolors=colors,
            edgecolors=(0.06, 0.06, 0.06, 0.70),
            linewidths=0.29, rasterized=True,
        ))
    ax.set_xlim(0, cfg.side)
    ax.set_ylim(0, cfg.side)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10.5)
    return ax
