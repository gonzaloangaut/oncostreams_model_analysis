#!/usr/bin/env python3
"""Merge validated recruitment tables, never raw trajectories or overlapping parents."""
from __future__ import annotations
import argparse, json, shutil, tempfile
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OLD_COUNTS={.94:8,.96:8,.98:8}
NEW_COUNTS={.94:16,.96:16,.98:14}
BASE=("summary","intervals","trajectories","events")
# Fields copied and verified against each per-parent parquet.
STAGES={
    "local_geometry": ({"file":"rows"},("controls","sampling_seed")),
    "dynamic_space": ({"neighbors":"rows","anchors":None},("instant_per_run","pairs_per_run","sampling_seed","lags","radius")),
    "dynamic_selection": ({"budget":"n_budget","landmarks":"n_landmarks"},("stride",)),
    "selection_mechanisms": ({"removals":"n_removals","windows":"n_windows","episodes":"n_episodes"},("stride",)),
    "request_alignment": ({"file":"rows"},()),
    "active_propagation": ({"neighbors":"rows","anchors":"n_births"},("births_per_run","sampling_seed","lags","radius")),
    "propagation_events": ({"links":"rows"},()),
}
KEY=["rho","seed"]

def require(ok,msg):
    if not ok: raise ValueError(msg)

def read(path):
    return json.loads(path.read_text())

def write(path,data):
    path.write_text(json.dumps(data,indent=2)+"\n")

def key(row):
    return float(row["rho"]),int(row["seed"])

def index(rows,counts,label):
    d={key(r):r for r in rows}
    require(len(d)==len(rows),f"{label}: duplicate parent")
    require(Counter(k[0] for k in d)==counts,f"{label}: wrong cohort counts")
    return d

def table_keys(t):
    return set(zip(t.rho.astype(float),t.seed.astype("int64")))

def check_base(where,keys):
    m=read(where/"_SUCCESS.json")
    require(m["n_runs"]==len(keys),f"{where}: wrong run count")
    d={n:pd.read_parquet(where/(n+".parquet")) for n in BASE}
    s,i,t,e=(d[n] for n in BASE)
    for n,x in d.items():
        require(table_keys(x)<=keys,f"{where}/{n}: foreign parent")
    require(len(s)==len(keys) and table_keys(s)==keys and not s.duplicated(KEY).any(),"Invalid base summary")
    for x,col in [(i,"t_start"),(t,"t")]:
        require(table_keys(x)==keys and not x.duplicated(KEY+[col]).any(),"Missing or duplicate time rows")
    require(not e.duplicated(KEY+["step","cell_id","event_order"]).any(),"Duplicate events")
    require((s.start==200000).all() and (s.end==210000).all() and (s.n_frames==10001).all(),"Wrong time window")
    np.testing.assert_array_equal(s.R_to_E-s.E_to_R,np.rint(1000*(s.f_E_final-s.f_E_initial)).astype(int))
    for k in keys:
        mask=lambda x:x.rho.eq(k[0])&x.seed.eq(k[1])
        q=s.loc[mask(s)].iloc[0]; v=i.loc[mask(i)].sort_values("t_start")
        z=t.loc[mask(t)].sort_values("t")
        ev=e.loc[mask(e)]
        require(len(v)==100 and len(z)==10001 and len(ev)==q.n_events,f"{k}: wrong time/event count")
        np.testing.assert_allclose(v.t_start,np.arange(100),atol=1e-9)
        np.testing.assert_allclose(v.t_end,np.arange(1,101),atol=1e-9)
        np.testing.assert_allclose(z.t,np.arange(10001)*.01,atol=1e-9)
        require(v.R_to_E.sum()==q.R_to_E and v.E_to_R.sum()==q.E_to_R,f"{k}: count balance")
        require((ev.event_type==1).sum()==q.R_to_E and (ev.event_type==3).sum()==q.E_to_R,f"{k}: event balance")
        require(abs(z.f_E.iloc[0]-q.f_E_initial)<1e-9 and abs(z.f_E.iloc[-1]-q.f_E_final)<1e-9,f"{k}: endpoint mismatch")
    return d

def validate_stage(root,stage,counts,keys):
    m=read(root/stage/"_SUCCESS.json")
    fields,params=STAGES[stage]
    outputs=index(m["outputs"],counts,stage)
    require(set(outputs)==keys,f"{stage}: wrong parents")
    if "runs" in m:
        require({key(r) for r in m["runs"]}==keys,f"{stage}: run manifest mismatch")
    for param in params:
        require(param in m,f"{stage}: no configuration value {param}")
    return m,outputs

def copy_stage(root,stage,outputs,dest):
    fields,_=STAGES[stage]
    used=set()
    for k,row in sorted(outputs.items()):
        for field,count in fields.items():
            file=row[field]
            require(Path(file).name==file and file.endswith(".parquet"),f"Unexpected {stage} path: {file}")
            require(file not in used,f"Duplicate file {file}")
            used.add(file)
            src=root/stage/file; target=dest/stage/file
            require(src.is_file() and not target.exists(),f"Missing or duplicate {src}")
            x=pd.read_parquet(src)
            require(table_keys(x)<={k},f"Foreign parent in {src}")
            if count: require(len(x)==int(row[count]),f"Row count mismatch in {src}")
            elif stage=="dynamic_space" and field=="anchors":
                require(int(x.group.eq("instant").sum())==int(row["n_instant"])
                        and int((x.group.eq("matched")&x.arm.eq("birth")).sum())==int(row["n_pairs"]),
                        f"Anchor count mismatch: {src}")
            shutil.copy2(src,target)

def merge(old,new,out):
    old,new,out=old.resolve(strict=True),new.resolve(strict=True),out.resolve()
    require(not out.exists(),f"Choose a new output directory: {out}")
    om,nm=(read(r/"_SUCCESS.json") for r in (old,new))
    oi=index(om["runs"],OLD_COUNTS,"old root");ni=index(nm["runs"],NEW_COUNTS,"expanded root")
    require(set(oi).isdisjoint(ni),"Overlapping parent cohorts")
    require({key(r) for r in nm["original_parents"]}==set(oi),"Old cohort differs from the CCAD provenance")
    require(nm["n_runs"]==46 and om["n_runs"]==24,"Wrong root counts")
    for k,r in {**oi,**ni}.items():
        require((int(r["start"]),int(r["end"]))==(200000,210000),f"Wrong segment {k}")
    runs=[dict(rho=k[0],seed=k[1],start=int(r["start"]),end=int(r["end"]),
               initial_elongated=int(r["initial_elongated"]),
               cohort=("pilot" if k in oi else "expanded")) for k,r in sorted({**oi,**ni}.items())]
    md={}
    for stage,(_,params) in STAGES.items():
        a,ar=validate_stage(old,stage,OLD_COUNTS,set(oi))
        b,br=validate_stage(new,stage,NEW_COUNTS,set(ni))
        require(a.get("schema",1)==b.get("schema",1)==1,f"{stage}: schema mismatch")
        for prm in params: require(a[prm]==b[prm],f"{stage}: {prm} differs, {a[prm]} vs {b[prm]}")
        md[stage]=(a,ar,b,br)
    # Old propagation links were generated using the exact previous active manifest.
    if "source_manifest" in md["propagation_events"][0]:
        require(md["propagation_events"][0]["source_manifest"]==md["active_propagation"][0],"Old propagation source changed")
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix=out.name+".partial.",dir=out.parent))
    try:
        od,nd=check_base(old,set(oi)),check_base(new,set(ni))
        for name in BASE:
            a,b=od[name],nd[name]
            require(set(a)==set(b),f"{name}: table schema mismatch")
            df=pd.concat([a,b[a.columns]],ignore_index=True)
            df.to_parquet(tmp/(name+".parquet"),index=False)
        del od,nd,df
        common=dict(schema=1,data_root=str(out),processed_only=True,runs=runs,
                    sources=[str(old),str(new)])
        merged={}
        for stage,(_,params) in STAGES.items():
            a,ar,b,br=md[stage]
            (tmp/stage).mkdir()
            copy_stage(old,stage,ar,tmp);copy_stage(new,stage,br,tmp)
            m=dict(**common,**{p:a[p] for p in params},outputs=[r for k,r in sorted({**ar,**br}.items())])
            # Rebind dependencies to the combined data, including nested manifests.
            if stage=="dynamic_space":
                m.update(geometry=str(out/"local_geometry"),geometry_config=merged["local_geometry"])
            if stage=="selection_mechanisms":
                m["selection_root"]=str(out/"dynamic_selection")
            if stage=="propagation_events":
                m.update(source=str(out/"active_propagation"),source_manifest=merged["active_propagation"],
                         selected=merged["active_propagation"]["outputs"])
            write(tmp/stage/"_SUCCESS.json",m);merged[stage]=m
            print("PASS",stage,len(m["outputs"]),flush=True)
        se=merged["selection_mechanisms"]["outputs"]
        counts={name:sum(int(r["n_"+name]) for r in se) for name in ("removals","windows","episodes")}
        require(counts["windows"]==sum(r["n_landmarks"] for r in merged["dynamic_selection"]["outputs"]),"Selection windows mismatch")
        require(counts["removals"]>0 and counts["episodes"]>0,"Missing selection events")
        m=dict(**common,n_runs=70,N=1000,dt=.01,start_step=200000,end_step=210000,
               cohort_counts={"pilot":24,"expanded":46},selection_counts=counts)
        write(tmp/"_SUCCESS.json",m)
        tmp.rename(out)
        print("SUCCESS",out,counts,flush=True)
    except BaseException:
        print("Partial output (original files unchanged):",tmp,flush=True)
        raise

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old",type=Path,default=ROOT/"processed/job_449903")
    p.add_argument("--new",type=Path,default=ROOT/"processed/recruitment_expanded_job_450653")
    p.add_argument("--output",type=Path,default=ROOT/"processed/combined_449903_450653")
    a=p.parse_args();merge(a.old,a.new,a.output)

if __name__=="__main__":main()
