"""Checks for the four prespecified paired tests and retrospective baseline contrasts."""
import csv
from pathlib import Path
import json
import math
from collections import defaultdict
import numpy as np
from scipy.stats import t

if __package__:
    from . import materials
else:
    import materials


def trial_rows(models):
    for model in ("2b","9b"):
        for r in models[model]:
            b=r["baseline"]
            pos,neg=r["edits"]["prediction"]
            random=r["edits"]["r0"][0]
            yield dict(model=model,gid=r["gid"],rid=r["rid"],mapping="AB"[r["m"]],y=r["y"],gold=r["expected"],
                       before=b["code"],positive=pos[4],negative=neg[4],
                       hp_zero=b["hp_margin"],hp_pos=pos[0],hp_neg=neg[0],
                       raw_zero=b["raw_margin"],raw_pos=pos[1],raw_neg=neg[1],
                       random_positive=random[4],hp_r0=random[0],raw_r0=random[1])


def changed(rows):
    for r in rows:
        if r["model"]!="2b" or r["before"]==r["positive"]:
            continue
        b,a=float(r["raw_zero"]),float(r["raw_pos"])
        rec={k:r[k] for k in ("gid","rid","mapping","gold","before","positive","raw_zero","raw_pos")}
        rec.update(tie_before=int(b==0),tie_after=int(a==0),strict_sign_crossing=int(b*a<0),
                   repair=int(r["before"]!=r["gold"]==r["positive"]),
                   loss=int(r["positive"]!=r["gold"]==r["before"]))
        yield rec


def probabilities(read, ci):
    keys={}
    for row in read("gemma_sources.csv"):
        key=(row["model"],row["mapping"],int(row["gid"]))
        assert key not in keys
        keys[key]=row
    results=[]
    for mapping in "AB":
        for name in ("hp_Sminus","hp_D"):
            x=np.array([float(keys["9b",mapping,i][name])-float(keys["2b",mapping,i][name]) for i in range(246)])
            st=ci(x,4)
            se=x.std(ddof=1)/np.sqrt(x.size)
            p=float(2*t.sf(abs(x.mean())/se,x.size-1)) if se else float(x.mean()==0)
            results.append(dict(mapping=mapping,metric=name,**st,p=p))
    running=0.
    for j,u in enumerate(sorted(results,key=lambda z:z["p"])):
        running=max(running,min(1.,(4-j)*u["p"]))
        u["holm"]=running
    return results


def analyze(base,read,ci):
    _,labels=materials.verify(base)
    data=read("gemma_trials.csv")
    assert len(data)==7872
    # The stored margins are A minus B. Orient toward the correct code only for this tally.
    nine=[r for r in data if r["model"]=="9b"]
    assert len(nine)==3936 and all(r["before"] in ("A","B") and
        r["before"]==r["positive"]==r["negative"] for r in nine)
    errors=[r for r in nine if r["gold"]!=r["before"]]
    delta=np.array([(float(r["raw_pos"])-float(r["raw_zero"])) *
                    (1 if r["gold"]=="A" else -1) for r in errors])
    size=np.array([abs(float(r["raw_zero"])) for r in errors])
    tally=(len(errors),int(sum(delta>0)),int(sum(delta==0)),int(sum(delta<0)),int(sum(abs(delta)<size)))
    assert tally==(295,28,128,139,292),tally
    print("9B initial errors / toward / unchanged / away / displacement below initial distance:",tally)
    assert [{k:str(v) for k,v in r.items()} for r in changed(data)]==read("tie_transitions.csv")
    by_id={(r["model"],r["mapping"],int(r["gid"])):r for r in read("gemma_sources.csv")}
    trace=[json.loads(s) for s in (base/"continuations.jsonl").read_text(encoding="utf8").splitlines()]
    for i,r in enumerate(trace):
        assert all(r[k]==labels[i][k] for k in ("gid","rid","m","y"))
    cells=defaultdict(list)
    offsets=[]
    for i,r in enumerate(data):
        idx=i%3936
        assert r["model"]==("2b","9b")[i//3936]
        assert int(r["rid"])==idx and int(r["gid"])==idx//16
        m,y=labels[idx]["m"],labels[idx]["y"]
        assert r["mapping"]=="AB"[m] and int(r["y"])==y and r["gold"]=="AB"[m if y else 1-m]
        cells[r["model"],r["mapping"],int(r["gid"])].append(r)
    assert set(cells)==set(by_id)
    for key,rows in cells.items():
        model,m,gid=key
        src=by_id[key]
        assert len(rows)==8
        for arm,column in (("positive","pred_pos"),("negative","pred_neg"),("random_positive","r0_pos")):
            gains=sum(r["before"]!=r["gold"]==r[arm] for r in rows)
            losses=sum(r[arm]!=r["gold"]==r["before"] for r in rows)
            assert gains==int(src[column+"_fix"]) and losses==int(src[column+"_loss"])
            assert sum(r["before"]==r["gold"] for r in rows)==int(src[column+"_initial"])
            assert sum(r[arm]==r["gold"] for r in rows)==int(src[column+"_final"])
        for proj in ("hp","raw"):
            for label,name in (("1","Splus"),("0","Sminus")):
                g=[r for r in rows if r["y"]==label]
                assert len(g)==4
                margins=(1 if m=="A" else -1)*np.array([[float(r[proj+"_"+k]) for k in ("zero","pos","neg")] for r in g])
                assert np.isfinite(margins).all()
                plus,minus=(margins[:,1:]-margins[:,:1]).mean(axis=0)
                sym=(plus-minus)/2
                assert abs(sym-float(src[proj+"_"+name]))<1.e-11
                offsets.append(dict(model=model,mapping=m,gid=gid,projection=proj,stratum=name,
                                    pos_vs_base=float(plus),neg_vs_base=float(minus),half_difference=float(sym)))
    means=[]
    for model in ("2b","9b"):
        for m in "AB":
            for proj in ("hp","raw"):
                for stratum in ("Splus","Sminus"):
                    g=[r for r in offsets if (r["model"],r["mapping"],r["projection"],r["stratum"])==(model,m,proj,stratum)]
                    assert [r["gid"] for r in g]==list(range(246))
                    for contrast in ("pos_vs_base","neg_vs_base"):
                        means.append(dict(model=model,mapping=m,projection=proj,stratum=stratum,
                                          contrast=contrast,**ci([r[contrast] for r in g])))
    return probabilities(read,ci),means,offsets


def compare_sheet(path,results):
    with Path(path).open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len(results),path
    for r,tgt in zip(rows,results):
        assert set(r)==set(tgt)
        for k,v in tgt.items():
            if isinstance(v,float):
                assert math.isclose(float(r[k]),v,rel_tol=1.e-7,abs_tol=0 if k in ("p","holm") else 1.e-12),(k,r[k],v)
            else:
                assert str(v)==r[k]
