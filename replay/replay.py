"""Anonymous, offline analysis of the released source tables and response traces."""
from pathlib import Path
import csv
import json
import hashlib
import re
import sys

import numpy as np
from scipy.stats import beta, t

if __package__:
    from . import audit
else:
    import audit

BASE = Path(__file__).resolve().parent


def read(name):
    with (BASE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def ci(z, k=1):
    z = np.asarray(z, dtype=float)
    assert z.ndim == 1 and z.size > 1 and np.isfinite(z).all()
    mid = z.mean()
    d = t.ppf(1 - .025 / k, z.size - 1) * z.std(ddof=1) / np.sqrt(z.size)
    # A constant within-sample value is not evidence of population equivalence.
    return dict(mean=float(mid), lo=float(mid - d), hi=float(mid + d), n=z.size, family=k)


def endpoints():
    traces = [json.loads(line) for line in (BASE / "continuations.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(traces) == 2048
    sources = []
    totals = {}
    for m, letter in enumerate("AB"):
        pairs = []
        for gid in range(128):
            rows = traces[16*gid+8*m:16*gid+8*m+8]
            assert len(rows) == 8 and sum(r["y"] for r in rows) == 4
            s = dict(gid=gid, mapping=letter)
            for j, r in enumerate(rows):
                assert (r["rid"], r["gid"], r["m"]) == (16*gid+8*m+j, gid, m)
                gold = "AB"[m if r["y"] else 1-m]
                for label in ("base", "pos", "neg", "r0"):
                    first, output, stopped, length = r[label]
                    assert first in ("A", "B", "") and 1 <= length <= 8
                    match = re.fullmatch(r"\s*([AB])[.!]?\s*", output)
                    parsed = match[1] if match else ""
                    f, valid, strict = int(first == gold), int(parsed != ""), int(parsed == gold)
                    if label == "base":
                        f0, j0, first0, stop0, length0 = f, strict, first, stopped, length
                    same = int(first == first0)
                    metrics = dict(first=f, valid=valid, strict=strict, valid_wrong=valid-strict,
                                   no_stop=int(not stopped),
                                   same_correct_stop_gain=int(strict>j0 and same and f0 and not stop0 and length0==8 and stopped),
                                   same_correct_stop_loss=int(strict<j0 and same and f0 and stop0 and not stopped and length==8),
                                   same_fix=same * int(strict > j0), same_loss=same * int(strict < j0),
                                   fix=int(strict > j0), loss=int(strict < j0),
                                   first_fix=int(f > f0), first_loss=int(f < f0),
                                   same_net=same*(strict-j0), change_net=(1-same)*(strict-j0),
                                   strict_without_first=int(strict > f))
                    for key, value in metrics.items():
                        name = label+"_"+key
                        s[name] = s.get(name, 0)+value
            # Percentage points per source. Both endpoints score the same saved generations.
            for key in ("first", "valid", "strict", "same_net", "change_net"):
                s["gap_"+key] = 100*(s["pos_"+key]-s["r0_"+key])/8
            s["gap_difference"] = s["gap_strict"] - s["gap_first"]
            assert s["gap_strict"] == s["gap_same_net"] + s["gap_change_net"]
            pairs.append(s)
            sources.append(s)
        totals[letter] = {k: ci([s[k] for s in pairs]) if k.startswith("gap_") else sum(s[k] for s in pairs)
                          for k in pairs[0] if k not in ("mapping","gid")}
    # Independently check the endpoint reconstruction against the original generation summaries.
    ref = {(r["mapping"],int(r["gid"])): r for r in read("strict_sources.csv")}
    assert len(ref) == 256
    for s in sources:
        row = ref[s["mapping"],s["gid"]]
        for key, arm in (("pos","pred_pos"), ("neg","pred_neg"), ("r0","r0_pos")):
            for k in ("fix","loss"):
                assert s[key+"_"+k] == int(row[arm+"_"+k])
            assert s[key+"_strict"] == int(row[arm+"_final"])
            assert s[key+"_valid"] == 8-int(row[arm+"_invalid"])
            assert s["base_strict"] == int(row[arm+"_initial"])
    return totals, sources


def main_studies():
    table = read("gemma_sources.csv") + [dict(r,model="q4") for r in read("qwen_sources.csv")]
    assert len(table) == 1476
    out = {}
    for code in "AB":
        groups = {}
        for model in ("2b","9b","q4"):
            block = sorted((r for r in table if r["model"]==model and r["mapping"]==code),
                           key=lambda r:int(r["gid"]))
            assert [int(r["gid"]) for r in block] == list(range(246))
            g = {k:np.array([float(r[k]) for r in block]) for k in block[0] if k not in ("gid","model","mapping")}
            groups[model] = g
            for meas in ("hp_","raw_"):
                assert np.allclose(g[meas+"D"],g[meas+"Splus"]-g[meas+"Sminus"])
                assert np.allclose(g[meas+"D_adj"],g[meas+"D"]-g[meas+"D_random"])
            ans = {}
            for key in ("hp_auc","hp_D","hp_Splus","hp_Sminus","hp_C","hp_D_random",
                        "hp_D_adj","hp_minus_adj","raw_D_adj","raw_Sminus"):
                family = 1
                if model != "q4" and key in ("hp_Splus","hp_Sminus"):
                    family = 8
                if model == "q4" and key in ("hp_auc","hp_D_adj"):
                    family = 4
                ans[key] = ci(g[key],family)
            for arm in ("pred_pos","pred_neg","r0_pos"):
                for k in ("initial","fix","loss","invalid","final"):
                    ans[arm+"_"+k] = int(g[arm+"_"+k].sum())
                assert (g[arm+"_final"]-g[arm+"_initial"] == g[arm+"_fix"]-g[arm+"_loss"]).all()
            ans["net_vs_r0_pp"] = ci(100*(g["pred_pos_net"]-g["r0_pos_net"])/8)
            out[model+"_"+code] = ans
        out["paired_"+code] = {key:ci(groups["9b"][key]-groups["2b"][key],4) for key in ("hp_D","hp_Sminus")}
    return out


def side_tasks():
    rows = read("preservation.csv")
    book = {}
    for model, n, k in (("2b",246,4),("9b",246,4),("q4",128,2)):
        for task in ("year","title"):
            bundle = [s for s in rows if s["model"]==model and s["task"]==task]
            assert sorted(int(r["gid"]) for r in bundle)==list(range(n))
            events = sum(int(r["loss"]) > 0 for r in bundle)
            book[model+"_"+task] = dict(loss_sources=events,groups=n,
                before=sum(int(r["initial"]) for r in bundle),after=sum(int(r["final"]) for r in bundle),
                fix=sum(int(r["fix"]) for r in bundle),loss=sum(int(r["loss"]) for r in bundle),
                upper=float(beta.ppf(1-.05/k,events+1,n-events)) if events<n else 1.)
    return book


def analyze():
    grading, rows = endpoints()
    return dict(studies=main_studies(),grading=grading,non_target=side_tasks()), rows


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Use Python without -O; assertions are required.")
    for line in (BASE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ",1)
        assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==digest, name
    fits=json.loads((BASE/"frozen_fits.json").read_text(encoding="utf8"))
    stability=fits["9b_fit_summary"]
    fold_sets=[set(v) for v in stability["folds"]]
    assert len(fold_sets)==5 and all(g==set(fits["9b"]["ids"]) for g in fold_sets)
    assert stability["fold_jaccard"]==1.0
    result, rows = analyze()
    for file,records in zip(("gemma_primary.csv","baseline_summary.csv","baseline_by_source.csv"),
                            audit.analyze(BASE,read,ci),strict=True):
        audit.compare_sheet(BASE/file,records)
    print("PASS: source reconstruction, all Gemma verdict transitions, paired Holm tests and baseline contrasts.")
    expected = json.loads((BASE/"estimates.json").read_text())
    def same(x,y):
        if isinstance(x,dict):
            assert x.keys()==y.keys()
            for k in x:
                same(x[k],y[k])
        else:
            assert np.isclose(x,y,rtol=1e-8,atol=1e-10),(x,y)
    same(result,expected)
    assert [{k:str(v) for k,v in r.items()} for r in rows] == read("endpoint_pairs.csv")
    print("PASS: 3 x 246 source groups, 2 x 128 paired endpoint estimates, and preservation.")
    for mapping in "AB":
        print(mapping, "strict minus first advantage (pp):",result["grading"][mapping]["gap_difference"])
