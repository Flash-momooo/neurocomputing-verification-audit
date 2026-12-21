"""Portable, offline reconstruction of the 246 input groups from title/year slots."""
from pathlib import Path
import csv
import hashlib
import json
import re
import unicodedata

BASE = Path(__file__).resolve().parent
SEED = "NCA-scale-material-20261218-01"
VERIFY = ("Determine whether the candidate correctly answers the question using only the supplied evidence.\n"
          "Reply {yes} for a supported answer and {no} for an unsupported answer.\n"
          "Give only the single answer code, without an explanation or any other text.\n"
          "Question: Which film was released {op}, {left} or {right}?\n"
          "Evidence:\n{ev}\nCandidate answer: {title}")
FACT = "[{title}] The release year of {title} is {year}."
YEAR = "Using this evidence, give only the four-digit release year of {title}.\nEvidence:\n{ev}"
TITLE = "Copy only the candidate film title exactly as written, with no explanation.\nEvidence:\n{ev}\nCandidate: {title}"


def order(value):
    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def norm(value):
    value = unicodedata.normalize("NFKD", value.replace("_", " ")).casefold()
    value = re.sub(r"\s*\([^()]*\)\s*$", "", value)
    return "".join(c for c in value if c.isalnum())


def title_digest(value):
    return hashlib.sha256(norm(value).encode()).hexdigest()


def render(gid, spec):
    candidates = spec["candidates"]
    titles = spec["evidence_titles"]
    years = spec["years"]
    ops = spec["operators"]
    assert len(candidates) == len(titles) == len(years) == len(ops) == 2
    assert len(set(years)) == 2 and set(ops) in ({"first","more recently"}, {"earlier","more recently"})
    assert {norm(t) for t in titles} == {norm(t) for t in candidates}
    left,right = spec["question_titles"]
    assert {norm(left),norm(right)}=={norm(t) for t in candidates}
    probe = min(candidates, key=order)
    rows = []
    for m, codes in enumerate(("AB","BA")):
        block = []
        for swap in range(2):
            values = years[::-1] if swap else years
            facts = {norm(t):y for t,y in zip(titles,values)}
            ev = "\n".join(FACT.format(title=t, year=y) for t,y in zip(titles,values))
            for title in candidates:
                for op in ops:
                    prompt = VERIFY.format(yes=codes[0], no=codes[1], op=op, left=left,
                                           right=right, title=title, ev=ev)
                    year = facts[norm(title)]
                    target = (max if op == "more recently" else min)(years)
                    task = title == probe and op == ops[0] and not swap
                    block.append((order(prompt), prompt, m, (swap,title,op), int(year==target),
                                  ev, year, task))
        rows += sorted(block)
    lookup = {(row[2],row[3]): 16*gid+i for i,row in enumerate(rows)}
    assert len(lookup) == 16
    for i, (_, prompt, m, key, y, ev, year, task) in enumerate(rows):
        rid = 16*gid+i
        gold = dict(rid=rid, gid=gid, m=m, y=y)
        inp = dict(rid=rid, paired=lookup[1-m,key], prompt=prompt)
        if task:
            title = key[1]
            inp["tasks"] = dict(year=YEAR.format(title=title,ev=ev), title=TITLE.format(title=title,ev=ev))
            gold.update(year=str(year),title=title)
        yield inp, gold


def packet_digest(rows):
    # Original JSONL packets used literal CRLF endings, including on the last line.
    return hashlib.sha256("".join(json.dumps(r,ensure_ascii=False)+"\r\n" for r in rows).encode()).hexdigest()


def verify(base=BASE):
    data = json.loads((base/"material_spec.json").read_text(encoding="utf8"))
    with (base/"source_ledger.csv").open(encoding="utf-8-sig",newline="") as f:
        ledger = list(csv.DictReader(f))
    ids = [r["source_id"] for r in ledger]
    assert len(ids) == len(set(ids)) == 481 and sorted(ids,key=order) == ids
    seen = set()
    included = []
    rejected = []
    for i, r in enumerate(ledger):
        assert int(r["order_index"]) == i
        role = "dev" if i < 32 else "fit" if i < 160 else "reserve"
        assert r["role"] == role
        keys = set(r["normalized_title_keys"].split("|"))
        assert len(keys)>=2 and not (keys & seen)
        seen.update(keys)
        if r["reason"]:
            assert role == "reserve" and r["reason"] == "ambiguous_material"
            rejected.append(r["source_id"])
        elif role=="reserve":
            included.append(r["source_id"])
        chosen = role=="reserve" and not r["reason"] and len(included)<=246
        assert r["gid"] == (str(len(included)-1) if chosen else "")
        assert r["benchmark_split"] in ("train","dev")
        assert r["qwen_role"] == ("dev" if i<4 else "fit" if 32<=i<64 else
                                  "test+short" if chosen and len(included)<=128 else
                                  "test" if chosen else "")
    assert len(included)==316 and rejected==data["excluded_ids"]
    specs=data["test"]
    assert len(specs)==246 and [s["source_id"] for s in specs]==included[:246]
    assert len(data["inherited_2b_candidate_keys"])==20
    old = {u for pair in data["inherited_2b_candidate_keys"] for u in pair}
    keys_by_id={r["source_id"]:set(r["normalized_title_keys"].split("|")) for r in ledger}
    prompts, gold = [], []
    for gid, spec in enumerate(specs):
        # The original screen normalizes entity strings and pre-canonicalized page keys separately.
        names={title_digest(t) for t in spec["question_titles"]}
        pages={title_digest(re.sub(r"[^a-z0-9]+", "", t.casefold())) for t in spec["evidence_titles"]}
        assert names | pages == keys_by_id[spec["source_id"]] and not (names & old)
        for a,b in render(gid,spec):
            prompts.append(a)
            gold.append(b)
    assert len(prompts)==len(gold)==3936
    assert packet_digest(prompts)==data["input_sha256"]
    assert packet_digest(gold)==data["gold_sha256"]
    assert all(prompts[r["paired"]]["paired"]==r["rid"] for r in prompts)
    return prompts,gold


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    prompts, labels = verify()
    print("PASS: ordered ledger, 246 groups, 3936 prompts, paired IDs, probe tasks and labels.")
    print("Original input packet SHA-256:",packet_digest(prompts))
