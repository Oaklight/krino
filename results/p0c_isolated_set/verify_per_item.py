"""Independent identity/order/gold/K checks + bootstrap recomputation."""
import json, random
from pathlib import Path
ROOT=Path(__file__).resolve().parent
rows={}
for l in open(ROOT/"rows_split4.jsonl"):
    r=json.loads(l); rows[r["id"]]=r
test_ids={k for k,v in rows.items() if v.get("split")=="test"}
arms=["scalar_causal","set_causal","scalar_isolated","set_isolated"]
for fn in ["full_equiv_eval.json","full_equiv_eval_s43.json"]:
    d=json.load(open(ROOT/fn))
    for K,items in d["per_item"].items():
        ids=[it["id"] for it in items]
        assert len(ids)==len(set(ids))==139
        assert set(ids)==test_ids
        for it in items:
            r=rows[it["id"]]
            assert it["gold"]==int(r["gold"])
            for a in arms: assert 0<=it[a]<it["K"]
            assert it["K"]==(len(r["texts"]) if K=="native" else int(K))
    # independent paired bootstrap for the two key contrasts
    rng=random.Random(0)
    out={}
    for K,items in d["per_item"].items():
        for an,bn in [("scalar_isolated","set_isolated"),("set_causal","set_isolated"),("scalar_causal","scalar_isolated")]:
            diffs=[int(it[an]==it["gold"])-int(it[bn]==it["gold"]) for it in items]
            n=len(diffs); obs=sum(diffs)/n; bs=[]
            for _ in range(2000):
                bs.append(sum(diffs[rng.randrange(n)] for _ in range(n))/n)
            bs.sort()
            out[f"{K}:{an}-minus-{bn}"]={"delta":obs,"ci95":[bs[int(.025*len(bs))],bs[int(.975*len(bs))]],"n":n}
    print(fn,"identity/order/gold/K PASS; independent bootstrap:")
    for k,v in out.items(): print(" ",k,v)
