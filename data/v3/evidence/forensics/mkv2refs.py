import json, sys
corpus, held, out = sys.argv[1:4]
H = set(json.load(open(held))["ids"])
a = open(f"{out}/v2_legacy_eval.jsonl", "x"); b = open(f"{out}/v2_heldout_rows.jsonl", "x"); na = nb = 0
for l in open(corpus, encoding="utf-8"):
    if not l.strip(): continue
    d = json.loads(l)
    if d.get("split") in ("test", "validation"): a.write(l if l.endswith("\n") else l + "\n"); na += 1
    if d["id"] in H: b.write(l if l.endswith("\n") else l + "\n"); nb += 1
print("legacy_eval rows", na, "heldout rows", nb)
