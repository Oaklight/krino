# ruff: noqa: E402, E731, E741  (audit drivers: path bootstrap before imports; short loop names)
import json
import collections as C
import sys

led = {}
for l in open(sys.argv[1]):
    e = json.loads(l)
    led[e["old_id"]] = e
cnt = C.Counter()
ex = {}
for l in open(sys.argv[2]):
    r = json.loads(l)
    e = led[str(r["id"])]
    why = e["reason"] or ""
    if not why.startswith("invalid_label"):
        continue
    q = r["question"]
    lab = r.get("label")
    k = (
        why.split(":")[1],
        r["source"] if r["source"] != "synthetic" else "synthetic",
        r.get("provenance"),
        q.get("type"),
        type(lab).__name__,
        str(r.get("answerable")),
        str(r.get("label_kind")),
    )
    cnt[k] += 1
    ex.setdefault(
        k, (r["id"], str(lab)[:40], str(r.get("reason"))[:40], list(r.keys())[:14])
    )
tot = C.Counter()
for k, n in cnt.items():
    tot[k[0]] += n
print(dict(tot))
for k, n in cnt.most_common(40):
    print(n, k, ex[k][:3])
