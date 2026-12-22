"""P0-C end-to-end equivariance + paired accuracy at native/K32/K256.
Runs frozen backbone, causal(tree) vs isolated(cand_tree) states,
scalar vs SetHead, matched orders; writes per-item raw outputs + paired CIs."""
import argparse, json, random, sys
from pathlib import Path
import torch
sys.path.insert(0,"/home/pding/scratch/p0c_isolated_set/code")
from model.evaluation import lmhead_readout as lh, position_bias as pb
from model.scripts import lmhead_pilot as lp
from model.src.set_head import SetHead
from model.src.isolated_scalar_head import ScalarHead

@torch.inference_mode()
def slot_states(reader, state, instr, texts, d2n, mask):
    layout = lh.layout_list_score(state, instr, texts, lh.stable_ids(len(texts)), d2n, mask)
    ids, spans = lp.tokenize_layout(reader, layout)
    roles=[s.role for s in layout.segments]
    lens=[e-b for b,e in spans]
    sees,start=pb.attention_spec(roles,lens,mask)
    total=len(ids); dev=reader.device
    m=torch.zeros(total,total,dtype=torch.bool,device=dev); pos=[0]*total
    for i,(b,e) in enumerate(spans):
        n=e-b; pos[b:e]=range(start[i],start[i]+n)
        m[b:e,b:e]=torch.tril(torch.ones(n,n,dtype=torch.bool,device=dev))
        for j in sees[i]:
            if j!=i:
                jb,je=spans[j]; m[b:e,jb:je]=True
    dtype=reader.model.dtype
    bias=torch.zeros(total,total,dtype=dtype,device=dev); bias.masked_fill_(~m,torch.finfo(dtype).min)
    tensor=torch.tensor([ids],device=dev); position=torch.tensor([pos],device=dev)
    h=reader.hidden(tensor,attention_mask=bias[None,None],position_ids=position)[0]
    return h[[spans[i][1]-1 for i in layout.slot_indices()]]

def load_head(path, device):
    ck=torch.load(path,map_location="cpu")
    h=SetHead(ck["hidden"]) if ck["head"]=="set" else ScalarHead(ck["hidden"])
    h.load_state_dict(ck["state_dict"]); h.to(device).eval(); return h

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--rows",required=True); ap.add_argument("--diagnostic-split",default="test")
    ap.add_argument("--scalar-causal",required=True); ap.add_argument("--set-causal",required=True)
    ap.add_argument("--scalar-isolated",required=True); ap.add_argument("--set-isolated",required=True)
    ap.add_argument("--model",default="Qwen/Qwen3-0.6B"); ap.add_argument("--device",default="cuda")
    ap.add_argument("--out",required=True); ap.add_argument("--limit",type=int,default=0)
    ap.add_argument("--ks",default="native,32,256")
    ap.add_argument("--distractors",default="random",choices=["random","hard"])
    a=ap.parse_args()
    rows=[json.loads(l) for l in open(a.rows)]
    diag=[r for r in rows if r.get("split")==a.diagnostic_split]
    if a.limit: diag=diag[:a.limit]
    reader=lp.Reader(a.model,a.device,None,"bfloat16")
    heads={n:load_head(p,a.device) for n,p in [("scalar_causal",a.scalar_causal),("set_causal",a.set_causal),("scalar_isolated",a.scalar_isolated),("set_isolated",a.set_isolated)]}
    rng=random.Random(0)
    pool=sorted({t for r in rows if r.get("split")=="train" for t in r["texts"] if t.strip()})
    results={}; raw={}
    for Kspec in a.ks.split(","):
        K=None if Kspec=="native" else int(Kspec)
        per={n:{"correct":0,"n":0,"pairs":0,"same":0,"logit_diffs":[]} for n in heads}
        items=[]
        for r in diag:
            texts=list(r["texts"]); gold=int(r["gold"])
            if K is not None and len(texts)<K:
                if a.distractors=="hard":
                    texts,gold=pb.build_hard_item(texts,gold,[x for x in pool if x not in texts],K,1)
                else:
                    extra=rng.sample([t for t in pool if t not in texts], K-len(texts))
                    texts=texts+extra
            k=len(texts)
            if K is not None and k>K: texts=texts[:K]; k=K
            orders={"canonical":list(range(k)),"reverse":list(reversed(range(k))),"random":rng.sample(range(k),k)}
            logits={}
            for order_name,d2n in orders.items():
                for mask,prefix in [("tree","causal"),("cand_tree","isolated")]:
                    st=slot_states(reader,r["state"],r["instr"],texts,d2n,mask)
                    valid=torch.ones(1,k,dtype=torch.bool,device=a.device)
                    x=st.unsqueeze(0).float()
                    for hn in ["scalar","set"]:
                        name=f"{hn}_{prefix}"
                        out=heads[name](x,valid)[0].cpu()
                        aligned=torch.empty_like(out); aligned[torch.tensor(d2n)]=out
                        logits[(order_name,name)]=aligned
            rec={"id":r["id"],"gold":gold,"K":k}
            for name in heads:
                base=logits[("canonical",name)]
                pred=int(base.argmax()); rec[name]=pred
                per[name]["correct"]+=int(pred==gold); per[name]["n"]+=1
                per[name]["nll"]=per[name].get("nll",0.0)+float(-torch.log_softmax(base,dim=-1)[gold])
                per[name]["brier"]=per[name].get("brier",0.0)+float(((torch.softmax(base,dim=-1)-torch.nn.functional.one_hot(torch.tensor(gold),k).float())**2).sum())
                per[name]["margin"]=per[name].get("margin",0.0)+float(base.topk(2).values[0]-base.topk(2).values[1])
                for on in ["reverse","random"]:
                    other=logits[(on,name)]
                    per[name]["pairs"]+=1
                    per[name]["same"]+=int(int(other.argmax())==int(base.argmax()))
                    per[name]["logit_diffs"].append(float((base-other).abs().max()))
            items.append(rec)
        raw[Kspec]=items
        for name,v in per.items():
            v["accuracy"]=v["correct"]/max(v["n"],1)
            v["top1_agreement"]=v["same"]/max(v["pairs"],1)
            v["max_logit_diff_mean"]=sum(v["logit_diffs"])/max(len(v["logit_diffs"]),1)
            v["nll"]=v["nll"]/max(v["n"],1); v["brier"]=v["brier"]/max(v["n"],1); v["margin"]=v["margin"]/max(v["n"],1)
            del v["logit_diffs"]
        # paired bootstrap on per-item canonical correctness and top1 agreement
        rng2=random.Random(0)
        names=list(per)
        for i in range(len(names)):
            for j in range(i+1,len(names)):
                an,bn=names[i],names[j]
                diffs=[int(it[an]==it["gold"])-int(it[bn]==it["gold"]) for it in items]
                n=len(diffs); obs=sum(diffs)/max(n,1); boots=[]
                for _ in range(2000):
                    boots.append(sum(diffs[rng2.randrange(n)] for _ in range(n))/max(n,1))
                boots.sort()
                per[f"paired_{an}_minus_{bn}"]={"delta":obs,"ci95":[boots[int(.025*len(boots))],boots[int(.975*len(boots))]],"n":n}
        results[Kspec]=per
    Path(a.out).write_text(json.dumps({"metrics":results,"per_item":raw},indent=2))
    print(json.dumps(results,indent=2))
if __name__=="__main__": main()
