#!/usr/bin/env python3
"""Regenerate paper/data/*.dat and print the statistics quoted in main.tex from the
fine-tuning bundle work directory (training log, answers, judge verdicts). Paths below
are the Sophia locations of the first run."""
import json, re, collections, random, math, statistics, sys
W="/lus/grand/projects/MOAB_App/vijaysm/ft-bundle-2026-11-19/ft-bundle-2026-11-19/work"
B=W+"/.."
D="/lus/grand/projects/MOAB_App/vijaysm/E3SM-RAG-integrate/paper/data"
log=open(W+"/train.log").read().replace("\r","\n")
tr=[eval(m) for m in re.findall(r"\{'loss'[^}]*\}", log)]
ev=[eval(m) for m in re.findall(r"\{'eval_loss'[^}]*\}", log)]
with open(D+"/train_loss.dat","w") as f:
    f.write("step epoch loss acc lr\n")
    for i,r in enumerate(tr):
        f.write(f"{(i+1)*10} {float(r['epoch']):.4f} {float(r['loss']):.5f} {float(r['mean_token_accuracy']):.4f} {float(r['learning_rate']):.3e}\n")
with open(D+"/eval_loss.dat","w") as f:
    f.write("epoch loss acc\n")
    for r in ev: f.write(f"{float(r['epoch']):.4f} {float(r['eval_loss']):.5f} {float(r['eval_mean_token_accuracy']):.4f}\n")
print("train points",len(tr),"first loss",tr[0]['loss'],"eval",[(r['epoch'],r['eval_loss']) for r in ev])
S={"CORRECT":2,"PARTIAL":1,"WRONG":0}
sets={"g3base":"judge-baseline-by-gpt-oss-120b.jsonl","base":"judge-local-base-by-gpt-oss-120b.jsonl",
      "ft":"judge-local-ft-by-gpt-oss-120b.jsonl","hosted":"judge-alcf-google_gemma-4-E4B-it-by-gpt-oss-120b.jsonl"}
J={k:{json.loads(l)["id"]:json.loads(l) for l in open(W+"/"+v)} for k,v in sets.items()}
ids=sorted(J["base"])
rng=random.Random(0)
for k in sets:
    sc=[S[J[k][i]["verdict"]] for i in ids]; acc=[s==2 for s in sc]
    boots=sorted(sum(rng.choice(acc) for _ in ids)/len(ids) for _ in range(10000))
    print(k, collections.Counter(J[k][i]["verdict"] for i in ids), "acc %.3f CI [%.3f, %.3f]"%(sum(acc)/43,boots[250],boots[9750]), "mean score %.3f"%(sum(sc)/43/2))
# paired base vs ft
d=[S[J["ft"][i]["verdict"]]-S[J["base"][i]["verdict"]] for i in ids]
better=sum(x>0 for x in d); worse=sum(x<0 for x in d); n=better+worse
p=sum(math.comb(n,k) for k in range(0,min(better,worse)+1))*2/2**n
print("ft vs base better",better,"worse",worse,"sign test p=%.3f"%min(1,p))
diffs=[]
for _ in range(10000):
    s=[rng.choice(d) for _ in ids]; diffs.append(sum(s)/43/2)
diffs.sort(); print("paired score diff %.3f CI [%.3f, %.3f]"%(sum(d)/43/2,diffs[250],diffs[9750]))
with open(D+"/verdicts.dat","w") as f:
    f.write("id paper "+" ".join(sets)+"\n")
    import yaml
    Q={q["id"]:q for q in yaml.safe_load(open(B+"/repo/eval/teacher_heldout.yaml"))}
    for i in ids: f.write(f"{i} {Q[i]['expect_paths'][0]} "+" ".join(str(S[J[k][i]['verdict']]) for k in sets)+"\n")
# per paper
pp=collections.defaultdict(lambda: collections.Counter())
for i in ids:
    for k in sets: pp[Q[i]['expect_paths'][0]][k]+= (J[k][i]["verdict"]=="CORRECT")
cnt=collections.Counter(Q[i]['expect_paths'][0] for i in ids)
for p_,c in pp.items(): print("paper",p_,cnt[p_],dict(c))
# answers stats
A={"g3base":B+"/baseline/gemma3-4b-ollama_teacher_answers.jsonl","base":W+"/answers-local-base.jsonl","ft":W+"/answers-local-ft.jsonl","hosted":W+"/answers-alcf-google_gemma-4-E4B-it.jsonl"}
for k,v in A.items():
    rs=[json.loads(l) for l in open(v)]
    L=[len(r["answer"].split()) for r in rs]
    ref=sum(bool(re.search(r"(do not|does not|don't) (have|contain|provide)|not (mentioned|specified|available)",r["answer"][:300],re.I)) for r in rs)
    print(k,"words median",statistics.median(L),"mean %.1f"%statistics.mean(L),"refusal-like",ref, "cites",sum(bool(r.get("cites")) for r in rs), "gold",sum(r.get("gold") is True for r in rs))
    with open(D+f"/len_{k}.dat","w") as f:
        f.write("words\n"+"\n".join(map(str,L))+"\n")
# wrong reasons category for ft and base
for k in ("base","ft","hosted","g3base"):
    num=sum(bool(re.search(r"\d",J[k][i]["reason"])) and J[k][i]["verdict"]=="WRONG" for i in ids)
    print(k,"wrong with numeric reason",num,"of",sum(J[k][i]["verdict"]=="WRONG" for i in ids))
