"""First look at the dtai3 data (30 Nov 2026): is it useful for a router?

Run from results/gh200r:  python3 ../../code/dtai3_first_look.py
Uses only the workload/length groups that have all five timing arms, the four
acceptance arms and the logprob cell, and only prompts where the lossless arms
(n-gram k 5, k 11, DFlash k 7) wrote exactly the off arm's tokens. DFlash k 15
is left out of the comparisons: it is not greedy-equivalent (LOG 28-29 Nov).
Test 1: which arm is fastest per prompt, and per RAG-quote instruction.
Test 2: decode time with the arm picked per 32-token window vs per prompt
        (switching cost ignored).
Test 3: Spearman correlation of next-step acceptance with the target's
        confidence over the last 8 tokens, and with the previous step.
Test 4: per-prompt oracle against each workload's best single arm.
"""
import json,glob,os,gzip,collections,statistics as st,math
def arm_of(r): return 'off' if r['rung']=='off' else f"{r['rung'][0]}{r['k']}"
G=collections.defaultdict(lambda: {'t':{}, 'a':{}, 'l':{}})
for d in glob.glob('gh200r_*'):
    if not os.path.isdir(d) or 'psmoke' in d: continue
    head,cell,piece=d[len('gh200r_'):].rsplit('_',2)
    kind=cell[0] if cell[0] in 'tal' else None
    if kind is None or 'T' in cell: continue
    for l in open(f'{d}/results.jsonl'):
        r=json.loads(l); f=os.path.join(d,r['perreq'])+'.gz'
        G[head][kind].setdefault(arm_of(r),{}).update({q['id']:q for q in json.load(gzip.open(f))})
LOSSLESS=['n5','n11','d7']
complete=[h for h,g in G.items() if set(['off']+LOSSLESS+['d15'])<=set(g['t']) and set(LOSSLESS)<=set(g['a']) and 'off' in g['l']]
print("groups:", len(complete))

# ---- Test 1: per-prompt winner, and whether the instruction moves it (ragquote variants)
def tpt(q):  # decode seconds per generated token
    return q['timing']['decode_s']/max(1,q['gen_tokens']-1)
win=collections.defaultdict(collections.Counter); win_by_variant=collections.defaultdict(collections.Counter)
for h in complete:
    T=G[h]['t']; ids=set(T['off'])
    for i in ids:
        if not all(i in T[a] for a in ['off']+LOSSLESS): continue
        if not all(T[a][i]['token_ids']==T['off'][i]['token_ids'] for a in LOSSLESS): continue
        best=min(['off']+LOSSLESS, key=lambda a: tpt(T[a][i]))
        fam='ngram' if best.startswith('n') else 'dflash' if best.startswith('d') else 'off'
        win[h.rsplit('_',1)[0]][fam]+=1
        if h.startswith('ragquote'): win_by_variant[i.rsplit(':',1)[-1]][fam]+=1
print("\nTEST 1  per-prompt winner (fastest lossless arm), share of prompts:")
for wl,c in sorted(win.items()):
    n=sum(c.values()); print(f"  {wl:22s} n={n:4d}  ngram {100*c['ngram']/n:3.0f}%  dflash {100*c['dflash']/n:3.0f}%  off {100*c['off']/n:3.0f}%")
print("  ragquote by instruction, same documents:")
for v,c in sorted(win_by_variant.items()):
    n=sum(c.values()); print(f"    {v:10s} n={n:3d}  ngram {100*c['ngram']/n:3.0f}%  dflash {100*c['dflash']/n:3.0f}%")

# ---- Test 2: headroom for switching drafter inside an answer
def steps(q):  # (start position, accepted) per step
    p=0; out=[]
    for a in q['spec_decode_metrics']['per_step_accepted']:
        out.append((p,a)); p+=a+1
    return out
W=32; agg=collections.defaultdict(lambda:[0.0,0.0,0.0,0.0])
for h in complete:
    T,A=G[h]['t'],G[h]['a']; wl=h.rsplit('_',1)[0]
    for i in set(A['n5'])&set(A['d7'])&set(A['n11']):
        if not all(i in T[a] for a in ['off']+LOSSLESS): continue
        if not all(T[a][i]['token_ids']==T['off'][i]['token_ids'] for a in LOSSLESS): continue
        n=T['off'][i]['gen_tokens']
        if n<2*W: continue
        tw={}
        for a in LOSSLESS:
            st_=steps(A[a][i]); ns=len(st_)
            if ns==0: break
            step_t=T[a][i]['timing']['decode_s']/ns          # seconds per step, this arm, this prompt
            per=collections.defaultdict(list)
            for p,acc in st_: per[p//W].append(acc+1)
            tw[a]=[step_t/(st.mean(per[w]) if per[w] else 1.0) for w in range(n//W)]   # s per token in window w
        if len(tw)<3: continue
        nwin=n//W
        whole={a:sum(tw[a]) for a in tw}
        agg[wl][0]+=min(whole.values())*W                          # best single arm for this prompt
        agg[wl][1]+=sum(min(tw[a][w] for a in tw) for w in range(nwin))*W   # best arm per 32-token window
        agg[wl][2]+=sum(T['off'][i]['timing']['decode_s'] for _ in [0])*nwin*W/n   # off
        agg[wl][3]+=1
print(f"\nTEST 2  decode time if the drafter is picked per prompt vs per {W}-token window (lossless arms; switching cost ignored):")
tp=tw_=0
for wl,(prm,win_,off,n) in sorted(agg.items()):
    if n<10: continue
    tp+=prm; tw_+=win_
    print(f"  {wl:22s} n={int(n):3d}  per-window is {100*(1-win_/prm):4.1f}% faster than the best per-prompt choice")
print(f"  all                    per-window {100*(1-tw_/tp):4.1f}% faster than per-prompt")

# ---- Test 3: does the target's recent confidence predict the next step's acceptance?
def spearman(x,y):
    def rk(v):
        o=sorted(range(len(v)),key=lambda i:v[i]); r=[0]*len(v)
        for j,i in enumerate(o): r[i]=j
        return r
    rx,ry=rk(x),rk(y); mx,my=st.mean(rx),st.mean(ry)
    num=sum((a-mx)*(b-my) for a,b in zip(rx,ry)); den=math.sqrt(sum((a-mx)**2 for a in rx)*sum((b-my)**2 for b in ry))
    return num/den if den else 0
print("\nTEST 3  Spearman correlation with the accepted length of the next step:")
for arm in ['d7','n5']:
    conf=[];prev=[];acc=[]
    for h in complete:
        A,L=G[h]['a'],G[h]['l']
        for i in set(A[arm])&set(L['off']):
            lp=L['off'][i]['logprobs']['chosen']
            if A[arm][i]['token_ids']!=L['off'][i]['token_ids']: continue
            s=steps(A[arm][i])
            for j in range(1,len(s)):
                p,a=s[j]
                if p<8 or p>=len(lp): continue
                window=[x for x in lp[p-8:p] if x is not None]
                if not window: continue
                conf.append(st.mean(math.exp(x) for x in window)); prev.append(s[j-1][1]); acc.append(a)
    import random; random.seed(0)
    idx=random.sample(range(len(acc)), min(40000,len(acc)))
    c=[conf[k] for k in idx]; pv=[prev[k] for k in idx]; ac=[acc[k] for k in idx]
    print(f"  {arm}: {len(acc):,} steps   confidence over the last 8 tokens {spearman(c,ac):+.2f}   previous step's acceptance {spearman(pv,ac):+.2f}")

print("\nTEST 4  total decode time: best single arm per workload, vs the fastest arm chosen per prompt (oracle):")
tot_fixed=tot_orc=tot_d7=0
for wl in sorted(set(h.rsplit('_',1)[0] for h in complete)):
    rows=[]
    for h in complete:
        if h.rsplit('_',1)[0]!=wl: continue
        T=G[h]['t']
        for i in T['off']:
            if all(i in T[a] for a in LOSSLESS) and all(T[a][i]['token_ids']==T['off'][i]['token_ids'] for a in LOSSLESS):
                rows.append({a:T[a][i]['timing']['decode_s'] for a in ['off']+LOSSLESS})
    if len(rows)<20: continue
    fixed={a:sum(r[a] for r in rows) for a in ['off']+LOSSLESS}; best=min(fixed,key=fixed.get)
    orc=sum(min(r.values()) for r in rows)
    tot_fixed+=fixed[best]; tot_orc+=orc; tot_d7+=fixed['d7']
    print(f"  {wl:22s} n={len(rows):4d}  best single {best:4s}   per-prompt oracle {100*(1-orc/fixed[best]):4.1f}% faster")
print(f"  all workloads: per-prompt oracle {100*(1-tot_orc/tot_fixed):.1f}% faster than each workload's best single arm, {100*(1-tot_orc/tot_d7):.1f}% faster than DFlash k7 everywhere")
