"""Cross-validated router headroom on the dtai3 batch-1 t cells.

Run from results/gh200r:  python3 ../../code/dtai3_router_cv.py

Uses prompts where n-gram k 5 and k 11 and DFlash k 7 all wrote the off
arm's exact tokens (2,658 prompts on 2 Dec). Five folds grouped by source
document. Two simple routers, each choosing the arm with the least total
decode time on the training folds: one keyed on (workload, length), one also
keyed on request type. Reported against always using DFlash k 7 and against
the per-prompt best (oracle). Results: notes/2026-12-02-dtai3-complete.md
section 4.
"""
import json,glob,os,gzip,collections,hashlib,re
def arm_of(r): return 'off' if r['rung']=='off' else f"{r['rung'][0]}{r['k']}"
B=collections.defaultdict(lambda: collections.defaultdict(dict))
for d in glob.glob('gh200r_*'):
    if not os.path.isdir(d) or 'psmoke' in d: continue
    head,cell,piece=d[len('gh200r_'):].rsplit('_',2)
    if not cell.startswith('t') or 'T' in cell: continue
    for l in open(f'{d}/results.jsonl'):
        r=json.loads(l); f=os.path.join(d,r['perreq'])+'.gz'
        B[head][arm_of(r)].update({q['id']:q for q in json.load(gzip.open(f))})
ARMS=['off','n5','n11','d7']
P=[]
for head,A in B.items():
    if not all(a in A for a in ARMS): continue
    wl,b=head.rsplit('_',1)
    for i,q in A['off'].items():
        if not all(i in A[a] for a in ARMS): continue
        if not all(A[a][i]['token_ids']==q['token_ids'] for a in ARMS[1:]): continue
        parts=i.split(':'); doc=parts[1] if len(parts)>1 else i
        typ=parts[-1] if len(parts)>2 and not re.fullmatch(r'[0-9a-f]{16,}',parts[-1]) and not parts[-1].isdigit() else '-'
        P.append(dict(wl=wl,b=b,typ=typ,doc=doc,t={a:A[a][i]['timing']['decode_s'] for a in ARMS}))
fold=lambda p: int(hashlib.md5(p['doc'].encode()).hexdigest(),16)%5
def run(keyf, subset):
    tot=0
    for k in range(5):
        tr=[p for p in subset if fold(p)!=k]; te=[p for p in subset if fold(p)==k]
        agg=collections.defaultdict(lambda: collections.Counter())
        for p in tr:
            for a in ARMS: agg[keyf(p)][a]+=p['t'][a]
        back=collections.defaultdict(lambda: collections.Counter())
        for p in tr:
            for a in ARMS: back[(p['wl'],p['b'])][a]+=p['t'][a]
        for p in te:
            c=agg.get(keyf(p)) or back.get((p['wl'],p['b']))
            a=min(c,key=c.get) if c else 'd7'
            tot+=p['t'][a]
    return tot
def report(subset, label):
    d7=sum(p['t']['d7'] for p in subset); orc=sum(min(p['t'].values()) for p in subset)
    r1=run(lambda p:(p['wl'],p['b']), subset); r2=run(lambda p:(p['wl'],p['b'],p['typ']), subset)
    gap=d7-orc
    f=lambda x: f"{100*(1-x/d7):5.1f}% faster, {100*(d7-x)/gap if gap>0 else 0:4.0f}% of oracle"
    print(f"{label:24s} n={len(subset):5d}  task+length: {f(r1)} | +request type: {f(r2)} | oracle {100*(1-orc/d7):5.1f}%")
report(P,'all workloads')
for wl in ['codeedit','codeedit_ai','synth','ragquote','agent','mdqa','code','qa','summ','chat']:
    report([p for p in P if p['wl']==wl], wl)
print("request types seen:", sorted(set((p['wl'],p['typ']) for p in P if p['typ']!='-')))
