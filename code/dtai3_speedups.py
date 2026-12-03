"""dtai3 speedups by workload, context length and load (2 Dec 2026).

Run from results/gh200r:  python3 ../../code/dtai3_speedups.py
Batch 1: total decode time of the off arm over that of each lossless arm, on
the prompts where the arm wrote exactly the off arm's tokens (t cells, chat
format). Under load: generated tokens per second relative to the off arm at
the same concurrency (c cells; whole-cell throughput, includes prefill).
"""
import json, glob, os, gzip, collections

def arm_of(r): return 'off' if r['rung'] == 'off' else f"{r['rung'][0]}{r['k']}"

B1 = collections.defaultdict(lambda: collections.defaultdict(dict)); LOAD = collections.defaultdict(dict)
for d in glob.glob('gh200r_*'):
    if not os.path.isdir(d) or 'psmoke' in d: continue
    head, cell, piece = d[len('gh200r_'):].rsplit('_', 2)
    for l in open(f'{d}/results.jsonl'):
        r = json.loads(l)
        if cell.startswith('c'):
            LOAD[(head, r['max_num_seqs'])][arm_of(r)] = r['gen_tokens'] / r['elapsed_s']
        elif cell[0] == 't' and 'T' not in cell:
            f = os.path.join(d, r['perreq']) + '.gz'
            B1[head][arm_of(r)].update({q['id']: q for q in json.load(gzip.open(f))})
order = ['nat', '2K', '8K', '16K', '32K', 'mix']
key = lambda h: (h.rsplit('_', 1)[0], order.index(h.rsplit('_', 1)[1]))
print("batch 1, speedup over no speculation")
print(f"{'workload':14s} {'len':4s}  {'n-gram5':>7s} {'n-gram11':>8s} {'DFlash7':>7s}   winner")
for h in sorted(B1, key=key):
    A = B1[h]; wl, b = h.rsplit('_', 1)
    if not all(a in A for a in ['off', 'n5', 'n11', 'd7']): continue
    sp = {}
    for a in ['n5', 'n11', 'd7']:
        ids = [i for i in A['off'] if i in A[a] and A[a][i]['token_ids'] == A['off'][i]['token_ids']]
        sp[a] = sum(A['off'][i]['timing']['decode_s'] for i in ids) / sum(A[a][i]['timing']['decode_s'] for i in ids)
    print(f"{wl:14s} {b:4s}  {sp['n5']:7.2f} {sp['n11']:8.2f} {sp['d7']:7.2f}   {max(sp, key=sp.get)}")
print("\nunder load, throughput relative to no speculation")
print(f"{'workload':10s} {'len':4s} {'conc':>4s}  {'n-gram5':>7s} {'DFlash4':>7s} {'DFlash7':>7s}")
for (h, c) in sorted(LOAD, key=lambda x: (key(x[0]), x[1])):
    A = LOAD[(h, c)]
    if 'off' not in A: continue
    wl, b = h.rsplit('_', 1)
    print(f"{wl:10s} {b:4s} {c:4d}  " + " ".join(f"{A[a] / A['off']:7.2f}" if a in A else "      -" for a in ['n5', 'd4', 'd7']))
