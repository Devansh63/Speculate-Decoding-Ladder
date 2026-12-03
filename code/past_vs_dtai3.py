"""Earlier jobs (A40, A100, dtai2 on GH200) set against dtai3.

Run from the repo root:  python3 code/past_vs_dtai3.py

Prints five tables:
  1. inventory of results/a40, a40_c10, a100, gh200 (dtai2);
  2. raw format (dtai2) against chat format (dtai3) on the same prompts:
     decode speedup on prompts where the arm wrote the off arm's tokens,
     end-to-end (prefill + decode) speedup, the share of prompts each of
     off / n-gram k 5 / DFlash k 7 was fastest on, answer length and the
     prefill share of the off run;
  3. QA at batch 1, whole-run speedup by GPU and format;
  4. load: whole-run speedup by concurrency, both formats;
  5. Sahil's repeats of the dtai2 task pieces against Devansh's runs.

Raw and chat rows are compared here, never pooled (HANDOFF decision of
25 Nov). Results: notes/2026-12-02-dtai3-complete.md section 5.
"""
import collections
import glob
import gzip
import json
import os
import re

import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RES = os.path.join(REPO, 'results')
pd.set_option('display.width', 250)


def arm_of(rung, k):
    return 'off' if rung == 'off' else f"{rung[0]}{k}"


def load_json(path):
    return json.load(gzip.open(path) if path.endswith('.gz') else open(path))


def rows_of(d):
    out = []
    for f in glob.glob(os.path.join(RES, d, '**', 'results.jsonl'), recursive=True):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                r['_file'] = os.path.relpath(f, RES)
                out.append(r)
    return out


def conc_of(r):
    if r.get('max_num_seqs'):
        return int(r['max_num_seqs'])
    m = re.search(r'_c(\d+)', r['run_id'])
    return int(m.group(1)) if m else None


def perreq_path(r):
    base = os.path.join(RES, os.path.dirname(r['_file']), r['perreq'])
    for p in (base, base + '.gz'):
        if os.path.exists(p):
            return p
    return None


R = {d: rows_of(d) for d in ['a40', 'a40_c10', 'a100', 'gh200']}

# 1. inventory
recs = []
for d, rs in R.items():
    for r in rs:
        e = r.get('env', {})
        ds = re.sub(r'(_(2K|8K|16K|32K))?\.jsonl$', '', os.path.basename(r.get('dataset') or ''))
        recs.append(dict(set=d, file=r['_file'], job=e.get('slurm_job'), gpu=(e.get('gpu') or '').replace('NVIDIA ', ''),
                         vllm=e.get('vllm'), time=e.get('time'), bucket=r['bucket'], conc=conc_of(r), wl=ds,
                         prompt_style=r.get('prompt_style'), arm=arm_of(r['rung'], r['k']), n=r['limit'],
                         maxtok=r['max_tokens'], gen=r['gen_tokens'], el=r['elapsed_s']))
df = pd.DataFrame(recs)
df['tps'] = df.gen / df.el
print('== 1. Earlier result sets')
print(df.groupby('set').agg(rows=('job', 'size'), jobs=('job', 'nunique'), first=('time', 'min'), last=('time', 'max'),
                            gpu=('gpu', lambda s: ', '.join(sorted(set(s)))),
                            vllm=('vllm', lambda s: ', '.join(sorted(set(map(str, s)))))).to_string())


# 2. raw vs chat on identical prompts
def per_prompt_table(rows):
    P = pd.DataFrame(rows)
    return P.groupby(['wl', 'bucket', 'arm', 'id']).agg(dec=('dec', 'mean'), pre=('pre', 'mean'), ntok=('ntok', 'first'),
                                                         tok=('tok', 'first')).reset_index()


FAM2 = {'gh200v2_ksweep': 'qa', 'gh200v2_tcode': 'code', 'gh200v2_tsumm': 'summ', 'gh200v2_tfewshot': 'fewshot',
        'gh200v2_tmdqa': 'mdqa'}
raw = []
for r in R['gh200']:
    fam = re.sub(r'_(2K|8K|32K)(_.*)?$', '', r['_file'].split('/')[1])
    if fam not in FAM2 or r.get('max_num_seqs') != 1 or r['max_tokens'] != 256:
        continue
    p = perreq_path(r)
    if not p:
        continue
    for x in load_json(p):
        t = x['timing']
        raw.append(dict(wl=FAM2[fam], bucket=r['bucket'], arm=arm_of(r['rung'], r['k']), id=x['id'], ntok=x['gen_tokens'],
                        dec=t['decode_s'], pre=t['prefill_s'], tok=tuple(x['token_ids'])))
chat = []
for d in glob.glob(os.path.join(RES, 'gh200r', 'gh200r_*')):
    if not os.path.isdir(d) or 'psmoke' in d:
        continue
    head, cell, _ = os.path.basename(d)[len('gh200r_'):].rsplit('_', 2)
    if not cell.startswith('t') or 'T' in cell:
        continue
    wl, b = head.rsplit('_', 1)
    if wl not in ('qa', 'code', 'summ', 'fewshot', 'mdqa'):
        continue
    for line in open(os.path.join(d, 'results.jsonl')):
        r = json.loads(line)
        if r.get('max_num_seqs') != 1:
            continue
        for x in load_json(os.path.join(d, r['perreq']) + '.gz'):
            t = x['timing']
            chat.append(dict(wl=wl, bucket=b, arm=arm_of(r['rung'], r['k']), id=x['id'], ntok=x['gen_tokens'],
                             dec=t['decode_s'], pre=t['prefill_s'], tok=tuple(x['token_ids'])))
A = {'raw': per_prompt_table(raw), 'chat': per_prompt_table(chat)}


def cell(Af, wl, b):
    sub = Af[(Af.wl == wl) & (Af.bucket == b)]
    off = sub[sub.arm == 'off'].set_index('id')
    tab = {a: sub[sub.arm == a].set_index('id') for a in ('n5', 'd7')}
    out = dict(prompts=len(off), ans=round(off.ntok.mean()),
               prefill=round(100 * off.pre.sum() / (off.pre.sum() + off.dec.sum())))
    for a, t in tab.items():
        ids = [i for i in off.index if i in t.index and t.tok[i] == off.tok[i]]
        out[a] = round(off.dec[ids].sum() / t.dec[ids].sum(), 2)
        out[a + '_e2e'] = round((off.dec[ids] + off.pre[ids]).sum() / (t.dec[ids] + t.pre[ids]).sum(), 2)
    wins = []
    for i in off.index:
        if all(i in t.index and t.tok[i] == off.tok[i] for t in tab.values()):
            tt = {'off': off.dec[i], **{a: t.dec[i] for a, t in tab.items()}}
            wins.append(min(tt, key=tt.get))
    c = collections.Counter(wins)
    for a in ('n5', 'd7', 'off'):
        out['win_' + a] = round(100 * c[a] / len(wins))
    return out


rows = []
for wl, b in [('qa', '2K'), ('qa', '8K'), ('qa', '32K'), ('code', '2K'), ('code', '8K'), ('summ', '2K'), ('summ', '8K'),
              ('fewshot', '2K'), ('fewshot', '8K'), ('mdqa', '2K'), ('mdqa', '8K')]:
    for fmt in ('raw', 'chat'):
        rows.append(dict(wl=wl, bucket=b, fmt=fmt, **cell(A[fmt], wl, b)))
print('\n== 2. Raw (dtai2) against chat (dtai3), same prompts, batch 1')
print(pd.DataFrame(rows).to_string(index=False))

# 3. QA at batch 1 by GPU and format, whole-run throughput ratio within a job
E = df[(df.wl == 'longbench_v2') & (df.prompt_style.isna() | (df.prompt_style == 'qa')) & (df.maxtok == 256)].copy()
E['piece'] = E.file.map(lambda f: f.split('/')[1] if f.count('/') > 1 else f.split('/')[0])
W = []
for (s, job, piece, b, c), grp in E.groupby(['set', 'job', 'piece', 'bucket', 'conc'], dropna=False):
    off = grp[grp.arm == 'off']
    if off.empty:
        continue
    o = off.gen.sum() / off.el.sum()
    for _, x in grp[grp.arm != 'off'].iterrows():
        W.append(dict(set=s, gpu=x.gpu, piece=piece, bucket=b, conc=c, arm=x.arm, sp=x.tps / o))
W = pd.DataFrame(W)
W.loc[W.set == 'gh200', 'set'] = 'dtai2 raw'
W = W[~((W.set == 'dtai2 raw') & W.piece.str.contains('loopA|acc|nsys|prefill|nopc|k0', regex=True))]

R3 = []
for f in glob.glob(os.path.join(RES, 'gh200r', 'gh200r_*', 'results.jsonl')):
    piece = os.path.basename(os.path.dirname(f))
    if 'psmoke' in piece:
        continue
    head, cell_name, _ = piece[len('gh200r_'):].rsplit('_', 2)
    wl, b = head.rsplit('_', 1)
    for line in open(f):
        r = json.loads(line)
        R3.append(dict(wl=wl, bucket=b, cell=cell_name, conc=r.get('max_num_seqs'), arm=arm_of(r['rung'], r['k']),
                       gen=r['gen_tokens'], el=r['elapsed_s']))
R3 = pd.DataFrame(R3)
R3 = R3[~R3.cell.str.contains('T')]
L3 = []
for keep in (R3.cell.str.startswith('c'), R3.cell.str.match(r'^t[0-9n]*$') & (R3.conc == 1)):
    for (wl, b, c), grp in R3[keep].groupby(['wl', 'bucket', 'conc']):
        off = grp[grp.arm == 'off']
        if off.empty:
            continue
        o = off.gen.sum() / off.el.sum()
        for a, ga in grp[grp.arm != 'off'].groupby('arm'):
            L3.append(dict(set='dtai3 chat', gpu='GH200 120GB', wl=wl, bucket=b, conc=int(c), arm=a,
                           sp=(ga.gen.sum() / ga.el.sum()) / o))
L3 = pd.DataFrame(L3)
print('\n== 3. QA at batch 1, whole-run speedup (n-gram k 5, DFlash k 7)')
hw = W[(W.conc == 1) & W.arm.isin(['n5', 'd7'])].groupby(['gpu', 'set', 'bucket', 'arm']).sp.mean()
hw3 = L3[(L3.wl == 'qa') & (L3.conc == 1) & L3.arm.isin(['n5', 'd7'])].set_index(['gpu', 'set', 'bucket', 'arm']).sp
print(pd.concat([hw, hw3]).unstack('arm').round(2).to_string())

print('\n== 4. Load, whole-run speedup by concurrency')
LW = W[W.set.isin(['a40', 'dtai2 raw'])].assign(wl='qa')
LW.loc[LW.set == 'a40', 'set'] = 'A40 raw'
lt = pd.concat([LW, L3])
lt = lt[lt.conc.notna() & lt.arm.isin(['n5', 'd4', 'd7', 'd15'])]
lt['conc'] = lt.conc.astype(int)
print(lt.groupby(['set', 'wl', 'bucket', 'arm', 'conc']).sp.mean().unstack('conc').round(2).to_string())

# 5. Sahil's repeats (pieces named ...rep) against Devansh's runs of the same pieces
print("\n== 5. dtai2 task pieces run twice: speedup and share of outputs equal to the off arm's")
rep = []
for r in R['gh200']:
    fam = r['_file'].split('/')[1]
    if not re.match(r'gh200v2_t(summ|mdqa)', fam):
        continue
    rep.append(dict(piece=fam, job=r['env']['slurm_job'], who='Sahil' if fam.endswith('rep') else 'Devansh',
                    arm=arm_of(r['rung'], r['k']), bucket=r['bucket'], tps=r['gen_tokens'] / r['elapsed_s'],
                    perreq=perreq_path(r)))
rep = pd.DataFrame(rep)
out = []
for (piece, job), grp in rep.groupby(['piece', 'job']):
    o = grp[grp.arm == 'off'].iloc[0]
    offq = {x['id']: x['token_ids'] for x in load_json(o.perreq)}
    for _, x in grp[grp.arm != 'off'].iterrows():
        q = {y['id']: y['token_ids'] for y in load_json(x.perreq)}
        same = sum(q[i] == offq[i] for i in q if i in offq) / len(q)
        out.append(dict(task=re.sub(r'^gh200v2_t|_.*$', '', piece), bucket=x.bucket, who=x.who, arm=x.arm,
                        speedup=round(x.tps / o.tps, 3), same_as_off=round(same, 2)))
print(pd.DataFrame(out).pivot_table(index=['task', 'bucket', 'arm'], columns='who',
                                    values=['speedup', 'same_as_off']).to_string())
