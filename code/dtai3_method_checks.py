"""Method checks on the dtai3 t cells: padding, twins, Spec-Bench, thinking mode.

Run from results/gh200r:  python3 ../../code/dtai3_method_checks.py

Part 1: decode-time speedup over the off arm on prompts where the arm wrote
the off arm's exact tokens, plus mean answer length and the share of answers
that ended on their own. Part 2 (thinking cells only): tokens per second over
all prompts, matched or not, and how many prompts kept the off arm's text.
Results: notes/2026-12-02-dtai3-complete.md sections 3 and 4.
"""
import json, glob, os, gzip, collections


def arm_of(r):
    return 'off' if r['rung'] == 'off' else f"{r['rung'][0]}{r['k']}"


def load(thinking_only=False):
    B = collections.defaultdict(lambda: collections.defaultdict(dict))
    STOP = collections.defaultdict(lambda: [0, 0, 0])
    for d in glob.glob('gh200r_*'):
        if not os.path.isdir(d) or 'psmoke' in d:
            continue
        head, cell, piece = d[len('gh200r_'):].rsplit('_', 2)
        if not cell.startswith('t'):
            continue
        if thinking_only and 'T' not in cell:
            continue
        key = head if thinking_only else head + ('_T' if 'T' in cell else '')
        for l in open(f'{d}/results.jsonl'):
            r = json.loads(l)
            f = os.path.join(d, r['perreq']) + '.gz'
            B[key][arm_of(r)].update({q['id']: q for q in json.load(gzip.open(f))})
            STOP[key][0] += r['finished_stop']
            STOP[key][1] += r['limit']
            STOP[key][2] += r['gen_tokens']
    return B, STOP


def part1():
    B, STOP = load()
    keys = ['mdqa_8K', 'eq_mdqa_realpad_8K', 'eq_mdqa_llmpad_8K', 'eq_mdqa_repeatpad_8K',
            'fewshot_8K', 'eq_fewshot_realpad_8K', 'eq_fewshot_llmpad_8K', 'eq_fewshot_repeatpad_8K',
            'mdqa_2K', 'fewshot_2K', 'twins_real_nat', 'twins_ai_nat',
            'sb_mt_nat', 'sb_trans_nat', 'sb_summ_nat', 'sb_qa_nat', 'sb_math_nat', 'sb_rag_nat',
            'qa_2K', 'qa_2K_T', 'qa_8K', 'qa_8K_T']
    for key in keys:
        if key not in B:
            print(key, 'missing')
            continue
        A = B[key]
        off = A['off']
        out = {}
        for a in ['n5', 'n11', 'd7']:
            ids = [i for i in off if i in A.get(a, {}) and A[a][i]['token_ids'] == off[i]['token_ids']]
            if ids:
                out[a] = (sum(off[i]['timing']['decode_s'] for i in ids)
                          / sum(A[a][i]['timing']['decode_s'] for i in ids), len(ids))
        ln = STOP[key][2] / STOP[key][1]
        stop = STOP[key][0] / STOP[key][1]
        print(f"{key:24s} " + "  ".join(f"{a} {v[0]:.2f} (n={v[1]})" for a, v in out.items())
              + f"   answer {ln:.0f} tok, ended {100 * stop:.0f}%")


def part2():
    B, _ = load(thinking_only=True)
    for h, A in sorted(B.items()):
        off = A['off']
        line = f"{h:12s} prompts {len(off):3d} "
        for a in ['n5', 'n11', 'd7', 'd15']:
            if a not in A:
                continue
            ids = [i for i in off if i in A[a]]
            tps = lambda arm: (sum(len(arm[i]['token_ids']) for i in ids)
                               / sum(arm[i]['timing']['decode_s'] for i in ids))
            same = sum(A[a][i]['token_ids'] == off[i]['token_ids'] for i in ids)
            line += f" {a} {tps(A[a]) / tps(off):.2f} (same {same}/{len(ids)})"
        print(line)


if __name__ == '__main__':
    part1()
    print()
    part2()
