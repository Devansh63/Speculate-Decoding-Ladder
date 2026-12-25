#!/usr/bin/env python3
"""Workloads for the dtai7 job set (24 Dec 2026): what moves acceptance, router
data on task families the router has never seen, and the step-cost grid.

Run once on a DeltaAI login node (no GPU), after `source deltaai_env.sh`:

    cd $LADDER_ROOT/repo/code
    "$LADDER_VENV/bin/python3" build_dtai7_workloads.py --check   # counts only
    "$LADDER_VENV/bin/python3" build_dtai7_workloads.py           # build

It downloads what it needs from Hugging Face on the login node (HotpotQA's
validation split, about 27 MB: the parquet file at a pinned revision when
pyarrow is installed, else the same rows through Hugging Face's dataset
viewer API, 75 requests; LongBench data.zip and
LongBench-v2 data.json, which build_router_workloads.py already cached under
$LADDER_ROOT/hf/datasets). A new file: build_router_workloads.py and
build_task_workloads.py are unchanged (RULES section 6); this one imports
their helpers so the shared rules (tokenizer, QA prompt, cutting) are one
piece of code.

Layout, as the router files: $LADDER_ROOT/data/dtai7/<workload>/<bucket>.jsonl
and $LADDER_ROOT/data/dtai7/manifest.json. Every file holds the measured
prompts first and two warm-up prompts last (harness v5c and v5d read the
warm-up from the two rows after --limit). Every row has _id, workload, task,
bucket, construction, source, target_tokens, prompt_tokens (the user content,
untemplated; the chat template adds about 10 to 20) and context (run with
PSTYLE=context).

Workloads
---------

lad_<instr>_<depth>   THE LENGTH LADDER, content held fixed. 52 HotpotQA
    questions (distractor setting, validation split). Each prompt holds the
    question's two gold paragraphs (from HotpotQA's supporting facts) and
    filler paragraphs, and the prompt is made exactly the bucket's length by
    how much filler it holds. Nothing else changes between lengths:
      - the same 52 questions, in the same order, in every file;
      - the gold paragraphs are byte for byte the same text everywhere
        (paragraphs are labelled by title, never by a number that would move);
      - the filler is one fixed token sequence per question (the question's
        own eight HotpotQA distractors first, then paragraphs of other
        HotpotQA questions), and a prompt takes its first m tokens, so a
        shorter prompt's filler is a prefix of every longer prompt's;
      - the instruction and the question come last, next to the answer.
    instr:  explain  "answer and explain in your own words, do not quote"
            quote    "answer, supported by word-for-word quotes"
            (the wording of build_router_workloads.RAG_VARIANTS, with
            "document" changed to "passages")
    depth:  end      gold paragraphs last, right before the instruction: the
                     distance from the answer source to the answer stays
                     the same at every length
            start    gold paragraphs first: the distance grows with length
            mid      gold paragraphs after the first half of the filler
                     paragraphs (4K, 8K, 16K and 32K only)
    buckets: 1K 2K 3K 4K 6K 8K 12K 16K 24K 32K. The DFlash head was trained
    on sequences of at most 3,072 tokens (Chen et al. 2026), so 1K to 3K are
    inside its training lengths and 4K onwards outside.
    Each row records where the gold paragraphs sit: gold_start_tok,
    gold_end_tok (token offsets in the untemplated prompt) and
    tail_after_gold_tok.

fam_<name>   TASK FAMILIES NOT IN dtai3, for testing a router on a family it
    never trained on. Natural text only: a document at or above the bucket,
    cut to it (the rule of build_qa and build_task_workloads.py); nothing
    padded.
      fam_lb2dial    LongBench-v2 "Long-dialogue History Understanding"
      fam_lb2struct  LongBench-v2 "Long Structured Data Understanding"
      fam_lb2icl     LongBench-v2 "Long In-context Learning"
                     (all three in dtai3's QA format: the multiple-choice
                     question and "answer and explain your reasoning";
                     dtai3's qa files take LongBench-v2 documents in file
                     order whatever their domain, so a held-out evaluation
                     must drop dtai3 qa rows of the held-out domain: every
                     row here and there records its domain)
      fam_qmsum      LongBench qmsum: a meeting transcript and a query
      fam_mnews      LongBench multi_news: several news articles, summarised
    buckets: 2K 4K 8K 16K 32K where the documents are long enough; a file
    with fewer than 27 rows (25 measured and the warm-up) is not written.

ext_<task>   dtai3's own task rules at lengths dtai3 did not measure, so a
    router fitted on 2K, 8K, 16K and 32K can be tested between them:
      ext_qa    build_qa's rule (LongBench-v2, file order, first L tokens)
      ext_summ  long_docs' rule (LongBench-v2 single-document QA documents
                under the one-page-summary instruction)
      ext_code  repo_prefix's rule (LongBench-v2 code repositories as code
                completion)
    buckets: 4K 24K

cg   THE STEP-COST GRID's prompts: build_qa's rule with 130 rows per bucket,
    so a cell at 32 requests in flight has two waves of distinct prompts.
    buckets: 2K 4K 8K 16K 24K 32K

Sources and their pins: HotpotQA (hotpotqa/hotpot_qa, distractor
configuration, validation split, revision HOTPOT_REV, CC BY-SA 4.0);
THUDM/LongBench data.zip and THUDM/LongBench-v2 data.json (their sha256 go in
the manifest); the Qwen3-8B tokenizer at the pinned snapshot.

Written 24 Dec 2026. Tested offline with the real tokenizer and HotpotQA and
with small LongBench stand-ins (test_build_dtai7.py).
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_router_workloads as R  # noqa: E402  the shared rules

HOTPOT_REPO = "hotpotqa/hotpot_qa"
HOTPOT_FILE = "distractor/validation-00000-of-00001.parquet"
HOTPOT_REV = "1908d6afbbead072334abe2965f91bd2709910ab"

LADDER_BUCKETS = {"1K": 1024, "2K": 2048, "3K": 3072, "4K": 4096, "6K": 6144, "8K": 8192,
                  "12K": 12288, "16K": 16384, "24K": 24576, "32K": 32768}
MID_BUCKETS = ("4K", "8K", "16K", "32K")
FAM_BUCKETS = ("2K", "4K", "8K", "16K", "32K")
EXT_BUCKETS = ("4K", "24K")
CG_BUCKETS = ("2K", "4K", "8K", "16K", "24K", "32K")
ALL_BUCKETS = dict(LADDER_BUCKETS)
N_ROWS = 52          # 50 measured + 2 warm-up
N_CG = 130
MIN_ROWS = 27        # 25 measured + 2 warm-up, as elsewhere

LAD_TPL = "The following are passages.\n\n{context}\n\n{instruction}\n\nQuestion: {question}"
INSTRUCTIONS = {  # name -> (copy level, text): build_router_workloads.RAG_VARIANTS with "passages"
    "explain": ("low", "Answer the question below and explain your reasoning in your own words. "
                       "Do not quote the passages."),
    "quote": ("high", "Answer the question below. Support your answer with direct quotes from the "
                      "passages above, copied word for word inside quotation marks."),
}
DEPTHS = {"end": 1.0, "start": 0.0, "mid": 0.5}

LB2_DOMAINS = {"fam_lb2dial": "Long-dialogue History Understanding",
               "fam_lb2struct": "Long Structured Data Understanding",
               "fam_lb2icl": "Long In-context Learning"}
# LongBench-style templates for the two v1 families. Written for dtai7 after
# LongBench's dataset2prompt.json for these datasets; not checked against that
# file, so they are recorded as ours. Only {context} is cut, from its end.
V1_TEMPLATES = {
    "fam_qmsum": ("qmsum",
                  "You are given a meeting transcript and a query containing a question or instruction. "
                  "Answer the query in one or more sentences.\n\nTranscript:\n{context}\n\nNow, answer the "
                  "query based on the above meeting transcript in one or more sentences.\n\nQuery: {input}"
                  "\nAnswer:"),
    "fam_mnews": ("multi_news",
                  "You are given several news passages. Write a one-page summary of all news. \n\nNews:\n"
                  "{context}\n\nNow, write a one-page summary of all the news.\n\nSummary:"),
}


def sha256_file(p):
    hs = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            hs.update(b)
    return hs.hexdigest()


# ---------------------------------------------------------------- HotpotQA ladder

def para(title, text):
    return f"Title: {title}\n{text}"


ROWS_API = ("https://datasets-server.huggingface.co/rows?dataset=hotpotqa%2Fhotpot_qa&config=distractor"
            "&split=validation&offset={o}&length=100")


def hotpot_records(path):
    """The validation rows from the parquet file (needs pyarrow) or from a JSON
    list of the same rows (what hotpot_rows_api caches)."""
    if path.endswith(".json"):
        return json.load(open(path, encoding="utf-8"))
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["id", "question", "answer", "type", "level", "supporting_facts", "context"])
    return t.to_pylist()


def hotpot_rows_api(cache_dir):
    """The same rows without pyarrow, from Hugging Face's dataset viewer API,
    100 at a time, cached as JSON. The API serves the dataset's current
    revision, so the manifest records the rows' sha256; on the pinned revision
    it gives the parquet route's rows exactly (checked 25 Dec 2026: the same
    ladder files, byte for byte). Refuses truncated rows."""
    import time
    import urllib.request
    p = os.path.join(cache_dir or ".", "hotpot_qa_distractor_validation.rows.json")
    if os.path.isfile(p):
        return p
    out, total, o = [], None, 0
    while total is None or o < total:
        for attempt in range(6):
            try:
                with urllib.request.urlopen(ROWS_API.format(o=o), timeout=60) as f:
                    d = json.load(f)
                break
            except Exception as e:  # noqa: BLE001  network errors of any kind: retry, then stop
                if attempt == 5:
                    sys.exit(f"the dataset viewer API failed at offset {o}: {e!r}; pass --hotpot <parquet or json>")
                time.sleep(2 ** attempt)
        total = d["num_rows_total"]
        if not d["rows"]:
            break
        for r in d["rows"]:
            if r.get("truncated_cells"):
                sys.exit(f"row {r['row_idx']} came back truncated ({r['truncated_cells']}); use the parquet route")
            out.append(r["row"])
        o += len(d["rows"])
    if len(out) != total:
        sys.exit(f"the dataset viewer API gave {len(out)} rows of {total}")
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p + ".part", "w", encoding="utf-8") as f:
        json.dump(out, f)
    os.replace(p + ".part", p)
    return p


def hotpot_items(recs):
    """Each question with its gold paragraphs (supporting-fact titles, in context
    order) and its own distractors. Questions whose gold titles are not all in
    the context are dropped."""
    out = []
    for r in recs:
        titles = r["context"]["title"]
        texts = ["".join(s).strip() for s in r["context"]["sentences"]]
        gold_t = list(dict.fromkeys(r["supporting_facts"]["title"]))
        if len(gold_t) != 2 or not all(t in titles for t in gold_t):
            continue
        gold = [(t, x) for t, x in zip(titles, texts) if t in gold_t]
        own = [(t, x) for t, x in zip(titles, texts) if t not in gold_t and x]
        if len(gold) != 2 or not all(x for _, x in gold):
            continue
        out.append({"id": r["id"], "question": r["question"].strip(), "answer": r["answer"],
                    "type": r["type"], "level": r["level"], "gold": gold, "own": own})
    return out


def paragraph_pool(items):
    pool, seen = [], set()
    for it in items:
        for t, x in it["gold"] + it["own"]:
            if t not in seen:
                seen.add(t)
                pool.append((t, x))
    return pool


def choose_items(tok, items, n, max_fixed=700):
    """n questions, in a fixed order (sha256 of the id), whose answer is not yes
    or no and whose question, instruction and gold paragraphs fit 1K with room
    for filler. The same questions go into every ladder file."""
    ordered = sorted(items, key=lambda it: R.h("dtai7:" + it["id"]))
    longest_instr = max(INSTRUCTIONS.values(), key=lambda v: len(v[1]))[1]
    picked = []
    for it in ordered:
        if len(picked) >= n:
            break
        if it["answer"].strip().lower() in ("yes", "no") or len(it["own"]) < 4:
            continue
        gold_block = "\n\n".join(para(t, x) for t, x in it["gold"])
        fixed = tok.n(LAD_TPL.format(context=gold_block, instruction=longest_instr, question=it["question"]))
        if fixed > max_fixed:
            continue
        picked.append(it)
    return picked


class Ladder:
    """One question's fixed parts and its filler token sequence."""

    def __init__(self, tok, it, pool, need_tokens):
        self.tok, self.it = tok, it
        self.gold_block = "\n\n".join(para(t, x) for t, x in it["gold"])
        gold_titles = {t for t, _ in it["gold"]} | {t for t, _ in it["own"]}
        own = list(it["own"])
        R.rng_for("dtai7own", it["id"]).shuffle(own)
        rest = [p for p in pool if p[0] not in gold_titles]
        rng = R.rng_for("dtai7pool", it["id"])
        # A shuffled sample, enough for need_tokens (paragraphs average ~110 tokens).
        k = min(len(rest), max(400, need_tokens // 40))
        rest = rng.sample(rest, k)
        paras = [para(t, x) for t, x in own + rest]
        self.filler_text = "\n\n".join(paras)
        self.filler_ids = tok.enc(self.filler_text)
        if len(self.filler_ids) < need_tokens:
            raise ValueError(f"{it['id']}: only {len(self.filler_ids)} filler tokens, need {need_tokens}")

    def filler(self, m):
        return self.tok.dec(self.filler_ids[:m])

    def prompt(self, m, depth, instr):
        f = self.filler(m).strip("\n")
        g = self.gold_block
        if not f:
            ctx = g
        elif depth == "start":
            ctx = g + "\n\n" + f
        elif depth == "end":
            ctx = f + "\n\n" + g
        else:  # mid: after the paragraph boundary nearest half the filler's characters
            cut = f.rfind("\n\n", 0, len(f) // 2 + 1)
            if cut < 0:
                cut = f.find("\n\n")
            ctx = (f[:cut] + "\n\n" + g + "\n\n" + f[cut + 2:]) if cut >= 0 else (f + "\n\n" + g)
        return LAD_TPL.format(context=ctx, instruction=INSTRUCTIONS[instr][1], question=self.it["question"])

    def fit(self, L, depth, instr):
        """The filler length m whose prompt is L tokens (within 2), by a few
        Newton steps on m: a prompt's tokens grow one for one with m, give or
        take a merge at the two joins."""
        base = self.tok.n(self.prompt(0, depth, instr))
        if base > L:
            return None
        m = L - base
        best = None
        for _ in range(8):
            m = max(0, min(m, len(self.filler_ids)))
            p = self.prompt(m, depth, instr)
            n = self.tok.n(p)
            if best is None or abs(n - L) < abs(best[1] - L):
                best = (m, n, p)
            if abs(n - L) <= 2:
                break
            m += L - n
        return best


def gold_offsets(tok, prompt, gold_block):
    a = prompt.index(gold_block)
    s = tok.n(prompt[:a])
    e = tok.n(prompt[:a + len(gold_block)])
    return s, e


def build_ladder(tok, items, pool, n_rows, src_label):
    out = {}
    need = max(LADDER_BUCKETS.values())
    ladders = []
    for it in choose_items(tok, items, n_rows):
        try:
            ladders.append(Ladder(tok, it, pool, need))
        except ValueError as e:
            print("  skipped:", e)
    if len(ladders) < n_rows:
        print(f"  WARNING: only {len(ladders)} ladder questions (wanted {n_rows})")
    for instr, (level, _) in INSTRUCTIONS.items():
        for depth in ("end", "start", "mid"):
            wl = f"lad_{instr}_{depth}"
            for b, L in LADDER_BUCKETS.items():
                if depth == "mid" and b not in MID_BUCKETS:
                    continue
                rows = []
                for lad in ladders:
                    got = lad.fit(L, depth, instr)
                    if got is None:
                        continue
                    m, n, p = got
                    gs, ge = gold_offsets(tok, p, lad.gold_block)
                    rows.append(R.row(_id=f"hp:{lad.it['id']}", workload=wl, task="ladder", domain="hotpotqa",
                                      bucket=b, construction="ladder_fixed_content", source=src_label,
                                      target_tokens=L, prompt_tokens=n, variant=instr, copy_level=level,
                                      depth=depth, depth_frac=DEPTHS[depth], filler_tokens=m,
                                      gold_start_tok=gs, gold_end_tok=ge, tail_after_gold_tok=n - ge,
                                      hotpot_type=lad.it["type"], hotpot_level=lad.it["level"],
                                      answer=lad.it["answer"], base_id=lad.it["id"], context=p))
                out[(wl, b)] = rows
    return out


# ---------------------------------------------------------------- natural families

def lb2_rows(S, tok, L, n, domain=None, wl="", task="qa"):
    rows = []
    for d in S.v2():
        if len(rows) >= n:
            break
        if domain and d.get("domain") != domain:
            continue
        ids = tok.head(d.get("context", ""), L)
        if len(ids) < L:
            continue
        p = R.qa_prompt(tok.dec(ids[:L]), d)
        rows.append(R.row(_id=d["_id"], workload=wl, task=task, domain=d.get("domain"),
                          sub_domain=d.get("sub_domain"), bucket=None, construction="natural",
                          source="THUDM/LongBench-v2", target_tokens=L, prompt_tokens=tok.n(p), context=p))
    return rows


def v1_rows(S, tok, ds, tpl, L, n, wl):
    rows = []
    for d in S.v1(ds):
        if len(rows) >= n:
            break
        inp = d.get("input", "") or ""
        budget = L - tok.n(tpl.format(context="", input=inp))
        if budget <= 0:
            continue
        ids = tok.head(d.get("context", "") or "", budget)
        if len(ids) < budget:
            continue
        p = tpl.format(context=tok.dec(ids[:budget]), input=inp)
        rows.append(R.row(_id=f"{ds}:{d.get('_id')}", workload=wl, task=wl[4:], domain=ds, bucket=None,
                          construction="natural", source=f"THUDM/LongBench:{ds}", target_tokens=L,
                          prompt_tokens=tok.n(p), context=p))
    return rows


def build_families(S, tok, n_rows):
    out = {}
    for wl, dom in LB2_DOMAINS.items():
        for b in FAM_BUCKETS:
            out[(wl, b)] = lb2_rows(S, tok, ALL_BUCKETS[b], n_rows, domain=dom, wl=wl, task=wl[4:])
    for wl, (ds, tpl) in V1_TEMPLATES.items():
        for b in FAM_BUCKETS:
            out[(wl, b)] = v1_rows(S, tok, ds, tpl, ALL_BUCKETS[b], n_rows, wl)
    return out


def build_ext(S, tok, n_rows):
    out = {}
    for b in EXT_BUCKETS:
        L = ALL_BUCKETS[b]
        out[("ext_qa", b)] = lb2_rows(S, tok, L, n_rows, wl="ext_qa", task="qa")
        out[("ext_summ", b)] = R.long_docs(S, tok, L, n_rows, set())
        out[("ext_code", b)] = R.repo_prefix(S, tok, L, n_rows, set())
        for wl in ("ext_summ", "ext_code"):
            for r in out[(wl, b)]:
                r["workload"] = wl
    return out


def build_cg(S, tok):
    return {("cg", b): lb2_rows(S, tok, ALL_BUCKETS[b], N_CG, wl="cg", task="qa") for b in CG_BUCKETS}


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", help="default $LADDER_ROOT/data/dtai7")
    ap.add_argument("--tokenizer", help="default the pinned Qwen3-8B snapshot under $LADDER_HF")
    ap.add_argument("--zip", help="a local LongBench data.zip")
    ap.add_argument("--v2", help="a local LongBench-v2 data.json")
    ap.add_argument("--hotpot", help="a local HotpotQA distractor validation parquet, or the JSON rows file")
    ap.add_argument("--hotpot-via", choices=["auto", "parquet", "rows"], default="auto",
                    help="parquet (pinned revision, needs pyarrow), rows (dataset viewer API, no pyarrow), "
                         "auto: parquet if pyarrow imports, else rows")
    ap.add_argument("--cache", help="Hugging Face dataset cache (default $LADDER_ROOT/hf/datasets)")
    ap.add_argument("--only", default="ladder fam ext cg", help="groups to build: ladder fam ext cg")
    ap.add_argument("--rows", type=int, default=N_ROWS, help="rows per batch-1 file (measured + 2 warm-up)")
    ap.add_argument("--min-rows", type=int, default=MIN_ROWS, help="write no file with fewer rows (tests use less)")
    ap.add_argument("--check", action="store_true", help="count and print; write no workload files")
    ap.add_argument("--force", action="store_true", help="overwrite existing workload files")
    a = ap.parse_args()

    root = os.environ.get("LADDER_ROOT", "")
    if not a.out and not root:
        sys.exit("LADDER_ROOT is not set: source deltaai_env.sh first, or pass --out")
    a.out = a.out or os.path.join(root, "data", "dtai7")
    a.cache = a.cache or (os.path.join(root, "hf", "datasets") if root else None)
    if a.out.startswith("/projects/"):
        sys.exit("--out is under /projects; compute nodes cannot read it")
    tokdir = a.tokenizer or os.path.join(os.environ.get("LADDER_HF", ""), R.SNAPSHOT)
    if not os.path.isfile(os.path.join(tokdir, "tokenizer.json")):
        sys.exit(f"no tokenizer at {tokdir} (source deltaai_env.sh, or pass --tokenizer)")
    groups = set(a.only.split())
    bad = groups - {"ladder", "fam", "ext", "cg"}
    if bad:
        sys.exit(f"--only: unknown group(s) {sorted(bad)}")
    man_path = os.path.join(a.out, "manifest.json")
    if os.path.exists(man_path) and not (a.check or a.force):
        sys.exit(f"{a.out} already has a manifest; pass --force to rebuild (or --check)")

    tok = R.Tok(tokdir)
    S = R.Sources(a, tok)
    built, sources = {}, {"tokenizer": R.SNAPSHOT}

    if "ladder" in groups:
        hp, via = a.hotpot, a.hotpot_via
        if via == "auto":
            try:
                import pyarrow.parquet  # noqa: F401
                via = "parquet"
            except ImportError:
                via = "rows"
                print("pyarrow is not installed: reading HotpotQA through the dataset viewer API instead")
        if not hp and via == "parquet":
            from huggingface_hub import hf_hub_download
            hp = hf_hub_download(HOTPOT_REPO, HOTPOT_FILE, repo_type="dataset", revision=HOTPOT_REV,
                                 cache_dir=a.cache)
        elif not hp:
            hp = hotpot_rows_api(a.cache)
        sources["hotpotqa"] = {"repo": HOTPOT_REPO, "license": "CC BY-SA 4.0", "path": hp,
                               "sha256": sha256_file(hp),
                               "route": ("parquet " + HOTPOT_FILE + " at revision " + HOTPOT_REV) if not hp.endswith(".json")
                               else "dataset viewer API rows (the current revision; rows sha256 above)"}
        items = hotpot_items(hotpot_records(hp))
        pool = paragraph_pool(items)
        print(f"HotpotQA: {len(items)} usable questions, {len(pool)} distinct paragraphs")
        built.update(build_ladder(tok, items, pool, a.rows, f"{HOTPOT_REPO}@{HOTPOT_REV[:12]}:validation"))
    if groups & {"fam", "ext", "cg"}:
        if "fam" in groups:
            built.update(build_families(S, tok, a.rows))
        if "ext" in groups:
            built.update(build_ext(S, tok, a.rows))
        if "cg" in groups:
            built.update(build_cg(S, tok))
        if S._v1 is not None:
            sources["longbench_zip_sha256"] = sha256_file(S._v1[0].filename)
        sources["longbench_v2"] = "THUDM/LongBench-v2 data.json" + (f" ({a.v2})" if a.v2 else "")

    manifest = {"built": "build_dtai7_workloads.py", "sources": {}, "files": {}}
    if os.path.exists(man_path) and a.force:
        try:  # a partial rebuild (--only) keeps what the other groups recorded
            old = json.load(open(man_path))
            manifest["files"].update(old.get("files", {}))
            manifest["sources"].update(old.get("sources", {}))
        except (OSError, ValueError):
            pass
    manifest["sources"].update(sources)
    written = 0
    for (wl, b), rows in sorted(built.items()):
        for r in rows:
            r["workload"], r["bucket"] = wl, b
        n = len(rows)
        lens = [r["prompt_tokens"] for r in rows]
        need = a.min_rows
        tag = "ok" if n >= need else "NOT WRITTEN (too few rows)"
        span = f", {min(lens)} to {max(lens)} tokens" if lens else ""
        print(f"{wl:18s} {b:4s} {n:4d} rows{span}  {tag}")
        if n < need or a.check:
            continue
        d = os.path.join(a.out, wl)
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, b + ".jsonl")
        if os.path.exists(p) and not a.force:
            sys.exit(f"{p} exists; pass --force")
        with open(p + ".part", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        os.replace(p + ".part", p)
        written += 1
        manifest["files"][f"{wl}/{b}"] = {
            "rows": n, "construction": sorted({r["construction"] for r in rows}),
            "prompt_tokens_min": min(lens), "prompt_tokens_max": max(lens),
            "ids_sha256": R.h("\n".join(r["_id"] for r in rows)), "sha256": sha256_file(p)}
    if not a.check:
        os.makedirs(a.out, exist_ok=True)
        with open(man_path + ".part", "w") as f:
            json.dump(manifest, f, indent=1)
        os.replace(man_path + ".part", man_path)
        print(f"wrote {written} files under {a.out}")


if __name__ == "__main__":
    main()
