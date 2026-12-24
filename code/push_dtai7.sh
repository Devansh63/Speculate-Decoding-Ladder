#!/bin/bash
# Copy the dtai7 results and this user's dtai7 logs into the repository and
# push them. A copy of push_dtai4.sh for the gh200d7_* directories (24 Dec
# 2026); push_dtai4.sh is unchanged.
#
#   cd $LADDER_ROOT/repo/code && bash push_dtai7.sh "results: dtai7 step A, jobs <ids>"
#
# Results land in results/gh200d7/<directory>/ (results.jsonl and setup.jsonl
# plain, perreq_*.json gzipped as perreq_*.json.gz), logs in
# results/gh200d7/logs/ (gzipped). Also copied: the dtai7 workload manifest
# (which file each cell read, by sha256) and each drafter-window copy's
# config.json and ladder_variant.json (what the w cells ran). Run as yourself:
# directory names carry the piece tag, so two teammates' pieces never collide.
set -euo pipefail
: "${LADDER_ROOT:?source deltaai_env.sh first}"
case "$LADDER_ROOT" in /projects/*) echo "LADDER_ROOT is under /projects; run deltaai_env.sh on DeltaAI" >&2; exit 1 ;; esac
REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
MSG=${1:-"results: DeltaAI GH200 dtai7"}
[ -d "$REPO/.git" ] || { echo "no git clone at $REPO" >&2; exit 1; }
cd "$REPO"
if [ -z "$(git config user.name || true)" ] || [ -z "$(git config user.email || true)" ]; then
  echo "This clone has no commit identity. Set it once:" >&2
  echo "  git -C $REPO config user.name  \"<your name>\"" >&2
  echo "  git -C $REPO config user.email \"<the email on your GitHub account>\"" >&2
  exit 1
fi
git pull --rebase --autostash
DST=results/gh200d7
mkdir -p "$DST/logs"
n=0
for src in "$LADDER_ROOT"/results/gh200d7_*; do
  [ -d "$src" ] || continue
  name=$(basename "$src")
  mkdir -p "$DST/$name"
  # results.jsonl and setup.jsonl as they are; the per-request files gzipped (token ids at up to
  # 1,024 tokens, and the l cells' logprobs, would add hundreds of MB of JSON).
  find "$src" -maxdepth 1 -type f -name '*.jsonl' -exec cp -p {} "$DST/$name/" \;
  for f in "$src"/*.json; do
    [ -f "$f" ] || continue
    g="$DST/$name/$(basename "$f").gz"
    [ -f "$g" ] && [ "$g" -nt "$f" ] && continue
    gzip -n -c "$f" > "$g"
  done
  n=$((n + 1))
done
[ "$n" -gt 0 ] || { echo "no gh200d7_* results under $LADDER_ROOT/results" >&2; exit 1; }
for f in "$LADDER_ROOT"/logs/dtai7-*.out "$LADDER_ROOT"/logs/dtai7-*-gpu.csv "$LADDER_ROOT"/logs/dtai7-window-*-check.txt; do
  [ -e "$f" ] || continue
  [ "$(stat -c %U "$f" 2>/dev/null)" = "${USER:-$(id -un)}" ] || continue
  gzip -c "$f" > "$DST/logs/$(basename "$f").gz"
done
# The workload manifests, so every result can be traced to the exact files it ran on.
ROUTER=${LADDER_ROUTER:-$LADDER_ROOT/data/router}
D7=${LADDER_D7:-$LADDER_ROOT/data/dtai7}
[ -f "$ROUTER/manifest.json" ] && cp -p "$ROUTER/manifest.json" "$DST/workload_manifest_router_${USER:-$(id -un)}.json"
[ -f "$D7/manifest.json" ] && cp -p "$D7/manifest.json" "$DST/workload_manifest_dtai7_${USER:-$(id -un)}.json"
# What the window cells ran: each copy's config and its record (links are not copied).
DRAFTERS=${LADDER_DRAFTERS:-$LADDER_ROOT/drafters}
for d in "$DRAFTERS"/Qwen3-8B-DFlash-b16-swa*; do
  [ -d "$d" ] || continue
  mkdir -p "$DST/drafters/$(basename "$d")"
  cp -p "$d/config.json" "$d/ladder_variant.json" "$DST/drafters/$(basename "$d")/" 2>/dev/null || true
done
git add "$DST"
if git diff --cached --quiet; then echo "nothing new to commit"; exit 0; fi
echo "committing $(git diff --cached --name-only | wc -l) files from $n results directories:"
git diff --cached --stat | tail -1
git commit -q -m "$MSG"
git push
echo "pushed: $MSG"
