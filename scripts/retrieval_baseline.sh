#!/bin/bash
# Retrieval baseline (no model): recall@k, MRR and nDCG per seed set and per category, with
# everything needed to reproduce the numbers. Runs on a login node in a few minutes.
#
#   scripts/retrieval_baseline.sh /path/to/kb.sqlite [out_dir] [k]
#
# The index is copied first: opening it with this code upgrades its schema in place
# (PRAGMA user_version 2, chunks.text_hash), and older checkouts cannot add chunks to an
# upgraded index. Set KB_EMBED_MODEL to include the dense lane when the index has vectors.
set -euo pipefail

db=${1:?usage: $0 INDEX.sqlite [OUT_DIR] [K]}
out=$(realpath -m "${2:-docs/baseline/$(date +%Y-%m-%d)}")
k=${3:-8}
mkdir -p "$out"

# Run this checkout's code, whatever `kb` the environment has installed.
repo=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
kb() { python -m kb_assistant.cli "$@"; }
cd "$repo"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
db=$(realpath "$db")
cp "$db" "$tmp/kb.sqlite"

{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host: $(hostname)"
  echo "commit: $(git rev-parse HEAD)$(git diff --quiet || echo ' (dirty)')"
  echo "index: $db"
  echo "index_sha256: $(sha256sum "$db" | cut -d' ' -f1)"
  echo "k: $k"
  echo "embedder: ${KB_EMBED_MODEL:-none}"
  echo "reranker: ${KB_RERANK_MODEL:-none}"
  echo "python: $(python -c 'import sys; print(sys.version.split()[0])')"
} > "$out/run.txt"

kb --db "$tmp/kb.sqlite" stats > "$out/stats.json"
for f in eval/*_seed.yaml eval/teacher_heldout.yaml; do
  name=$(basename "$f" .yaml)
  kb --db "$tmp/kb.sqlite" eval "$f" -k "$k" > "$out/$name.txt"
  echo "== $name: $(grep '^recall@' "$out/$name.txt")"
done
echo "results in $out"
