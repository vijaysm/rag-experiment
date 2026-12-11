"""Grade model answers against the teacher reference answers with a judge model.

Reads the JSONL written by `kb eval --answers ... --out` and the eval YAML that
holds `reference_answer` and `evidence`; asks an OpenAI-compatible judge
(JUDGE_URL / JUDGE_MODEL / JUDGE_API_KEY) for CORRECT, PARTIAL or WRONG, and
prints the counts. The local baseline (gemma3:4b) was graded with the same rubric
by Claude: 25 CORRECT, 12 PARTIAL, 6 WRONG of 43 (baseline/*_judge.jsonl).

    JUDGE_URL=http://localhost:8001/v1 JUDGE_MODEL=<big model> \
        python tools/judge_answers.py work/answers-ft.jsonl repo/eval/teacher_heldout.yaml \
        --out work/judge-ft.jsonl

Use a judge stronger than the model being graded, and the same judge for every
model you compare (the baseline's numbers came from a different judge; re-grade
baseline/gemma3-4b-ollama_teacher_answers.jsonl with yours for a fair comparison).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time
import http.client
import urllib.error
import urllib.request

import yaml

RUBRIC = """You grade an answer to a technical question against a reference answer
and the source quote it was written from.
CORRECT: states the reference's key facts (numbers, names, versions) without contradicting them.
PARTIAL: some key facts right, others missing or vague, nothing contradicted.
WRONG: contradicts the reference, gets a key number or name wrong, or says the
information is unavailable when the reference answers it.
Ignore citation markers like [2] and style. Reply with JSON only:
{{"verdict": "CORRECT|PARTIAL|WRONG", "reason": "<one short sentence>"}}

Question: {question}
Reference answer: {reference}
Source quote: {evidence}
Answer to grade: {answer}"""


def judge(prompt: str) -> dict:
    """One verdict. A reasoning judge (ergo, gpt-oss) now and then returns no content at all;
    ask again a few times, then record UNPARSED instead of stopping the whole run."""
    for _ in range(3):
        out = _judge_once(prompt)
        if out.get("verdict") != "UNPARSED" or out.get("reason"):
            return out
    return out


def _judge_once(prompt: str) -> dict:
    url = os.environ.get("JUDGE_URL", "http://localhost:8001/v1").rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("JUDGE_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    body = {"model": os.environ.get("JUDGE_MODEL", "default"), "temperature": 0, "max_tokens": int(os.environ.get("JUDGE_MAX_TOKENS", "200")),
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    # Retry dropped connections, timeouts, 429 and 5xx for up to ~15 min (hosted models are
    # unloaded when idle and take minutes to start); an auth error or other 4xx fails at once.
    tries = 18
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                text = json.load(r)["choices"][0]["message"]["content"]
            break
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if e.code != 429 and e.code < 500 or attempt == tries - 1:
                raise SystemExit(f"judge {body['model']} at {url}: HTTP {e.code} {e.reason}: {detail}")
            print(f"  judge HTTP {e.code} ({detail[:120]}), retrying", file=sys.stderr, flush=True)
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            if attempt == tries - 1 or "Tunnel connection failed" in str(e):  # proxy refused: not transient
                raise SystemExit(f"cannot reach the judge at {url}: {e}")
            print(f"  judge connection error ({e}), retrying", file=sys.stderr, flush=True)
        time.sleep(min(60, 5 * 2 ** attempt))
    text = text or ""
    if not text:
        return {"verdict": "UNPARSED", "reason": ""}
    m = re.search(r"\{.*\}", text, re.S)
    try:
        out = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        out = {}
    if out.get("verdict") not in ("CORRECT", "PARTIAL", "WRONG"):
        return {"verdict": "UNPARSED", "reason": text[:200]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("answers", help="JSONL from `kb eval --answers --out`")
    ap.add_argument("eval_yaml", help="eval file with reference_answer (e.g. eval/teacher_heldout.yaml)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    refs = {it["id"]: it for it in yaml.safe_load(open(args.eval_yaml))}
    rows = [json.loads(ln) for ln in open(args.answers) if ln.strip()]
    counts = collections.Counter()
    with open(args.out, "w") as f:
        for r in rows:
            ref = refs.get(r["id"])
            if not ref or not ref.get("reference_answer"):
                continue
            v = judge(RUBRIC.format(question=r["question"], reference=ref["reference_answer"],
                                    evidence=ref.get("evidence", ""), answer=r["answer"]))
            counts[v["verdict"]] += 1
            f.write(json.dumps({"id": r["id"], **v}) + "\n")
    total = sum(counts.values())
    print(" ".join(f"{k}={counts[k]}" for k in ("CORRECT", "PARTIAL", "WRONG", "UNPARSED")) + f" of {total}")
    print(f"verdicts written to {args.out}")


if __name__ == "__main__":
    main()
