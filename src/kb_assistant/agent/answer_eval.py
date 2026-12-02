"""Answer evaluation: are the answers cited, are the citations real, and do they match the reference?

Uses the retrieval eval file format (see kb_assistant.evaluate): expect_paths is matched against the
links an answer cites, reference_answer is what the judge model grades against.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Callable

import yaml

from .backend import Backend, BackendError
from .loop import Trace
from .orchestrator import answer_question, extract_json

VERDICTS = ("correct", "partial", "incorrect")

JUDGE_SYSTEM = """You grade an answer to a question about scientific software against a reference answer.
- correct: the answer states the facts of the reference and nothing that contradicts it.
- partial: the answer states some of the reference's facts, or is right but too vague to act on.
- incorrect: the answer contradicts the reference, answers another question, or does not answer.
Extra correct detail and links do not lower the grade. Reply with JSON only:
{"verdict": "correct" | "partial" | "incorrect", "reason": "<one sentence>"}"""


def judge_answer(judge: Backend, question: str, reference: str, answer: str) -> dict:
    """The judge model's verdict; 'ungraded' when it fails or its reply cannot be read."""
    user = f"Question: {question}\n\nReference answer: {reference}\n\nAnswer to grade:\n{answer}"
    try:
        text = judge.complete(JUDGE_SYSTEM, [{"role": "user", "text": user}], []).text
    except BackendError as exc:
        return {"verdict": "ungraded", "reason": f"judge failed: {exc}"}
    reply = extract_json(text)
    verdict = str(reply.get("verdict", "")).lower() if isinstance(reply, dict) else ""
    if verdict not in VERDICTS:
        return {"verdict": "ungraded", "reason": f"unreadable judge reply: {text[:200]}"}
    return {"verdict": verdict, "reason": str(reply.get("reason", ""))}


def run_answer_eval(path: str | Path, backend: Backend, judge: Backend, tools: dict[str, Callable],
                    mode: str = "multi", limit: int | None = None, out: str | Path | None = None,
                    max_steps: int = 12, trace_dir: str | Path | None = None) -> int:
    """Answer and grade every question in the file. Returns 1 if any question could not be answered.

    With trace_dir, each question's run is written there as <id>.jsonl, also when it fails.
    """
    items = yaml.safe_load(Path(path).read_text())[:limit]
    if trace_dir:
        Path(trace_dir).mkdir(parents=True, exist_ok=True)
    sink = open(out, "w") if out else None
    verdicts: Counter = Counter()
    cited = valid = hits = with_paths = 0
    try:
        for item in items:
            record = {"id": item["id"], "category": item.get("category", "general"), "question": item["question"],
                      "mode": mode, "provider": backend.provider, "model": backend.model}
            trace = Trace(Path(trace_dir) / (re.sub(r"[^A-Za-z0-9._-]", "_", str(item["id"])) + ".jsonl")
                          ) if trace_dir else None
            try:
                answer = answer_question(item["question"], backend, tools, mode=mode, max_steps=max_steps,
                                         trace=trace)
            except BackendError as exc:
                record.update(verdict="error", error=str(exc))
                flags = str(exc)
                if trace:
                    trace.write()
            else:
                if trace:
                    trace.write()
                paths = item.get("expect_paths")
                record.update(
                    answer=answer.text, citations=answer.citations, unverified=answer.unverified,
                    cited=bool(answer.citations), citations_valid=bool(answer.citations) and not answer.unverified,
                    path_hit=any(p in url for p in paths for url in answer.citations) if paths else None,
                    tasks=answer.tasks, stopped=answer.stopped, revised=answer.revised, usage=answer.usage)
                if item.get("reference_answer"):
                    record.update(judge_answer(judge, item["question"], item["reference_answer"], answer.text))
                else:
                    record.update(verdict="ungraded", reason="no reference_answer")
                cited += record["cited"]
                valid += record["citations_valid"]
                with_paths += paths is not None
                hits += bool(record["path_hit"])
                flags = (f"cited={len(answer.citations)} unverified={len(answer.unverified)} "
                         f"path_hit={'-' if record['path_hit'] is None else 'yes' if record['path_hit'] else 'no'}")
            verdicts[record["verdict"]] += 1
            print(f"{record['verdict']:<9} {flags}  {item['id']}: {item['question']}", flush=True)
            if sink:
                sink.write(json.dumps(record) + "\n")
                sink.flush()
    finally:
        if sink:
            sink.close()
    answered = len(items) - verdicts["error"]
    print(f"\nanswered {answered}/{len(items)}   "
          + ", ".join(f"{v} {verdicts[v]}" for v in (*VERDICTS, "ungraded", "error") if verdicts[v]))
    print(f"cited {cited}/{answered}   citations valid {valid}/{answered}   path hit {hits}/{with_paths}")
    return 1 if verdicts["error"] else 0
