"""Answer a question from the knowledge base: plan, research, write, then check the citations in code."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

from .backend import Backend
from .loop import Trace, add_usage, record_turn, run_agent
from .tools import Evidence

MAX_TASKS = 3

SCOPE = ("The knowledge base covers MOAB, its iMOAB coupling interface, the MOAB and TempestRemap "
         "command line tools, the MCT coupling toolkit, and the E3SM MOAB and MCT coupler drivers.")

PLANNER_SYSTEM = f"""You plan research for a question about scientific software. {SCOPE}
Split the question into one to {MAX_TASKS} research tasks that can each be investigated on their own; \
use one task when the question is about one thing. Each task is a full sentence that names the \
functions, files, tools or concepts to look up. Reply with a JSON list of strings and nothing else."""

RESEARCH_RULES = """Use the tools to find the facts; do not answer from memory. Prefer the exact lookups \
(lookup_imoab_function, find_imoab_calls, lookup_tool, compare_drivers, lookup_api_doc) when a name is \
known, search otherwise, and read_file to see more of a file a result points to. Every statement you \
make must be backed by a link that a tool returned in this conversation, copied exactly; never \
construct or shorten a link. If the knowledge base does not contain something, say so."""

RESEARCHER_SYSTEM = f"""You research one task for a colleague who will write the final answer. {SCOPE}
{RESEARCH_RULES}
Reply with concise notes: each finding with the names, signatures, file paths and line ranges that \
matter, followed by its link. End with anything you looked for and could not find."""

WRITER_SYSTEM = """You write the answer to a question about scientific software from research notes.
Use only what the notes say; where they do not answer part of the question, say that it was not found. \
Cite inline, right after the statement it supports, with links taken exactly from the list of retrieved \
links; cite no other link. Be direct and specific: name functions, files and options."""

SINGLE_SYSTEM = f"""You answer questions about scientific software from a knowledge base. {SCOPE}
{RESEARCH_RULES}
Answer directly and specifically, citing links inline right after the statements they support."""

_URL = re.compile(r"""https?://[^\s<>()\[\]"'`*]+""")


def cited_urls(text: str) -> list[str]:
    """Links in an answer, in order of first use, without Markdown wrapping or sentence punctuation."""
    urls: dict[str, None] = {}
    for match in _URL.findall(text):
        urls.setdefault(match.rstrip(".,;:!?"), None)
    return [u for u in urls if u]


def extract_json(text: str):
    """The first JSON list or object in a model reply, or None."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"[\[{]", text):
        try:
            return decoder.raw_decode(text, match.start())[0]
        except ValueError:
            continue
    return None


@dataclass
class Answer:
    text: str
    citations: list[str]   # cited links that a tool returned in this run
    unverified: list[str]  # cited links that no tool returned
    evidence: dict         # every link the tools returned
    mode: str
    stopped: str           # "done", or "max_steps" when an agent ran out of tool budget
    usage: dict = field(default_factory=dict)
    tasks: list[str] = field(default_factory=list)
    revised: bool = False


def _ask(backend: Backend, system: str, user: str, trace: Trace | None, role: str, usage: dict) -> str:
    """One model turn without tools."""
    if trace is not None:
        trace.add({"event": "prompt", "role": role, "system": system, "user": user})
    turn = backend.complete(system, [{"role": "user", "text": user}], [])
    add_usage(usage, turn.usage)
    record_turn(trace, role, turn)
    return turn.text


def _plan(text: str, question: str) -> list[str]:
    plan = extract_json(text)
    tasks = [t.strip() for t in plan if isinstance(t, str) and t.strip()] if isinstance(plan, list) else []
    return tasks[:MAX_TASKS] or [question]


def _links(evidence: Evidence) -> str:
    lines = [f"- {url}" + (f" ({info['label']})" if info["label"] else "") for url, info in evidence.urls.items()]
    return "\n".join(lines) or "(none)"


def _check(text: str, evidence: Evidence) -> tuple[list[str], list[str]]:
    urls = cited_urls(text)
    return [u for u in urls if u in evidence], [u for u in urls if u not in evidence]


def _problems(citations: list[str], unverified: list[str]) -> str:
    if unverified:
        return ("These links in the draft were not returned by any tool and must be removed or replaced:\n"
                + "\n".join(f"- {u}" for u in unverified))
    return "" if citations else "The draft cites no link."


def answer_question(question: str, backend: Backend, tools: dict[str, Callable], mode: str = "multi",
                    max_steps: int = 12, trace: Trace | None = None) -> Answer:
    """Answer from the knowledge base. Links the answer cites are checked against the links the tools
    returned in this run; a failed check gets one revision, and what is still unverified is reported."""
    if mode not in ("multi", "single"):
        raise ValueError(f"unknown mode {mode!r}; use 'multi' or 'single'")
    evidence, usage, stopped = Evidence(), {}, "done"
    if mode == "single":
        tasks = [question]
        result = run_agent(backend, SINGLE_SYSTEM, question, tools, evidence, trace, max_steps, role="agent")
        add_usage(usage, result.usage)
        stopped, text = result.stopped, result.text
        # a revision is a fresh prompt, so it needs what the agent retrieved, not only the links
        notes = "Tool results:\n\n" + "".join(f"{o}\n\n" for o in result.observations)
    else:
        tasks = _plan(_ask(backend, PLANNER_SYSTEM, f"Question: {question}", trace, "planner", usage), question)
        notes = ""
        for n, task in enumerate(tasks, 1):
            user = f"Question being answered: {question}\n\nYour task: {task}"
            result = run_agent(backend, RESEARCHER_SYSTEM, user, tools, evidence, trace, max_steps, role="researcher")
            add_usage(usage, result.usage)
            if result.stopped != "done":
                stopped = result.stopped
            notes += f"## Task {n}: {task}\n\n{result.text}\n\n"
        notes = f"Research notes:\n\n{notes}"
        text = _ask(backend, WRITER_SYSTEM, f"Question: {question}\n\n{notes}Retrieved links:\n{_links(evidence)}",
                    trace, "writer", usage)
    citations, unverified = _check(text, evidence)
    problems = _problems(citations, unverified)
    if problems:
        user = (f"Question: {question}\n\n{notes}Retrieved links:\n{_links(evidence)}\n\nDraft answer:\n\n{text}\n\n"
                f"{problems}\nRewrite the answer so that every cited link is copied exactly from the retrieved "
                "links and each statement that has support cites one. Drop statements that have no support. "
                "Reply with the answer only.")
        text = _ask(backend, WRITER_SYSTEM, user, trace, "writer", usage)
        citations, unverified = _check(text, evidence)
    if trace is not None:
        trace.add({"event": "answer", "mode": mode, "question": question, "text": text, "citations": citations,
                   "unverified": unverified, "stopped": stopped, "revised": bool(problems)})
    return Answer(text, citations, unverified, evidence.urls, mode, stopped, usage, tasks, bool(problems))
