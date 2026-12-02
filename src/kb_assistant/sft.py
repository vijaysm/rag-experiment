"""Fine-tuning data: grounded question/tool-call/answer conversations as chat messages plus tool schemas.

Two origins: `template` examples built from the indexed facts with no model, and `trace`
examples converted from `kb ask --trace` runs. An example is kept only when every link in
its final answer occurs in a tool result inside the same example.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Callable

import yaml

from .agent.backend import ToolCall
from .agent.orchestrator import _URL, SINGLE_SYSTEM, cited_urls
from .agent.tools import MAX_RESULT_CHARS, Evidence, run_tool, tool_specs
from .store import Store

CALLS_SOURCE = "e3sm"  # call-site questions are asked about this source
CALLS_LIMIT = 5

# names that are not in the index: examples of saying so instead of inventing an answer
ABSTAIN = {
    "lookup_imoab_function": ["iMOAB_ComputeFluxDivergence", "iMOAB_WriteRestartFile",
                              "iMOAB_GetTimeStep", "iMOAB_RefineMesh"],
    "lookup_tool": ["mbrefine", "mbremap", "GenerateVoronoiMesh", "mbplot"],
}

QUESTIONS = {
    "imoab_function": ["What does the iMOAB function {key} do, and what are its arguments?",
                       "How do I call {key}? Give the signature and explain each argument.",
                       "Explain {key} from the iMOAB interface."],
    "imoab_calls": ["Where is {key} called in the E3SM code?",
                    "Which E3SM routines call {key}?",
                    "Show me call sites of {key} in E3SM."],
    # more call sites than one call returns: ask for as many as the answer will list
    "imoab_calls_some": ["Show me {n} call sites of {key} in E3SM.",
                         "Give {n} examples of where {key} is called in the E3SM code."],
    "tool": ["What does the {key} tool do and what options does it take?",
             "How do I use {key}? List its command line options.",
             "Where is {key} implemented, and what are its options?"],
    "driver_pair": ["How does {key} differ between the MOAB and MCT coupler drivers in E3SM?",
                    "Compare the driver-moab and driver-mct versions of {key}.",
                    "Does {key} exist in both E3SM coupler drivers, and which routines differ?"],
    "tool_list": ["Which {key} command line tools are indexed?",
                  "List the {key} tools in the knowledge base."],
    "lookup_imoab_function": ["What does the iMOAB function {key} do?",
                              "What are the arguments of {key}?"],
    "lookup_tool": ["What does the {key} tool do?",
                    "What options does {key} take?"],
}

SUITES = {"moab": "MOAB", "tempestremap": "TempestRemap"}


def chat_tools(tools: dict[str, Callable]) -> list[dict]:
    """The tool schemas in chat-completions layout, from the same specs the agents use."""
    return [{"type": "function",
             "function": {"name": s.name, "description": s.description, "parameters": s.parameters}}
            for s in tool_specs(tools)]


# link forms cited_urls does not read, so nothing has checked them against the tool results
_OTHER_LINK = re.compile(
    r"[a-z][a-z0-9+.-]*://\S*"  # another scheme, or http in capitals
    r"|\bwww\.\S+"
    r"|\b(?:[a-z0-9-]+\.)+(?:com|org|net|gov|edu|io)\b(?:/\S*)?"  # a host name without a scheme
    r"|\]\(\s*[^)\s][^)]*\)",  # a Markdown link to something else, e.g. a relative path
    re.IGNORECASE)


def ungrounded(record: dict) -> list[str]:
    """Links in the final answer that no tool message of the record contains, or that cannot be checked."""
    results = [m["content"] for m in record["messages"] if m["role"] == "tool"]
    answer = record["messages"][-1]["content"]
    bad = [url for url in cited_urls(answer) if not any(json.dumps(url) in content for content in results)]
    rest, end = [], 0
    for match in _URL.finditer(answer):
        if answer[match.end():match.end() + 1] in ("'", "(", "[", "<"):  # the link goes on past what was checked
            bad.append(answer[match.start():].split()[0])
        rest.append(answer[end:match.start()])
        end = match.end()
    rest.append(answer[end:])
    return bad + [m.group() for m in _OTHER_LINK.finditer(" ".join(rest))]


def _pick(options: list[str], example_id: str) -> str:
    # salted, so the wording is not tied to the split (which hashes the bare id)
    return options[int(hashlib.sha256(f"wording:{example_id}".encode()).hexdigest()[:8], 16) % len(options)]


def _names(items: list[str]) -> str:
    return ", ".join(f"`{i}`" for i in items) if items else "none"


def _imoab_function(p: dict) -> str:
    out = [f"`{p['name']}`: {p['brief']}" if p.get("brief") else f"`{p['name']}` is part of the iMOAB interface.",
           "", f"Signature: `{p['signature']}`"]
    if p.get("params"):
        out += ["", "Arguments:"]
        out += [f"- `{a['name']}` ({', '.join(x for x in (a.get('direction'), a.get('type')) if x)}): "
                f"{a.get('text', '')}".rstrip() for a in p["params"]]
    if p.get("conditional_params"):
        out += ["", f"Present only in some build configurations: {_names(p['conditional_params'])}."]
    if p.get("operations"):
        out += ["", f"Operations: {p['operations']}"]
    where = [f"It is declared at {p['url']}."]
    if p.get("doc_url"):
        where.append(f"Published documentation: {p['doc_url']}.")
    if p.get("fortran_doc_url"):
        where.append(f"Fortran interface: {p['fortran_doc_url']}.")
    out += ["", " ".join(where)]
    sites = p.get("call_sites") or {}
    if sites:
        out.append("Indexed call sites: " + ", ".join(f"{n} in {s}" for s, n in sorted(sites.items())) + ".")
    return "\n".join(out)


def _imoab_calls(p: dict) -> str:
    shown, total = p["calls"], p["total"]
    head = (f"`{p['function']}` is called {total} time{'s' if total != 1 else ''} "
            f"in the indexed {CALLS_SOURCE.upper()} code.")
    head += f" The first {len(shown)} call sites:" if len(shown) < total else " The call sites:"
    lines = [f"- [{c['path']}:{c['line']}]({c['url']})" + (f", in `{c['routine']}`" if c.get("routine") else "")
             + (f": `{c['text']}`" if c.get("text") else "") for c in shown]
    return "\n".join([head, ""] + lines)


def _option(o: dict) -> str:
    flags = " / ".join(f"`{f}`" for f in (o.get("flag"), o.get("short")) if f)
    notes = [str(o["type"])] if o.get("type") else []
    if o.get("positional"):
        notes.append("positional")
    if o.get("required"):
        notes.append("required")
    if o.get("default") not in (None, ""):
        notes.append(f"default {o['default']}")
    return f"- {flags}" + (f" ({', '.join(notes)})" if notes else "") + (f": {o['help']}" if o.get("help") else "")


def _tool(p: dict) -> str:
    suite = SUITES.get(p.get("suite"), p.get("suite") or "command line")
    out = [f"`{p['name']}` is a {suite} tool." + (f" {p['description']}" if p.get("description")
                                                else " The index has no description for it.")]
    if p.get("options"):
        out += ["", "Options:"] + [_option(o) for o in p["options"]]
    elif not p.get("options_parsed"):
        out += ["", "Its options could not be parsed from the source; read the implementation for them."]
    else:
        out += ["", "It declares no command line options."]
    where = f"It is implemented at [{p['path']}:{p['line']}]({p['url']})"
    if p.get("sources"):
        where += f", built from {_names(p['sources'])}"
    out += ["", where + "."]
    if p.get("condition"):
        out.append(f"Build condition: `{p['condition']}`.")
    if p.get("doc_url"):
        out.append(f"Documentation: {p['doc_url']}.")
    return "\n".join(out)


_STATUS = {"both": "in both drivers", "moab_only": "only in the MOAB driver", "mct_only": "only in the MCT driver"}


def _driver_pair(p: dict) -> str:
    moab = f"[{p.get('moab_path')}]({p.get('moab_url')}) ({p.get('moab_lines')} lines)"
    mct = f"[{p.get('mct_path')}]({p.get('mct_url')}) ({p.get('mct_lines')} lines)"
    calls = f"The MOAB version makes {p.get('imoab_calls', 0)} iMOAB calls."
    others = ""
    if p.get("other_matches"):
        others = "\n\nOther files with this name: " + ", ".join(
            f"`{o['path']}` ({_STATUS.get(o['status'], o['status'])})" for o in p["other_matches"]) + "."
    if p["status"] == "moab_only":
        return (f"`{p['name']}` exists only in the MOAB driver, at {moab}; it has no counterpart in driver-mct.\n\n"
                f"Its routines: {_names(p.get('routines_only_moab', []))}. {calls}{others}")
    if p["status"] == "mct_only":
        return (f"`{p['name']}` exists only in the MCT driver, at {mct}; it has no counterpart in driver-moab.\n\n"
                f"Its routines: {_names(p.get('routines_only_mct', []))}.{others}")
    return (f"`{p['name']}` exists in both coupler drivers: {moab} in the MOAB driver and {mct} in the MCT driver.\n\n"
            f"- Routines in both: {_names(p.get('routines_common', []))}\n"
            f"- Only in the MOAB version: {_names(p.get('routines_only_moab', []))}\n"
            f"- Only in the MCT version: {_names(p.get('routines_only_mct', []))}\n\n{calls}{others}")


def _tool_list(p: list) -> str:
    lines = [f"- [`{t['name']}`]({t['url']})" + (f": {t['description']}" if t.get("description") else "")
             + (f" (documentation: {t['doc_url']})" if t.get("doc_url") else "") for t in p]
    return "\n".join([f"The index has {len(p)} tools from this source:", ""] + lines)


def _unknown(kind: str, name: str) -> Callable:
    def compose(p: dict) -> str:
        text = f"The index has no {kind} named `{name}`."
        if p.get("suggestions"):
            text += f" The closest indexed names are {_names(p['suggestions'])}."
        return text
    return compose


def fact_examples(store: Store, domain: str, tools: dict[str, Callable],
                  max_chars: int = MAX_RESULT_CHARS) -> tuple[list[dict], Counter]:
    """One example per indexed fact and question template, and the reasons others were dropped."""
    plans = []  # (category, key, question wordings, tool, arguments, compose)
    functions = [f["key"] for f in store.list_facts("imoab_function", domain)]
    for name in functions:
        plans.append(("imoab_function", name, "imoab_function", "lookup_imoab_function", {"name": name},
                      _imoab_function))
    for name in functions:
        total = store.count_facts("imoab_call", name, domain).get(CALLS_SOURCE)
        if total:
            plans.append(("imoab_calls", name, "imoab_calls" if total <= CALLS_LIMIT else "imoab_calls_some",
                          "find_imoab_calls",
                          {"function": name, "source": CALLS_SOURCE, "limit": CALLS_LIMIT}, _imoab_calls))
    tool_facts = store.list_facts("tool", domain)
    for fact in tool_facts:
        plans.append(("tool", fact["key"], "tool", "lookup_tool", {"name": fact["key"]}, _tool))
    # a stem shared by several files is one question: compare_drivers answers with all of them
    for key in dict.fromkeys(f["key"] for f in store.list_facts("driver_pair", domain)):
        plans.append(("driver_pair", key, "driver_pair", "compare_drivers", {"name": key}, _driver_pair))
    for source in sorted({f["source"] for f in tool_facts}):
        plans.append(("tool_list", source, "tool_list", "list_tools", {"source": source}, _tool_list))
    for tool, names in ABSTAIN.items():
        kind = "iMOAB function" if tool == "lookup_imoab_function" else "tool"
        plans += [("abstain", name, tool, tool, {"name": name}, _unknown(kind, name)) for name in names]

    examples, dropped = [], Counter()
    per_id = Counter(f"tmpl-{category}-{key}" for category, key, *_ in plans)
    # a key indexed more than once: the lookup returns only one of the facts, so the answer could be about the other
    dropped["ambiguous_key"] = sum(n > 1 for n in per_id.values())
    for category, key, wording, tool, arguments, compose in plans:
        example_id = f"tmpl-{category}-{key}"
        if per_id[example_id] > 1:
            continue
        result = run_tool(tools, ToolCall("call_1", tool, arguments), Evidence(), max_chars)
        if result.is_error:
            dropped["tool_error"] += 1
            continue
        try:
            payload = json.loads(result.content)
        except ValueError:
            dropped["truncated"] += 1
            continue
        if (isinstance(payload, dict) and "error" in payload) != (category == "abstain"):
            dropped["unexpected_result"] += 1
            continue
        question = _pick(QUESTIONS[wording], example_id).format(
            key=SUITES.get(key, key) if category == "tool_list" else key, n=CALLS_LIMIT)
        record = {"id": example_id, "origin": "template", "category": category, "messages": [
            {"role": "system", "content": SINGLE_SYSTEM},
            {"role": "user", "content": question},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": tool, "arguments": arguments}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": result.content},
            {"role": "assistant", "content": compose(payload)},
        ]}
        cited = cited_urls(record["messages"][-1]["content"])
        if ungrounded(record) or (cited and category == "abstain"):
            dropped["ungrounded"] += 1
        elif not cited and category != "abstain":
            dropped["uncited"] += 1
        else:
            examples.append(record)
    return examples, +dropped


def trace_example(events: list, name: str) -> tuple[dict | None, str]:
    """One example from the events of a `kb ask --trace` run, or the reason it is not usable."""
    if not all(isinstance(e, dict) for e in events):
        return None, "malformed"
    answers = [e for e in events if e.get("event") == "answer"]
    if not answers:
        return None, "no_answer"
    answer = answers[0]
    if len(answers) > 1 or not all(isinstance(answer.get(k), str) for k in ("question", "text")):
        return None, "malformed"
    if answer.get("unverified"):
        return None, "unverified"
    if not answer.get("citations"):
        return None, "uncited"
    if answer.get("stopped") != "done":
        return None, "stopped"
    messages = [{"role": "system", "content": SINGLE_SYSTEM}, {"role": "user", "content": answer["question"]}]
    n = 0
    try:
        for i, event in enumerate(events):
            calls = event.get("tool_calls") if event.get("event") == "model" else None
            if not calls or event.get("role") not in ("agent", "researcher"):
                continue
            results = events[i + 1:i + 1 + len(calls)]
            if len(results) != len(calls) or any(r.get("event") != "tool" for r in results):
                return None, "malformed"
            request = {"role": "assistant", "content": event.get("text") or "", "tool_calls": []}
            replies = []
            for call, result in zip(calls, results):
                if call["name"] != result["name"] or not isinstance(call["arguments"], dict):
                    return None, "malformed"
                if result.get("is_error"):  # a call the tools refused is not one to learn
                    return None, "tool_error"
                n += 1
                request["tool_calls"].append({"id": f"call_{n}", "type": "function",
                                              "function": {"name": call["name"], "arguments": call["arguments"]}})
                replies.append({"role": "tool", "tool_call_id": f"call_{n}", "content": str(result["content"])})
            messages += [request] + replies
    except (KeyError, TypeError, AttributeError):
        return None, "malformed"
    messages.append({"role": "assistant", "content": answer["text"]})
    record = {"id": f"trace-{name}", "origin": "trace", "category": str(answer.get("mode") or "trace"),
              "messages": messages}
    if ungrounded(record):
        return None, "ungrounded"
    return record, ""


def norm_question(text: str) -> str:
    """The question in lower case with punctuation and spacing removed, for comparing questions."""
    return " ".join(re.sub(r"[^\w]+", " ", text.lower()).split())


def load_holdout(paths) -> set[str]:
    """Normalized questions of the given eval files; these never go into training data."""
    held = set()
    for path in paths:
        held.update(norm_question(item["question"]) for item in yaml.safe_load(Path(path).read_text()))
    return held


def load_holdout_terms(paths) -> set[str]:
    """Lower-case words of the questions, expected texts and reference answers of the given eval files.

    A template example about an entity named here is kept out of training too, so that an eval question is
    not answered by training on a differently worded question about the same function or tool.
    """
    terms = set()
    for path in paths:
        for item in yaml.safe_load(Path(path).read_text()):
            text = " ".join([item["question"], item.get("reference_answer") or ""] + list(item.get("expect_text") or []))
            terms.update(re.findall(r"\w+", text.lower()))
    return terms


ENTITY_CATEGORIES = ("imoab_function", "imoab_calls", "tool", "driver_pair")


def split_of(example_id: str) -> str:
    """About one example in ten is validation, decided by the id alone."""
    return "val" if int(hashlib.sha256(example_id.encode()).hexdigest()[:8], 16) % 10 == 0 else "train"


def build_dataset(store: Store, domain: str, tools: dict[str, Callable], traces=(), facts: bool = True,
                  holdout=(), holdout_terms=(), arguments: str = "string") -> tuple[list[dict], Counter]:
    """Finished records (templates first, then traces in the order given) and kept/dropped counts."""
    counts: Counter = Counter()
    candidates = []
    if facts:
        candidates, dropped = fact_examples(store, domain, tools)
        counts.update({f"dropped:{reason}": n for reason, n in dropped.items()})
    for path in traces:
        path = Path(path)
        try:
            events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        except (OSError, ValueError):
            counts["dropped:unreadable_trace"] += 1
            continue
        example, reason = trace_example(events, path.stem)
        if example:
            candidates.append(example)
        else:
            counts[f"dropped:{reason}"] += 1
    schemas = chat_tools(tools)
    records, ids, questions = [], set(), set()
    for example in candidates:
        question = norm_question(example["messages"][1]["content"])
        if question in holdout:
            counts["dropped:held_out"] += 1
            continue
        if (example["origin"] == "template" and example["category"] in ENTITY_CATEGORIES
                and example["id"].split("-", 2)[2].lower() in holdout_terms):
            counts["dropped:held_out_entity"] += 1
            continue
        if example["id"] in ids:
            counts["dropped:duplicate_id"] += 1
            continue
        if question in questions:  # would otherwise be able to land in both train and val
            counts["dropped:duplicate_question"] += 1
            continue
        ids.add(example["id"])
        questions.add(question)
        if arguments == "string":
            for message in example["messages"]:
                for call in message.get("tool_calls", []):
                    call["function"]["arguments"] = json.dumps(call["function"]["arguments"])
        records.append({"id": example["id"], "origin": example["origin"], "category": example["category"],
                        "split": split_of(example["id"]), "messages": example["messages"], "tools": schemas})
    # the id hash can leave a small category without a validation example: give it the one with the lowest hash
    for category in {r["category"] for r in records}:
        members = [r for r in records if r["category"] == category]
        if len(members) > 1 and not any(r["split"] == "val" for r in members):
            min(members, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())["split"] = "val"
    for record in records:
        counts[f"kept:{record['origin']}:{record['category']}"] += 1
    return records, counts


def write_jsonl(records: list[dict], path) -> None:
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
