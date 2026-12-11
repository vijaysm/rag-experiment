"""Eval items may hold numbers in expect_text (YAML loads `[128]` as an int)."""

from types import SimpleNamespace

from kb_assistant.evaluate import _ok


def _hit(text, path="DOC/1.md"):
    return SimpleNamespace(chunk=SimpleNamespace(text=text, path=path))


def test_numeric_expect_text_is_compared_as_text():
    assert _ok(_hit("use 128 MPI tasks per node"), {"expect_text": [128]})
    assert not _ok(_hit("use 64 MPI tasks per node"), {"expect_text": [128]})


def test_float_expect_text():
    assert _ok(_hit("dt = 1800.5 s"), {"expect_text": [1800.5]})


def test_eval_yaml_values_are_kept_as_written(tmp_path, capsys):
    """Unquoted 1.0e-3, 010, yes, 1_000 must match the text as written, not YAML's conversion."""
    from kb_assistant.chunking import Chunk
    from kb_assistant.evaluate import run_eval
    from kb_assistant.store import Store

    s = Store(tmp_path / "kb.sqlite")
    s.add_chunks([Chunk(domain="e3sm", source="E3SM", kind="doc", path="a.md", title="tolerances",
                        text="Set tol = 1.0e-3, ntasks 010, debug yes and 1_000 steps for the tolerance test.")])
    s.db.commit()
    ev = tmp_path / "ev.yaml"
    ev.write_text("- id: t\n  question: tolerance test steps\n"
                  "  expect_text: [1.0e-3, 010, yes, 1_000]\n")
    run_eval(Store(tmp_path / "kb.sqlite"), str(ev), k=3)
    assert "OK " in capsys.readouterr().out


def _page(text, sources, path="moab-online-remap/apply-weights.md"):
    return SimpleNamespace(chunk=SimpleNamespace(text=text, path=path, meta={"sources": sources}))


def test_knowledge_page_citing_expected_file_counts():
    from kb_assistant.evaluate import _match
    item = {"expect_paths": ["driver-moab/main/seq_map_mod.F90"], "expect_text": ["seq_map_map"]}
    page = _page("seq_map_map sends the fields to the intersection app",
                 ["e3sm:driver-moab/main/seq_map_mod.F90", "moab:src/moab/iMOAB.h"])
    assert _match(page, item) == "page"
    assert _match(_hit("seq_map_map applies", path="driver-moab/main/seq_map_mod.F90"), item) == "path"


def test_knowledge_page_needs_the_expected_text_and_file():
    from kb_assistant.evaluate import _match
    item = {"expect_paths": ["driver-moab/main/seq_map_mod.F90"], "expect_text": ["seq_map_map"]}
    assert _match(_page("normalization by norm8wt", ["e3sm:driver-moab/main/seq_map_mod.F90"]), item) is None
    assert _match(_page("seq_map_map is called", ["e3sm:driver-moab/main/prep_ocn_mod.F90"]), item) is None
