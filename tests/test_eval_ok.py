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
