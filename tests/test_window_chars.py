"""Chunks are capped by characters as well as lines, without breaking line citations."""

from kb_assistant import chunking
from kb_assistant.chunking import _window, split_code, split_markdown


def _covered(spans, start, end):
    got = set()
    for s in spans:
        got.update(range(s.start, s.end + 1))
    return got == set(range(start, end + 1))


def _chars(lines, s):
    return sum(len(x) + 1 for x in lines[s.start - 1 : s.end])


def test_long_lines_are_windowed_by_characters():
    lines = ["x" * 500 for _ in range(40)]          # 40 lines, 20k chars, under MAX_LINES
    spans = _window(1, 40, "T", lines=lines)
    assert len(spans) > 1
    assert _covered(spans, 1, 40)
    assert all(_chars(lines, s) <= chunking.MAX_CHARS for s in spans)
    assert all(b.start > a.start for a, b in zip(spans, spans[1:]))   # always advances
    assert all(b.start <= a.end + 1 for a, b in zip(spans, spans[1:]))  # no gaps


def test_single_overlong_line_stays_whole():
    lines = ["short", "y" * (chunking.MAX_CHARS * 3), "short"]
    spans = _window(1, 3, "T", lines=lines)
    assert _covered(spans, 1, 3)
    assert any(s.start == s.end == 2 for s in spans)


def test_small_section_is_one_window():
    lines = ["a line"] * 10
    assert [(s.start, s.end) for s in _window(1, 10, "T", lines=lines)] == [(1, 10)]


def test_without_lines_old_line_windows_are_unchanged():
    spans = _window(1, 300, "T")
    assert spans[0].end - spans[0].start + 1 == chunking.MAX_LINES
    assert spans[1].start == chunking.MAX_LINES - chunking.OVERLAP + 1


def test_splitters_apply_the_character_cap():
    md = ["# Title"] + ["| col | " + "v" * 300 + " |" for _ in range(60)]
    assert all(_chars(md, s) <= chunking.MAX_CHARS or s.start == s.end for s in split_markdown(md, "doc"))
    code = ["      x = " + "1 + " * 120 for _ in range(60)]
    assert all(_chars(code, s) <= chunking.MAX_CHARS or s.start == s.end
               for s in split_code(code, "fortran", "f.F90"))


def test_prompt_shows_every_character_of_a_capped_chunk():
    """Retrieval scores whole chunks; the prompt must not cut a chunk the chunker allowed."""
    from types import SimpleNamespace

    from kb_assistant.llm import format_context

    text = "z" * (chunking.MAX_CHARS - 3) + "END"   # exactly the cap
    hit = SimpleNamespace(chunk=SimpleNamespace(title="T", cite="c", text=text))
    assert "END" in format_context([hit])


def test_no_window_lies_inside_the_previous_one():
    lines = ["a" * 98 for _ in range(40)] + ["b" * 2000] + ["c" * 98 for _ in range(5)]
    spans = _window(1, len(lines), "T", lines=lines)
    assert _covered(spans, 1, len(lines))
    assert all(b.end > a.end for a, b in zip(spans, spans[1:]))     # every window adds new lines
