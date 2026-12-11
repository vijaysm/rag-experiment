import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "finetune"))
import confluence_passages as cp  # noqa: E402


def _page(root: Path, space: str, pid: str, title: str, body: str, version: int = 3) -> None:
    d = root / space
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{pid}.md").write_text(
        f"---\nid: '{pid}'\ntitle: {title}\nspace_key: {space}\nurl: https://x/{pid}\n"
        f"version: {version}\n---\n{body}\n")


def test_split_pieces_respects_headings_and_size():
    lines = ["# A", "x" * 1500, "", "# B", "y" * 1500, "", "# C", "short"]
    pieces = cp.split_pieces(lines, max_chars=2000)
    assert all(len(p) <= 2000 for p in pieces)
    assert pieces[0].startswith("# A") and pieces[1].startswith("# B")
    assert "".join(pieces).count("x") == 1500 and "".join(pieces).count("y") == 1500


def test_long_paragraph_is_cut_at_lines():
    lines = ["# Big"] + [f"line {i} " + "z" * 90 for i in range(60)]
    pieces = cp.split_pieces(lines, max_chars=1000)
    assert len(pieces) > 5 and all(len(p) <= 1000 for p in pieces)


def test_build_keeps_public_technical_pages_only(tmp_path):
    body = "## Mapping files\n" + "Use ncremap to regrid output with conservative weights. " * 20
    _page(tmp_path, "DOC", "11", "Regridding with ncremap", body)
    _page(tmp_path, "DOC", "12", "2024-04-26 Tutorial Planning Meeting notes", body)
    _page(tmp_path, "IPD", "13", "MOAB driver internals", body)
    _page(tmp_path, "DOC", "14", "Stub", "too short")
    passages, skipped = cp.build(tmp_path)
    assert {p["group"] for p in passages} == {"confluence:11"}
    assert skipped == {"title": 1, "space": 1, "short": 1}
    p = passages[0]
    assert p["id"] == "C11-1" and p["license"] == cp.LICENSE and "remapping" in p["tags"]
    assert p["cite"].startswith("Regridding with ncremap (E3SM Confluence DOC, v3")


def test_split_is_by_page_and_stable():
    ids = [str(i) for i in range(1000)]
    ev = [i for i in ids if cp.is_eval(i, 15)]
    assert 100 < len(ev) < 200 and ev == [i for i in ids if cp.is_eval(i, 15)]


def test_manifest_round_trip_and_edit_detection(tmp_path):
    body = "## Steps\n" + "Run mbtempest with --order 2 to build the map. " * 30
    _page(tmp_path, "DOC", "21", "Offline remapping workflow with mbtempest", body)
    passages, _ = cp.build(tmp_path)
    man = tmp_path / "m.jsonl"
    man.write_text("".join(json.dumps(r) + "\n" for r in cp.manifest_rows(passages)))
    again = cp.from_manifest(tmp_path, man)
    assert [(p["id"], p["text"], p["split"]) for p in again] == \
        [(p["id"], p["text"], p["split"]) for p in passages]
    _page(tmp_path, "DOC", "21", "Offline remapping workflow with mbtempest", body + " Edited.", version=4)
    with pytest.raises(SystemExit, match="edited"):
        cp.from_manifest(tmp_path, man)
