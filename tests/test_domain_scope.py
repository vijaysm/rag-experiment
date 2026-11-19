"""Selecting one domain must scope retrieval to it; an eval item's own domain wins."""

from kb_assistant.chunking import Chunk
from kb_assistant.cli import main
from kb_assistant.store import Store


def _db(tmp_path):
    db = tmp_path / "kb.sqlite"
    s = Store(db)
    s.add_chunks([
        Chunk(domain="e3sm", source="E3SM", kind="doc", path="e3sm.md", title="E3SM",
              text="Remapping weights for coupling are generated offline with TempestRemap ncremap."),
        Chunk(domain="moab", source="MOAB", kind="doc", path="moab.md", title="MOAB",
              text="Remapping weights for coupling are generated online with mbtempest in MOAB."),
    ])
    s.db.commit()  # main() and run_eval read through their own connection
    return db


def _domain_yaml(tmp_path, name):
    f = tmp_path / f"{name}.yaml"
    f.write_text(f"name: {name}\ndescription: {name}\nsources: []\n")
    return str(f)


def test_search_is_scoped_to_the_single_selected_domain(tmp_path, capsys):
    db = _db(tmp_path)
    main(["--db", str(db), "--domain", _domain_yaml(tmp_path, "moab"), "search", "remapping weights coupling"])
    out = capsys.readouterr().out
    assert "moab.md" in out and "e3sm.md" not in out


def test_all_domains_selected_searches_everything(tmp_path, capsys):
    db = _db(tmp_path)
    main(["--db", str(db), "--domain", _domain_yaml(tmp_path, "moab"),
          "--domain", _domain_yaml(tmp_path, "e3sm"), "search", "remapping weights coupling"])
    out = capsys.readouterr().out
    assert "moab.md" in out and "e3sm.md" in out


def test_eval_item_domain_is_honoured(tmp_path, capsys):
    from kb_assistant.evaluate import run_eval

    db = _db(tmp_path)
    ev = tmp_path / "ev.yaml"
    ev.write_text("- id: x\n  question: remapping weights coupling generated\n  domain: e3sm\n"
                  "  expect_paths: [e3sm.md]\n")
    run_eval(Store(db), str(ev), k=1)
    assert "OK " in capsys.readouterr().out


def test_same_domain_given_twice_still_scopes(tmp_path, capsys):
    db = _db(tmp_path)
    m = _domain_yaml(tmp_path, "moab")
    main(["--db", str(db), "--domain", m, "--domain", m, "search", "remapping weights coupling"])
    out = capsys.readouterr().out
    assert "moab.md" in out and "e3sm.md" not in out
