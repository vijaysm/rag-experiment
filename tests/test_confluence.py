"""Confluence snapshot -> chunks keep page URL, title, space and version for citation."""

from pathlib import Path

from kb_assistant.chunking import Chunk
from kb_assistant.config import SourceConfig
from kb_assistant.ingest import confluence as cfl
from kb_assistant.store import Store

WIKI = "https://e3sm.atlassian.net/wiki"

VIEW_HTML = """
<p>MOAB is needed when <code>COMP_INTERFACE=moab</code>.</p>
<h2>Build on Chrysalis</h2>
<p>Load modules then configure:</p>
<pre>module load cmake
./configure --with-mpi</pre>
<ul><li>needs <strong>HDF5</strong></li><li>see <a href="/wiki/spaces/DOC/pages/1">Coupler</a></li></ul>
<h2>Known issues</h2>
<table><tr><th>Machine</th><th>Issue</th></tr><tr><td>Aurora</td><td>use oneapi</td></tr></table>
"""

API_PAGE = {
    "id": "4019814452",
    "title": "Installing MOAB for E3SM",
    "space": {"key": "DOC", "name": "E3SM Documentation"},
    "version": {"number": 41, "when": "2026-07-22T10:00:00.000Z"},
    "ancestors": [{"title": "E3SM Documentation Home"}, {"title": "Development Reference"}],
    "metadata": {"labels": {"results": [{"name": "moab"}]}},
    "body": {"view": {"value": VIEW_HTML}},
    "_links": {"webui": "/spaces/DOC/pages/4019814452/Installing+MOAB+for+E3SM"},
}


def _src(root: Path, **opts) -> SourceConfig:
    return SourceConfig(name="e3sm-confluence", type="confluence", local_path=root,
                        url=WIKI, acl_group="e3sm-internal", options=opts)


def test_html_to_markdown_keeps_structure():
    md = cfl.html_to_markdown(VIEW_HTML, WIKI)
    assert "## Build on Chrysalis" in md
    assert "```\nmodule load cmake\n./configure --with-mpi\n```" in md
    assert "- needs **HDF5**" in md
    assert "[Coupler](https://e3sm.atlassian.net/wiki/spaces/DOC/pages/1)" in md
    assert "| Aurora | use oneapi |" in md
    assert "`COMP_INTERFACE=moab`" in md


def test_api_page_round_trips_through_snapshot(tmp_path):
    meta, body = cfl.page_from_api(API_PAGE, WIKI)
    assert meta["url"] == f"{WIKI}/spaces/DOC/pages/4019814452/Installing+MOAB+for+E3SM"
    path = cfl.write_page(tmp_path, meta, body)
    assert path == tmp_path / "DOC" / "4019814452.md"
    back, lines, first = cfl.read_page(path)
    assert back == meta
    assert path.read_text().splitlines()[first - 1] == lines[0]
    assert cfl.snapshot_version(tmp_path, "DOC", "4019814452") == 41


def test_every_chunk_is_citable(tmp_path):
    meta, body = cfl.page_from_api(API_PAGE, WIKI)
    path = cfl.write_page(tmp_path, meta, body)
    chunks = list(cfl.ingest_confluence(_src(tmp_path), "e3sm"))
    assert len(chunks) >= 2
    file_lines = path.read_text().splitlines()
    for c in chunks:
        assert c.kind == "wiki" and c.acl_group == "e3sm-internal"
        assert c.url == meta["url"]
        assert c.version == "v41"
        assert c.meta["page_id"] == "4019814452" and c.meta["space_key"] == "DOC"
        assert c.cite.startswith('Confluence DOC: "Installing MOAB for E3SM" (v41, 2026-07-22)')
        assert "Development Reference > Installing MOAB for E3SM" in c.title
        # line numbers point into the snapshot file itself
        assert "\n".join(file_lines[c.start_line - 1 : c.end_line]).strip() == c.text
    build = next(c for c in chunks if "Build on Chrysalis" in c.title)
    assert 'section "Build on Chrysalis"' in build.cite
    assert "./configure" in build.text


def test_pages_without_citation_metadata_are_skipped(tmp_path):
    (tmp_path / "DOC").mkdir()
    (tmp_path / "DOC" / "1.md").write_text("# no front matter\n\nsome text that is long enough to index\n")
    assert list(cfl.ingest_confluence(_src(tmp_path), "e3sm")) == []


def test_space_filter(tmp_path):
    meta, body = cfl.page_from_api(API_PAGE, WIKI)
    cfl.write_page(tmp_path, meta, body)
    assert list(cfl.ingest_confluence(_src(tmp_path, spaces=["ET"]), "e3sm")) == []


def test_fetch_paginates_and_skips_unchanged(tmp_path, monkeypatch):
    second = {**API_PAGE, "id": "2", "title": "Second", "_links": {"webui": "/spaces/DOC/pages/2"}}
    pages = {
        "first": {"results": [API_PAGE], "_links": {"next": "/rest/api/content/search?cursor=abc"}},
        "abc": {"results": [second], "_links": {}},
    }
    calls = []

    def fake_get(url, headers, tries=4):
        calls.append(url)
        return pages["abc"] if "cursor=abc" in url else pages["first"]

    monkeypatch.setattr(cfl, "_get", fake_get)
    src = _src(tmp_path, spaces=["DOC"])
    assert cfl.fetch_confluence(src) == {"seen": 2, "written": 2, "unchanged": 0}
    assert calls[1] == f"{WIKI}/rest/api/content/search?cursor=abc"
    assert 'space+in+%28%22DOC%22%29' in calls[0]
    assert cfl.fetch_confluence(src) == {"seen": 2, "written": 0, "unchanged": 2}


def test_next_url_handles_context_path():
    assert cfl.next_url(WIKI, "/rest/api/x?c=1") == f"{WIKI}/rest/api/x?c=1"
    assert cfl.next_url(WIKI, "/wiki/rest/api/x") == f"{WIKI}/rest/api/x"
    assert cfl.next_url("https://confluence.example.org", "/rest/api/x") == "https://confluence.example.org/rest/api/x"
    assert cfl.next_url(WIKI, None) is None


def test_pipeline_indexes_confluence_and_respects_acl(tmp_path):
    from kb_assistant.config import DomainConfig
    from kb_assistant.pipeline import ingest_domain

    snap = tmp_path / "snap"
    meta, body = cfl.page_from_api(API_PAGE, WIKI)
    cfl.write_page(snap, meta, body)
    store = Store(tmp_path / "kb.sqlite")
    report = ingest_domain(DomainConfig("e3sm", "", [_src(snap)], {}), store)
    assert report["sources"]["e3sm-confluence"]["chunks"] >= 2
    hits = store.search("configure MOAB Chrysalis", k=3, acl_groups=["e3sm-internal"])
    assert hits and isinstance(hits[0].chunk, Chunk)
    assert hits[0].chunk.url.startswith(WIKI) and hits[0].chunk.meta["citation"]
    assert store.search("configure MOAB Chrysalis", k=3, acl_groups=["public"]) == []


def test_mcp_page_is_unescaped_and_citable(tmp_path):
    mcp = {"data": {"id": "932380820", "title": "Offline remapping workflow with mbtempest",
                    "spaceId": "1931641273",
                    "body": {"format": "markdown",
                             "value": "Set MOAB\\_ROOT in config\\_machines.xml\n```\nkeep\\_escape\n```"},
                    "metadata": {"version": {"number": 53, "createdAt": "2021-10-02T16:34:41.816Z"}}}}
    meta, body = cfl.page_from_mcp(mcp, WIKI, {"1931641273": ("DOC", "E3SM Documentation")})
    assert meta["url"] == f"{WIKI}/spaces/DOC/pages/932380820"
    assert meta["space_key"] == "DOC" and meta["version"] == 53
    assert "MOAB_ROOT in config_machines.xml" in body
    assert "keep\\_escape" in body  # code blocks are left verbatim


def test_same_page_in_two_domains_is_one_hit(tmp_path):
    from kb_assistant.config import DomainConfig
    from kb_assistant.pipeline import ingest_domain

    snap = tmp_path / "snap"
    meta, body = cfl.page_from_api(API_PAGE, WIKI)
    cfl.write_page(snap, meta, body)
    store = Store(tmp_path / "kb.sqlite")
    ingest_domain(DomainConfig("e3sm", "", [_src(snap)], {}), store)
    moab = SourceConfig(name="moab-confluence", type="confluence", local_path=snap,
                        url=WIKI, acl_group="e3sm-internal")
    ingest_domain(DomainConfig("moab", "", [moab], {}), store)
    hits = store.search("configure MOAB Chrysalis modules", k=5, acl_groups=["e3sm-internal"])
    keys = [(h.chunk.url, h.chunk.start_line) for h in hits]
    assert len(keys) == len(set(keys))
