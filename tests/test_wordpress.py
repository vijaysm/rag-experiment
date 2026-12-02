"""WordPress (WXR) export -> Markdown snapshot -> chunks that cite the page permalink."""

from pathlib import Path

from kb_assistant.config import SourceConfig
from kb_assistant.ingest import wordpress as wp
from kb_assistant.store import Store

SITE = "https://sigma.mcs.anl.gov"


def _item(pid, title, path, ptype="post", status="publish", cats=(), body="", modified="2024-05-01 10:00:00"):
    cat_xml = "".join(
        f'<category domain="category" nicename="{c.lower()}"><![CDATA[{c}]]></category>' for c in cats)
    return f"""
  <item>
    <title><![CDATA[{title}]]></title>
    <link>{SITE}{path}</link>
    <dc:creator><![CDATA[admin]]></dc:creator>
    <content:encoded><![CDATA[{body}]]></content:encoded>
    <wp:post_id>{pid}</wp:post_id>
    <wp:post_date><![CDATA[2019-01-02 03:04:05]]></wp:post_date>
    <wp:post_modified><![CDATA[{modified}]]></wp:post_modified>
    <wp:status><![CDATA[{status}]]></wp:status>
    <wp:post_type><![CDATA[{ptype}]]></wp:post_type>
    {cat_xml}
  </item>"""


BUILD_BODY = """<!-- wp:paragraph -->
<p>MOAB needs <strong>HDF5</strong> for its native format.</p>
<!-- /wp:paragraph -->
[caption id="attachment_7" align="alignnone"]<img src="x.png" /> Build flow[/caption]
<h2>Configure</h2>
Run configure first.
Then make.

Second paragraph with array[i] and [indA] kept.
<pre>for (i = 0; i < n; ++i)
  conn[i] = verts[i];</pre>
[foogallery id="12"]
<h2>Known issues</h2>
<ul><li>needs zlib and a parallel HDF5 build on Cray systems</li></ul>"""


def _wxr(tmp_path: Path, *items: str) -> Path:
    xml = f"""<?xml version="1.0" encoding="UTF-8" ?>
<rss version="2.0"
  xmlns:excerpt="http://wordpress.org/export/1.2/excerpt/"
  xmlns:content="http://purl.org/rss/1.0/modules/content/"
  xmlns:wfw="http://wellformedweb.org/CommentAPI/"
  xmlns:dc="http://purl.org/dc/elements/1.1/"
  xmlns:wp="http://wordpress.org/export/1.2/">
<channel>
  <title>SIGMA</title>
  <link>{SITE}</link>
  <wp:base_blog_url>{SITE}</wp:base_blog_url>
  {''.join(items)}
</channel>
</rss>"""
    p = tmp_path / "export.xml"
    p.write_text(xml)
    return p


def _all_items():
    return (
        _item(1, "Building MOAB", "/moab/building-moab/", cats=["MOAB"], body=BUILD_BODY),
        _item(2, "What is CGM ?", "/cgm/what-is-cgm/", cats=["CGM"], body="<p>CGM is a geometry library.</p>"),
        _item(3, "SIGMA Release 1.3", "/cgm/sigma-release-1-3/", cats=["CGM", "MOAB", "News"],
              body="<p>This release ships MOAB 5.0 and CGM 15 with new remapping tools.</p>"),
        _item(4, "Featured: RGG and Kitware", "/news/featured-rgg/", cats=["News", "RGG"], body="<p>RGG GUI.</p>"),
        _item(5, "Welcome", "/news/welcome/", cats=["News"], body="<p>Welcome to the SIGMA site for scalable mesh and geometry tools.</p>"),
        _item(6, "Draft MOAB post", "/moab/draft/", status="draft", cats=["MOAB"], body="<p>draft text</p>"),
        _item(7, "Private post", "/moab/private/", status="private", cats=["MOAB"], body="<p>secret</p>"),
        _item(8, "logo", "/logo/", ptype="attachment", status="inherit"),
        _item(9, "Menu", "/menu/", ptype="nav_menu_item"),
        _item(10, "Publications", "/publications/", ptype="page", body="<p>Tautges et al., MOAB: a mesh-oriented database, SAND2004-1592, 2004.</p>"),
        _item(11, "Team", "/team/", ptype="page", body="<p>People.</p>"),
        _item(12, "ATPESC 2016", "/moab-library/atpesc2016/", ptype="page", body="<p>Hands-on MOAB tutorial at ATPESC 2016 with mesh examples.</p>"),
    )


SELECT = {
    "pages": ["/publications/", "/moab-library/"],
    "categories_always": ["MOAB", "E3SM"],
    "categories_any": ["SIGMA", "News", "Release"],
    "categories_none": ["CGM", "Lasso", "Meshkit", "RGG"],
}


def _src(root: Path, **opts) -> SourceConfig:
    options = {**SELECT, "license": "project-authorized", "license_tier": "train",
               "license_note": "authorized by the project lead"} | opts
    return SourceConfig(name="sigma-wordpress", type="wordpress", local_path=root,
                        url=SITE, acl_group="public", options=options)


def test_parse_keeps_only_published_pages_and_posts(tmp_path):
    items = wp.parse_wxr(_wxr(tmp_path, *_all_items()))
    ids = {i["id"] for i in items}
    assert ids == {"1", "2", "3", "4", "5", "10", "11", "12"}
    b = next(i for i in items if i["id"] == "1")
    assert b["url"] == f"{SITE}/moab/building-moab/"
    assert b["type"] == "post" and b["categories"] == ["MOAB"]
    assert b["modified"] == "2024-05-01 10:00:00"


def test_selection_rules():
    sel = lambda **k: wp.selected({"type": "post", "url": SITE + "/x/", "categories": []} | k, SELECT)  # noqa: E731
    assert sel(categories=["MOAB"])
    assert sel(categories=["CGM", "MOAB", "News"])          # MOAB wins over CGM
    assert sel(categories=["News"])
    assert not sel(categories=["News", "RGG"])               # other-library news
    assert not sel(categories=["CGM"])
    assert not sel(categories=[])
    page = lambda path: wp.selected({"type": "page", "url": SITE + path, "categories": []}, SELECT)  # noqa: E731
    assert page("/publications/") and page("/moab-library/atpesc2016/")
    assert not page("/team/")
    assert page("/") is False                                 # prefix "/" is not implied


def test_clean_html_keeps_code_and_paragraphs():
    md = wp.wp_to_markdown(BUILD_BODY, SITE)
    assert "wp:paragraph" not in md
    assert "[caption" not in md and "[/caption]" not in md and "Build flow" in md
    assert "[foogallery" not in md
    assert "array[i] and [indA] kept" in md                   # prose brackets are not shortcodes
    assert "conn[i] = verts[i];" in md                        # code is untouched
    assert "Run configure first.\nThen make." in md or "Run configure first.  \nThen make." in md
    assert "\n\nSecond paragraph" in md                       # blank line = new paragraph
    assert "## Configure" in md and "## Known issues" in md
    assert "**HDF5**" in md


def test_import_writes_citable_snapshot_and_skips_unchanged(tmp_path):
    root = tmp_path / "snap"
    xml = _wxr(tmp_path, *_all_items())
    stats = wp.import_wxr(_src(root), xml)
    assert stats == {"items": 8, "selected": 5, "written": 5, "unchanged": 0}
    files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*.md"))
    assert files == ["page/10.md", "page/12.md", "post/1.md", "post/3.md", "post/5.md"]
    meta, body, _ = wp.read_page(root / "post/1.md")
    assert meta["url"] == f"{SITE}/moab/building-moab/"
    assert meta["license"] == "project-authorized" and meta["license_tier"] == "train"
    assert meta["license_note"] == "authorized by the project lead"
    assert meta["site"] == "SIGMA" and meta["modified"] == "2024-05-01 10:00:00"
    assert wp.import_wxr(_src(root), xml) == {"items": 8, "selected": 5, "written": 0, "unchanged": 5}


def test_import_removes_pages_that_left_the_selection(tmp_path):
    root = tmp_path / "snap"
    wp.import_wxr(_src(root), _wxr(tmp_path, *_all_items()))
    narrower = SELECT | {"pages": ["/publications/"]}
    stats = wp.import_wxr(_src(root, **narrower), _wxr(tmp_path, *_all_items()))
    assert stats["removed"] == 1
    assert not (root / "page/12.md").exists()


def test_every_chunk_is_citable_and_carries_license(tmp_path):
    root = tmp_path / "snap"
    wp.import_wxr(_src(root), _wxr(tmp_path, *_all_items()))
    chunks = list(wp.ingest_wordpress(_src(root), "moab"))
    assert chunks
    for c in chunks:
        assert c.url.startswith(SITE + "/")
        assert c.meta["citation"].startswith("SIGMA ")
        assert c.meta["license_tier"] == "train" and c.meta["license"] == "project-authorized"
        assert c.acl_group == "public" and c.kind == "doc"
    sections = {c.title for c in chunks if c.path == "post/1.md"}
    assert "SIGMA: Building MOAB > Known issues" in sections


def test_pipeline_indexes_wordpress_source(tmp_path):
    from kb_assistant.config import DomainConfig
    from kb_assistant.pipeline import ingest_domain

    root = tmp_path / "snap"
    wp.import_wxr(_src(root), _wxr(tmp_path, *_all_items()))
    store = Store(tmp_path / "kb.db")
    report = ingest_domain(DomainConfig("moab", "", [_src(root)], {}), store)
    assert report["sources"]["sigma-wordpress"]["chunks"] >= 5
    hits = store.search("HDF5 native format", k=3, acl_groups=["public"])
    assert hits and hits[0].chunk.url == f"{SITE}/moab/building-moab/"


def test_cli_import_and_list(tmp_path, capsys):
    from kb_assistant.cli import main

    dom = tmp_path / "moab.yaml"
    dom.write_text(f"""name: moab
description: test
sources:
  - name: sigma-wordpress
    type: wordpress
    url: {SITE}
    local_path: {tmp_path / 'snap'}
    pages: ["/publications/"]
    categories_always: [MOAB]
    license: project-authorized
    license_tier: train
""")
    xml = _wxr(tmp_path, *_all_items())
    base = ["--db", str(tmp_path / "kb.db"), "--domain", str(dom), "wordpress"]
    assert main([*base, "import"]) == 1                      # --file is required
    assert main([*base, "import", "--file", str(xml)]) == 0
    assert "'selected': 3" in capsys.readouterr().out       # posts 1, 3 and page 10
    assert main([*base, "list"]) == 0
    out = capsys.readouterr().out
    assert 'SIGMA post: "Building MOAB" (modified 2024-05-01)' in out
    assert f"{SITE}/publications/" in out


MIXED_MD = """Intro paragraph about the release.

1. Common Geometry Module (CGM) - Version 16.0
1. Mesh Oriented datABase (MOAB) - Version 5.0.0
1. MeshKit library (MeshKit) - Version 1.5.0
   - nested MeshKit detail
1. Mesquite now ships with MOAB

# CGM Version 16.0
CGM drops CUBIT support.
## A. Features
- CGM feature
# MOAB Version 5.0.0
## A. Features
- PR #44: build MOAB with CGM
- Eigen3 support
# MeshKit Version 1.5.0
MeshKit notes.
```
# not a heading: CGM inside code
```
"""


def test_filter_topics_drops_other_library_sections_and_items():
    md = wp.filter_topics(MIXED_MD, drop=["CGM", "MeshKit", "Lasso"], keep=["MOAB"])
    assert "Intro paragraph" in md
    assert "Common Geometry Module" not in md and "MeshKit library" not in md
    assert "nested MeshKit detail" not in md                 # children of a dropped item go too
    assert "Mesh Oriented datABase (MOAB)" in md and "Mesquite now ships with MOAB" in md
    assert "# CGM Version" not in md and "CUBIT" not in md and "CGM feature" not in md
    assert "# MOAB Version 5.0.0" in md and "## A. Features" in md
    assert "PR #44: build MOAB with CGM" in md               # names MOAB, so kept
    assert "Eigen3 support" in md
    assert "MeshKit notes" not in md and "CGM inside code" not in md


def test_filter_topics_keeps_code_blocks_in_kept_sections():
    md = "## Build\n```\n# CGM comment in a shell script\n- CGM\n```\nafter"
    assert wp.filter_topics(md, drop=["CGM"], keep=["MOAB"]) == md


def test_filter_topics_noop_without_drop_list():
    assert wp.filter_topics(MIXED_MD, drop=[], keep=[]) == MIXED_MD


def test_import_applies_topic_filter(tmp_path):
    root = tmp_path / "snap"
    body = "<h1>CGM Version 16</h1><p>CGM drops CUBIT.</p><h1>MOAB Version 5</h1><p>MOAB adds Eigen3 support.</p>"
    xml = _wxr(tmp_path, _item(1, "SIGMA Release 1.3", "/cgm/r13/", cats=["CGM", "MOAB"], body=body))
    wp.import_wxr(_src(root, drop_topics=["CGM"], keep_topics=["MOAB"]), xml)
    _, lines, _ = wp.read_page(root / "post/1.md")
    text = "\n".join(lines)
    assert "Eigen3" in text and "CUBIT" not in text


def test_filter_topics_bold_labels_and_paragraphs():
    md = """## Citing SIGMA tools

**CGM**

```
@article{cgm, title = {CGM}}
```

**MOAB**

```
@techreport{moab, title = {MOAB}}
```

**Meshkit**

```
@article{meshkit}
```

## Selected proceedings

- MOAB paper one.
-

E. VanderZee, "Open-source advancing front surface meshing for MeshKit", IMR 2016.

MOAB can read geometry
when built with CGM.

- MOAB paper two."""
    out = wp.filter_topics(md, drop=["CGM", "MeshKit"], keep=["MOAB"])
    assert "@article{cgm" not in out and "**CGM**" not in out
    assert "@article{meshkit" not in out and "**Meshkit**" not in out
    assert "**MOAB**" in out and "@techreport{moab" in out
    assert "## Selected proceedings" in out                    # a real heading ends the bold block
    assert "VanderZee" not in out                              # off-topic paragraph
    assert "MOAB can read geometry\nwhen built with CGM." in out  # on-topic paragraph, kept whole
    assert "MOAB paper one." in out and "MOAB paper two." in out
