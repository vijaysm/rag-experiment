"""License handling, curated references, PDF download fallbacks, and the paper corpus (offline)."""

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

from kb_assistant.config import SourceConfig
from kb_assistant.ingest import oa
from kb_assistant.ingest import publications as pub
from kb_assistant.store import Store

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "finetune"))


def tiny_pdf(text: str) -> bytes:
    """A valid one-page PDF with `text`, written without any PDF library."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offs = bytearray(b"%PDF-1.4\n"), []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offs)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


class Licenses(unittest.TestCase):
    def test_normalize(self):
        cases = {
            "CC-BY-4.0": "cc-by",
            "http://creativecommons.org/licenses/by/4.0/": "cc-by",
            "https://creativecommons.org/licenses/by-nc-nd/4.0/": "cc-by-nc-nd",
            "CC BY-NC-ND": "cc-by-nc-nd",
            "cc-by-nc": "cc-by-nc",
            "http://creativecommons.org/publicdomain/zero/1.0/": "cc0",
            "public-domain": "public-domain",
            "arXiv.org perpetual, non-exclusive license": "arxiv-nonexclusive",
            "OSTI DOE public access accepted manuscript": "doe-public-access",
            "free-to-read": "free-to-read",
            "": "unknown",
            None: "unknown",
            "http://www.elsevier.com/tdm/userlicense/1.0/": "unknown",
        }
        for raw, want in cases.items():
            self.assertEqual(oa.normalize_license(raw), want, raw)

    def test_tiers(self):
        self.assertEqual(oa.license_tier("CC-BY-4.0"), "train")
        self.assertEqual(oa.license_tier("cc0"), "train")
        self.assertEqual(oa.license_tier("cc-by-nc-nd"), "index")
        self.assertEqual(oa.license_tier("doe-public-access"), "index")
        self.assertEqual(oa.license_tier(""), "metadata")
        self.assertEqual(oa.license_tier("unknown"), "metadata")

    def test_crossref_and_unpaywall_records(self):
        cr = oa.paper_from_crossref({
            "DOI": "10.5194/GMD-13-2355-2020", "title": ["Improving climate model coupling"],
            "author": [{"given": "Vijay", "family": "Mahadevan"}, {"family": "Jacob"}],
            "container-title": ["Geoscientific Model Development"],
            "published": {"date-parts": [[2020, 5, 26]]},
            "license": [{"URL": "https://creativecommons.org/licenses/by/4.0/", "content-version": "vor"}],
            "link": [{"URL": "https://gmd.copernicus.org/x.pdf", "content-type": "application/pdf"}],
            "abstract": "<jats:p>We describe MOAB.</jats:p>"})
        self.assertEqual(cr["doi"], "10.5194/gmd-13-2355-2020")
        self.assertEqual(cr["license"], "cc-by")
        self.assertEqual(cr["year"], 2020)
        self.assertEqual(cr["authors"], ["Vijay Mahadevan", "Jacob"])
        self.assertEqual(cr["abstract"], "We describe MOAB.")
        self.assertEqual(cr["alt_pdf_urls"], ["https://gmd.copernicus.org/x.pdf"])
        up = oa.oa_from_unpaywall({"oa_status": "hybrid", "best_oa_location": {
            "url_for_pdf": "https://a/b.pdf", "license": "cc-by-nc-nd"},
            "oa_locations": [{"url_for_pdf": "https://a/b.pdf"}, {"url_for_pdf": "https://osti/c.pdf"}]})
        self.assertEqual(up["license"], "cc-by-nc-nd")
        self.assertEqual(up["alt_pdf_urls"], ["https://osti/c.pdf"])

    def test_title_matches(self):
        t = "Improving climate model coupling through a complete mesh representation"
        self.assertTrue(oa.title_matches(t, "Geosci. Model Dev. ... Improving climate model cou- pling "
                                            "through a complete mesh repre sentation: a case study"))
        self.assertFalse(oa.title_matches(t, "Final Report for DOE Award DE-FC02-07ER64340. CESM1 coupler"))

    def test_pdf_candidates(self):
        c = oa.pdf_candidates({"doi": "10.5194/gmd-13-2355-2020", "osti_id": "1630785",
                               "pdf_url": "https://x/y.pdf"})
        self.assertEqual(c, ["https://x/y.pdf", "https://www.osti.gov/servlets/purl/1630785",
                             "https://gmd.copernicus.org/articles/13/2355/2020/gmd-13-2355-2020.pdf"])
        self.assertIn("https://agupubs.onlinelibrary.wiley.com/doi/pdfdirect/10.1029/2018ms001603",
                      oa.pdf_candidates({"doi": "10.1029/2018ms001603"}))
        self.assertEqual(oa.pdf_candidates({"arxiv": "2101.00001"}), ["https://arxiv.org/pdf/2101.00001"])


class Corpus(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.cat = self.dir / "e3sm.jsonl"
        self.refs = self.dir / "refs.yaml"
        self.refs.write_text(
            "- doi: https://doi.org/10.5194/GMD-13-2355-2020\n"
            "  title: Improving climate model coupling through a complete mesh representation\n"
            "  authors: [Vijay Mahadevan, Iulian Grindeanu, Robert Jacob, Jason Sarich]\n"
            "  year: 2020\n  venue: Geoscientific Model Development\n  license: CC-BY-4.0\n"
            "  topics: [MOAB, coupler]\n  osti_id: '999'\n"
            "- doi: 10.1029/2018MS001603\n"
            "  title: The DOE E3SM Coupled Model Version 1\n"
            "  authors: Golaz, J.-C.; Caldwell, P. M.\n"
            "  year: 2019\n  venue: JAMES\n  license: CC BY-NC-ND\n"
            "- title: A paywalled paper\n  year: 2001\n  license: ''\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_seed_overrides_unknown_license_and_keeps_abstract(self):
        pub.merge_into_catalog(self.cat, [{"doi": "10.5194/gmd-13-2355-2020", "title": "old title",
                                           "abstract": "From OpenAlex.", "license": ""}])
        refs = pub.load_references(self.refs)
        self.assertEqual(refs[0]["doi"], "10.5194/gmd-13-2355-2020")
        self.assertEqual(refs[1]["authors"], ["Golaz, J.-C.", "Caldwell, P. M."])
        self.assertEqual([r["license"] for r in refs], ["cc-by", "cc-by-nc-nd", "unknown"])
        added, updated = pub.merge_into_catalog(self.cat, refs, prefer_new=True)
        self.assertEqual((added, updated), (2, 1))
        p = pub.load_catalog(self.cat)[0]
        self.assertEqual(p["license"], "cc-by")
        self.assertEqual(p["abstract"], "From OpenAlex.")
        self.assertTrue(p["title"].startswith("Improving"))
        bib = pub.to_bibtex(pub.load_catalog(self.cat))
        self.assertIn("@article{mahadevan2020,", bib)
        self.assertIn("License: cc-by", bib)

    def test_download_respects_license_and_falls_back(self):
        pub.merge_into_catalog(self.cat, pub.load_references(self.refs))
        calls = []

        def fetch(url):
            calls.append(url)
            if "osti" in url:  # repository link to some other document
                return tiny_pdf("Final report for an unrelated award " * 10)
            if "copernicus" in url:
                return tiny_pdf("Improving climate model coupling through a complete mesh representation " * 3)
            if "wiley" in url:
                return b"<html>paywall</html>"
            raise OSError("blocked")

        n = pub.download_pdfs(self.cat, self.dir / "pdfs", tiers=("train",), fetch=fetch)
        self.assertEqual(n, 1)
        self.assertFalse(any("wiley" in u for u in calls))  # NC-ND paper not in "train" tier
        self.assertTrue(any("osti" in u for u in calls))      # tried, rejected on title, fell through
        moab = pub.load_catalog(self.cat)[0]
        self.assertTrue(moab["pdf_source_url"].endswith("gmd-13-2355-2020.pdf"))
        self.assertEqual(len(moab["pdf_sha256"]), 64)
        n = pub.download_pdfs(self.cat, self.dir / "pdfs", tiers=("train", "index"), fetch=fetch)
        self.assertEqual(n, 0)
        self.assertIn("not a PDF", pub.load_catalog(self.cat)[1]["pdf_error"])

    def test_ingest_gates_fulltext_by_license_and_builds_corpus(self):
        pub.merge_into_catalog(self.cat, pub.load_references(self.refs))
        papers = pub.load_catalog(self.cat)
        body = ("The MOAB coupler in E3SM replaces MCT and computes remapping weights online "
                "with TempestRemap on the fly. ") * 6
        for p in papers[:2]:
            t = self.dir / f"{len(p['title'])}.txt"
            t.write_text(f"{body}\f{body}")
            p["text_path"] = str(t)
        self.cat.write_text("".join(json.dumps(p) + "\n" for p in papers))

        src = SourceConfig(name="e3sm-papers", type="publications", local_path=self.cat)
        chunks = list(pub.ingest_publications(src, "e3sm"))
        pages = [c for c in chunks if c.meta.get("part")]
        self.assertEqual(len(chunks), 3 + 4)  # 3 abstracts + 2 pages for each of 2 open papers
        self.assertEqual({c.meta["license_tier"] for c in pages}, {"train", "index"})
        self.assertIn("part 2", pages[1].cite)

        src.options["fulltext_tiers"] = ["train"]
        self.assertEqual(len(list(pub.ingest_publications(src, "e3sm"))), 3 + 2)

        db = self.dir / "kb.sqlite"
        store = Store(str(db))
        store.add_chunks(chunks)
        store.commit()
        import build_paper_corpus as bpc

        out = self.dir / "sft"
        self.assertEqual(bpc.main(["--db", str(db), "--out", str(out)]), 0)
        rows = [json.loads(x) for x in (out / "papers_cpt.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 2)  # only the CC BY paper's pages
        self.assertTrue(rows[0]["text"].startswith("Source: Vijay Mahadevan et al. (2020)"))
        self.assertIn("(part 1)", rows[0]["text"].split("\n")[0])
        self.assertEqual(rows[0]["meta"]["license"], "cc-by")
        self.assertIn("10.5194/gmd-13-2355-2020", (out / "papers_manifest.csv").read_text())

    def test_qa_generation_with_mock_model(self):
        import os

        import build_paper_corpus as bpc

        self.assertEqual(bpc.parse_qa('Sure! [{"question": "Q?", "answer": "A."}]'),
                         [{"question": "Q?", "answer": "A."}])
        self.assertEqual(bpc.parse_qa("no json"), [])
        self.assertTrue(bpc.is_backmatter("References\nSmith (2001). doi:1"))
        os.environ["KB_LLM_URL"] = "mock"
        try:
            pub.merge_into_catalog(self.cat, pub.load_references(self.refs)[:1])
            src = SourceConfig(name="p", type="publications", local_path=self.cat)
            t = self.dir / "t.txt"
            t.write_text(("MOAB stores meshes as entity sets. " * 20 + "\f") * 3)
            papers = pub.load_catalog(self.cat)
            papers[0]["text_path"] = str(t)
            self.cat.write_text(json.dumps(papers[0]) + "\n")
            db = self.dir / "kb.sqlite"
            st = Store(str(db))
            st.add_chunks(list(pub.ingest_publications(src, "e3sm")))
            st.commit()
            # The mock model returns no JSON, so no QA is produced, but the run completes.
            self.assertEqual(bpc.main(["--db", str(db), "--out", str(self.dir / "o"), "--qa", "2"]), 0)
            self.assertTrue((self.dir / "o" / "papers_eval.yaml").exists())
        finally:
            os.environ.pop("KB_LLM_URL", None)


if __name__ == "__main__":
    unittest.main()


def test_pypdf_is_a_required_dependency():
    import re

    text = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    deps = re.search(r"(?ms)^dependencies = \[(.*?)^\]", text).group(1)  # tomllib needs 3.11
    assert re.search(r'"pypdf>=', deps)


def test_title_check_fails_loudly_without_pypdf(monkeypatch, tmp_path):
    """Without pypdf the title check must not be skipped silently: a wrong PDF would be kept."""
    import sys

    import pytest

    monkeypatch.setitem(sys.modules, "pypdf", None)  # makes `import pypdf` raise ImportError
    with pytest.raises(ImportError):
        pub._first_pages_text(tiny_pdf("Some unrelated report " * 10))


def test_unreadable_pdf_still_returns_none():
    assert pub._first_pages_text(b"%PDF-1.4 not really a pdf") is None


def test_curated_null_removes_a_stale_field(tmp_path):
    """Correcting a reference must reach the catalog: `field: null` removes it, a missing
    field leaves it alone (it may have come from another lookup such as Unpaywall)."""
    cat = tmp_path / "cat.jsonl"
    pub.merge_into_catalog(cat, [{"doi": "10.1/x", "title": "T", "license": "cc-by",
                                  "osti_id": "111", "pdf_url": "https://osti/111", "alt_pdf_urls": ["u"]}])
    refs = tmp_path / "refs.yaml"
    refs.write_text("- doi: 10.1/x\n  title: T\n  license: cc-by\n  osti_id: null\n  pdf_url: null\n")
    pub.merge_into_catalog(cat, pub.load_references(refs), prefer_new=True)
    p = pub.load_catalog(cat)[0]
    assert "osti_id" not in p and "pdf_url" not in p
    assert p["alt_pdf_urls"] == ["u"]                     # not mentioned: kept


def test_null_from_a_non_curated_source_removes_nothing(tmp_path):
    cat = tmp_path / "cat.jsonl"
    pub.merge_into_catalog(cat, [{"doi": "10.1/x", "title": "T", "osti_id": "111"}])
    pub.merge_into_catalog(cat, [{"doi": "10.1/x", "osti_id": None}], prefer_new=True)
    assert pub.load_catalog(cat)[0]["osti_id"] == "111"
