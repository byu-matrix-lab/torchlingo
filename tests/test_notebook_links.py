"""Links in notebooks work on the published site and in Colab.

A relative link, such as ``../concepts/decoding.md``, works in neither: mkdocs rewrites such links
in Markdown pages but not in notebooks, and Colab has no page beside the notebook. The strict docs
build does not check them, so 33 were broken on the site when it was crawled in December 2026.
Notebooks use the page's full address instead, and these tests hold each address to a page that
exists.
"""

import json
import re
import unittest
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs/docs"
SITE = "https://byu-matrix-lab.github.io/torchlingo/"
LINK = re.compile(r"\]\(([^)\s]+)\)")


def links() -> list[tuple[str, str]]:
    """Every (notebook and cell, address) in the notebooks' Markdown."""
    found = []
    for path in sorted(DOCS.rglob("*.ipynb")):
        if ".ipynb_checkpoints" in path.parts:
            continue
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        for i, cell in enumerate(cells):
            if cell["cell_type"] == "markdown":
                text = "".join(cell["source"])
                found += [(f"{path.name} cell {i}", url) for url in LINK.findall(text)]
    return found


class TestNotebookLinks(unittest.TestCase):
    def test_no_link_is_relative(self):
        relative = [
            f"{where}: {url}"
            for where, url in links()
            if not url.startswith(("https://", "http://", "#", "mailto:"))
        ]
        self.assertEqual(relative, [], f"write the full address, {SITE}...")

    def test_links_to_the_site_name_a_page_that_exists(self):
        to_site = [(where, url) for where, url in links() if url.startswith(SITE)]
        self.assertTrue(to_site, "the pattern no longer matches any link")
        missing = []
        for where, url in to_site:
            page = url[len(SITE) :].split("#")[0].strip("/") or "index"
            options = [f"{page}.md", f"{page}.ipynb", f"{page}/index.md"]
            if not any((DOCS / option).is_file() for option in options):
                missing.append(f"{where}: {url}")
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
