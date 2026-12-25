"""Check generated local links and run the manual's offline examples."""
import ast
import csv
import io
import os
import shutil
import sys
import tempfile
import tomllib
from contextlib import chdir, redirect_stdout
from pathlib import Path
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")
import nimo  # noqa: E402


def check_links(pages):
    errors = []
    count = 0
    for page, html in pages.items():
        for tag in html.select("[href], [src], form[action]"):
            ref = tag.get("href") or tag.get("src") or tag.get("action")
            if not ref:
                continue
            url = urlsplit(ref)
            if url.scheme or url.netloc:
                continue
            dest = (page.parent / unquote(url.path)).resolve() if url.path else page
            count += 1
            if not dest.is_file() or (
                url.fragment and dest in pages and not pages[dest].find(id=unquote(url.fragment))
            ):
                errors.append(f"{page.name} -> {ref}")
    if errors:
        raise ValueError("\n".join(errors))
    print(f"Checked {count} local links and assets across {len(pages)} pages.")


def check_methods(html):
    examples = {}
    for block in html.select("div.highlight-python pre"):
        source = block.get_text()
        call = ast.parse(source).body[-1].value
        args = {item.arg: item.value for item in call.keywords}
        method = ast.literal_eval(args["method"])
        examples[method] = source
    assert set(examples) == set(nimo.selection.available_methods)
    return examples


def check_examples(pages):
    examples = check_methods(pages[ROOT / "docs/ja/ai_tools_manual.html"])
    assert examples == check_methods(pages[ROOT / "docs/en/ai_tools_manual_en.html"])
    print(f"Verified {len(examples)} matching method examples in both languages.")
    with tempfile.TemporaryDirectory() as tmp, chdir(tmp), redirect_stdout(io.StringIO()):
        shutil.copyfile(ROOT / "docsrc/examples/candidates.csv", "candidates.csv")
        for name in ("basic_usage", "measurements", "objectives", "main_sample"):
            blocks = []
            for lang in ("ja", "en"):
                page = pages[ROOT / f"docs/{lang}/{name}.html"]
                blocks.append([pre.get_text() for pre in page.select("div.highlight-python pre")])
            assert blocks[0] and blocks[0] == blocks[1], name
            ns = {}
            for code in blocks[0]:
                exec(compile(code, name, "exec"), ns)
            if name == "basic_usage":
                assert ns["conditions"] == [[1, 0], [1, 1]]
                with open("candidates.csv", encoding="utf-8", newline="") as stream:
                    rows = list(csv.reader(stream))
                assert rows == [["" if v is None else str(v) for v in row] for row in ns["candidates"]]
        for method, code in examples.items():
            if method == "LLMEP":
                continue  # Never use an external service in the offline checks.
            pool = [["x", "z", "y"]]
            for i in range(14):
                y = [((i + 2) % 7) / 8 if i < 10 else None]
                if method in ("BLOX", "PTR"):
                    if i == 0:
                        pool[0].append("y2")
                    y.append(i / 12 if i < 10 else None)
                if method in ("BALD", "PDC") and i < 10:
                    y = ["alpha" if i % 2 else "beta"]
                if method == "COMBI":
                    pool[0] = ["a", "b", "c", "y"]
                    pool.append([10 + i, 60 - i - i % 3, 30 + i % 3] + y)
                else:
                    pool.append([i, i % 2] + y)
            ns = {"candidates": pool}
            exec(compile(code, method, "exec"), ns)
            assert len(ns["batch"]) == 3 and ns["batch"][0][0] == "actions", method
    print("Offline examples passed. LLMEP was checked without an API call.")


if __name__ == "__main__":
    pages = {path: BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
             for path in (ROOT / "docs").glob("*/*.html")}
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert version == nimo.__version__, (version, nimo.__version__)
    for page, html in pages.items():
        label = html.select_one(".nimo-edition span")
        assert label and label.get_text(strip=True) == f"v{version}", page
    print(f"Verified NIMO {version} in the package, project metadata and both guides.")
    check_links(pages)
    check_examples(pages)
