"""Build both languages from the checkout, preserving tutorials in docs/."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
OUTPUT = SOURCE.parent / "docs"


def build():
    with tempfile.TemporaryDirectory() as tmp:
        for language in ("ja", "en"):
            subprocess.run([
                sys.executable, "-m", "sphinx", "-W", "-q", "-b", "html",
                "-c", str(SOURCE), "-D", f"language={language}",
                "-d", f"{tmp}/cache/{language}", str(SOURCE / language),
                f"{tmp}/site/{language}",
            ], check=True)
        site = Path(tmp) / "site"
        # The theme also ships legacy fonts. Its CSS uses _static/css/fonts.
        for language in ("ja", "en"):
            (site / language / ".buildinfo").unlink(missing_ok=True)
            legacy = site / language / "_static/fonts"
            if legacy.is_dir():
                shutil.rmtree(legacy)
        for page in site.glob("*/*.html"):
            # Remove trailing whitespace introduced by theme templates.
            lines = page.read_text(encoding="utf-8").splitlines()
            page.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
        shutil.copytree(site, OUTPUT, dirs_exist_ok=True)


if __name__ == "__main__":
    build()
