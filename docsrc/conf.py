"""Shared configuration for the Japanese and English NIMO manuals."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nimo import __version__

project = "NIMO"
author = "NIMO developers"
copyright = "2024–2026, NIMO developers"
release = __version__
extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon"]
autodoc_member_order = "bysource"
autodoc_typehints = "description"
templates_path = ["_templates"]
html_theme = "sphinx_rtd_theme"
html_theme_options = {"logo_only": True, "navigation_depth": 3}
html_logo = "static/NIMO.png"
html_static_path = ["static"]
html_css_files = ["nimo.css"]
html_title = f"NIMO {release}"
html_show_sourcelink = False
highlight_language = "python"
