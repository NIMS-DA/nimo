# Building the NIMO guides

Run these commands from the repository root. The documentation build was tested with Python 3.12.

```bash
python -m pip install -e .
python -m pip install -r docsrc/requirements.txt
python docsrc/build.py
python docsrc/check.py
```

Edit the Japanese and English reStructuredText pages in `docsrc/ja` and `docsrc/en`.
Shared API directives, examples, illustrations and theme overrides are under `docsrc/`.
Sphinx imports the checkout to obtain API signatures. Keep the method examples synchronized
with `nimo.selection.available_methods`. Use the same page name in each language or add the
mapping to `_templates/layout.html`. The algorithm manuals retain their original filenames.

The build stages both languages with warnings treated as errors. It then copies the results to
`docs/ja` and `docs/en`. The checked-in notebooks and sample CSVs under `docs/*/tutorial/`
are maintained directly there. The build leaves them intact. If a page is renamed, remove or
redirect its old generated files separately. The guides use `nimo.__version__` for the version label.
When preparing a release, set the same version in `pyproject.toml` and `nimo/__init__.py`.

Open `docs/ja/index.html` or `docs/en/index.html` locally. The check validates internal links,
page fragments, matching examples in both languages and offline selection runs.
It executes the Python examples from the locally built guide in a temporary directory.
Run the notebooks separately to check the phase diagram plots. Live LLMEP API calls, instrument
adapters, IvoryOS and external websites are outside this offline check.
