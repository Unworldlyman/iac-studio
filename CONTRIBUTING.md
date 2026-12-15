# Contributing

Bug reports, questions and pull requests are welcome through the issue tracker of the repository.
Please follow the [code of conduct](CODE_OF_CONDUCT.md).

* Development install: `pip install -e ".[all,dev]"`.
* Before opening a pull request: `ruff check src tests` and `QT_QPA_PLATFORM=offscreen pytest` (CPU only).
* New configuration fields need a `description` (it is shown in the GUI and in `docs/config_reference.md`;
  regenerate the reference with `python scripts/gen_config_reference.py`).
* Changes that alter numerical behaviour of the search or training must be documented in
  `docs/porting_notes.md` and in `CHANGELOG.md`.
* Keep the CLI and the GUI equivalent: GUI actions should map to CLI commands.

## Releases

1. Set the version in `pyproject.toml`, `src/iacstudio/__init__.py` and `CITATION.cff` (also `date-released`) and
   add a section to `CHANGELOG.md`.
2. Tag the commit `vX.Y.Z` and push the tag.
3. Publish a GitHub release for the tag. The `Release` workflow builds the package and uploads it to PyPI
   (trusted publishing, environment `pypi`); Zenodo archives the release and assigns it a DOI.
4. A trial upload to TestPyPI: run the `Release` workflow by hand (environment `testpypi`).
