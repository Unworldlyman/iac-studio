# Contributing

Bug reports, questions and pull requests are welcome through the issue tracker of the repository.

* Development install: `pip install -e ".[all,dev]"`.
* Before opening a pull request: `ruff check src tests` and `QT_QPA_PLATFORM=offscreen pytest` (CPU only).
* New configuration fields need a `description` (it is shown in the GUI and in `docs/config_reference.md`;
  regenerate the reference with `python scripts/gen_config_reference.py`).
* Changes that alter numerical behaviour of the search or training must be documented in
  `docs/porting_notes.md` and in `CHANGELOG.md`.
* Keep the CLI and the GUI equivalent: GUI actions should map to CLI commands.
