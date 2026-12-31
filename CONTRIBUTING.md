# Contributing to Autonomic

Autonomic follows a disciplined open source engineering workflow even for solo work so every benchmark claim remains reproducible, audited, and leak free.

## Branching & Pull Requests

1. **`main` is protected:** force pushes and branch deletions are disabled, and all changes enter through pull requests with passing CI.
2. **One change per branch:** use short prefixed branch names:
   * `feat/<short-name>` for new datasets, models, or features
   * `fix/<short-name>` for bug fixes or leakage repairs
   * `chore/<short-name>` for tooling, dependencies, or refactoring
   * `docs/<short-name>` for documentation and report updates
3. **Pull requests:** fill out [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md) covering Problem, Solution, Tests, Results, and Trade offs.

## Commit Format

Use Conventional Commits with small, focused, descriptive subjects:

* `feat: add Garmin Forerunner 165 export adapter`
* `fix: prevent temporal leakage in backtest`
* `ci: add GitHub Actions workflow for ruff, mypy, pytest, and build`
* `docs: update experiment registry for Track C`
* `test: add gap non bridging test for 5 minute RMSSD`

## Automated CI Checks

Every pull request must pass the `ci` job defined in [.github/workflows/ci.yml](.github/workflows/ci.yml):

```bash
ruff check src tests
mypy src/autonomic
pytest -v
python -m build
```

## Experiment Registry Standards

Every completed benchmark must be logged in both `reports/experiments.json` and `reports/EXPERIMENTS.md` with:

* `experiment_id`
* `model_version` (including pinned Hugging Face snapshot hash or package commit)
* `dataset` and `dataset_hash` (SHA256 or MD5 verified against upstream)
* `split` (explicit chronological bounds, purge gaps, or participant group folds)
* `seed`
* `key_metrics` (with uncertainty intervals where applicable)
* `reproduction_command`

## Privacy Rules

Never commit raw or processed health data (`data/`, `*.csv`, `*.parquet`, `*.h5`, `*.jsonl`), local model caches (`.cache/`), or virtual environments (`.venv/`). Keep personal pilot logs strictly local and easy to purge.
