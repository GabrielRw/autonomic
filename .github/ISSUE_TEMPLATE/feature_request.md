---
name: Feature or experiment proposal
about: Propose a new dataset adapter, model benchmark, or technical decision
title: "feat: "
labels: enhancement
---

## Problem or Hypothesis

What question or user need does this address?

## Proposed Design

Key components, evaluation splits, and leakage safeguards.

## Acceptance Criteria

- [ ] Unit tests covering causality, missing days, and group isolation
- [ ] Passing CI (`ruff`, `mypy`, `pytest`, package build)
- [ ] Experiment entry added to `reports/experiments.json` and `reports/EXPERIMENTS.md`
