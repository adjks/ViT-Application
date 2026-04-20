# ViT Repo Restructure Design

**Date:** 2026-04-20

## Goal

Reorganize the project into clearer responsibility-based folders while preserving the current public entry points:

- `python train.py`
- `from config import ...`
- `from vit_project.models import ...`

The redesign must also remove large generated artifacts and caches from Git history so `main` can be pushed to GitHub again.

## Current Problems

The current branch mixes three kinds of content in the same change set:

- source code and tests
- generated caches such as `__pycache__/` and pytest cache bytecode
- large local artifacts such as datasets and model checkpoints

This causes two concrete issues:

1. The repository structure is hard to navigate because training flow, evaluation logic, configuration loading, and public package exports are only partially separated.
2. GitHub rejects pushes because commit `806ee2c` introduced files over the 100 MB limit. Later commits deleted some of them from the working tree, but the large blobs still exist in local history.

## Design Principles

### 1. Compatibility first

Existing user-facing imports and commands remain valid. Internal organization improves, but external usage should not need to change.

### 2. Separate source from runtime output

Training code, evaluation code, configuration code, and generated runtime files should live in distinct locations with clear boundaries.

### 3. Thin compatibility shims

Root-level compatibility files should become small forwarding layers instead of containing the primary implementation.

### 4. One source of truth for paths

Artifact and data paths should be defined through configuration instead of being duplicated across modules.

## Target Layout

```text
ProjectCode/
  train.py                       # compatibility CLI entry point
  config.py                      # compatibility re-export layer
  configs/                       # YAML experiment configs
  docs/
    superpowers/
      specs/
  tests/
  vit_project/
    __init__.py
    models/
      __init__.py                # existing public import surface
      vit_classifier.py
    config/
      __init__.py
      experiment.py              # dataclasses and config loaders
    train/
      __init__.py
      cli.py                     # main CLI entry
      datasets.py                # dataset adapters and transforms
      pipeline.py                # run_training and model/dataset orchestration
      arguments.py               # TrainingArguments construction
    eval/
      __init__.py
      metrics.py                 # compute_metrics
      io.py                      # save_metrics and eval output helpers
  artifacts/
    data/
    train/
    eval/
    cache/
```

## Responsibility Split

### `vit_project.models`

This package remains the stable public model API. It continues exporting:

- `ViTClassifier`
- `build_vit_classifier`
- `load_vit_image_processor`

This is the main compatibility promise for downstream users and tests.

### `vit_project.config`

This package becomes the canonical home for:

- `ModelConfig`
- `DataConfig`
- `TrainingConfig`
- `ExperimentConfig`
- `build_experiment_config`
- `load_experiment_config`

The existing root `config.py` becomes a compatibility module that re-exports these names.

### `vit_project.train`

This package becomes the canonical home for the training pipeline:

- CLI argument parsing
- image processor selection
- image transforms
- dataset wrappers
- model creation from config
- Trainer construction and execution

The existing root `train.py` becomes a compatibility CLI wrapper that delegates to `vit_project.train.cli`.

### `vit_project.eval`

This package owns evaluation concerns:

- metric calculation
- evaluation result serialization
- future evaluation/report helpers

This keeps evaluation utilities separate from training orchestration.

### `artifacts/`

This directory is for local runtime output only and must be ignored by Git. It holds:

- downloaded datasets
- checkpoints and saved models
- evaluation JSON outputs
- runtime caches if the project needs a shared local cache root

## Path and Config Strategy

The current config uses defaults like `./data` and `./outputs/cifar100_vit`. To preserve behavior while improving structure:

- `DataConfig.data_dir` will default to `./artifacts/data`
- `TrainingConfig.output_dir` will default to `./artifacts/train/cifar100_vit`
- evaluation JSON will be written under the configured training output directory unless a later config split adds a dedicated eval output path

Existing YAML files will be updated to use explicit artifact paths so behavior is stable even when defaults change.

This approach avoids hidden path changes and keeps all runtime-generated files out of the source tree.

## Compatibility Strategy

### Root `config.py`

`config.py` will re-export the public config API from `vit_project.config`. Existing imports such as:

```python
from config import ExperimentConfig, load_experiment_config
```

will continue to work unchanged.

### Root `train.py`

`train.py` will preserve the existing CLI behavior. Running:

```bash
python train.py --config configs/cifar100_vit.yaml
```

will continue to work, but the actual implementation will live under `vit_project.train`.

### `vit_project.models`

The package import path remains unchanged. Refactoring inside the package must not rename the exported symbols or change their behavior.

## Git Cleanup Design

The push failure is caused by unpushed local history, not by the current working tree alone. The branch currently contains these local-only commits ahead of `origin/main`:

- `806ee2c`
- `ae42761`
- `99654b2`

The cleanup plan is:

1. Rewrite local history back to `origin/main`.
2. Re-stage only real source files, tests, configs, docs, and other intended assets.
3. Exclude datasets, checkpoints, model weights, and cache files from the new commits.
4. Add or expand `.gitignore` to block:
   - `__pycache__/`
   - `*.pyc`
   - pytest cache artifacts
   - `artifacts/`
   - local downloaded datasets
   - local training outputs
5. Recreate clean commits on top of `origin/main`.

Because these commits were never accepted by GitHub, this is a local history repair rather than a shared-history rewrite.

## Testing and Verification

The restructure is only acceptable if compatibility is proven. Verification must cover:

### Import compatibility

- `from config import load_experiment_config`
- `from vit_project.models import build_vit_classifier`

### CLI compatibility

- `python train.py --config configs/cifar100_vit.yaml` still parses and routes correctly

### Behavior checks

- config loading tests still pass
- model construction tests still pass
- training utility tests still pass

### Git verification

- `git diff --name-only origin/main..HEAD` contains no dataset blobs, checkpoints, or cache files
- no tracked file in the local commits exceeds GitHub's file-size limit

## Risks

### Risk: hidden path coupling

Some code or docs may rely on old default paths such as `./data` or `./outputs/...`.

**Mitigation:** update YAML configs explicitly and keep compatibility wrappers thin and obvious.

### Risk: broken imports after moving code

Tests currently import from root modules and package modules.

**Mitigation:** preserve those import surfaces and update tests only where they verify the new internal modules directly.

### Risk: mixed refactor plus history rewrite

Doing structural refactoring and Git cleanup together can make it harder to debug failures.

**Mitigation:** perform the history cleanup first, then apply the directory refactor, then run compatibility verification.

## Out of Scope

The following are not part of this change:

- changing the public model API
- changing training semantics or hyperparameters beyond path updates
- introducing Git LFS
- reorganizing report assets beyond what is required for clean Git tracking

## Implementation Order

1. Repair local Git history and expand `.gitignore`.
2. Introduce package-level config, train, and eval modules.
3. Convert root `config.py` and `train.py` into compatibility layers.
4. Update YAML configs to artifact-safe paths.
5. Update tests for any internal-path changes while preserving public compatibility coverage.
6. Run verification for imports, tests, and Git cleanliness.
