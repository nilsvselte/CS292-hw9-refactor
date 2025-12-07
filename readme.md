
# BERT Visualization (HW9 Refactor)

This project refactors the original HW9 BERT visualization notebook by separating model-loading and environment configuration into small, documented Python modules. The notebook’s teaching behavior is unchanged, but the execution environment is now clean, modular, and reproducible through `uv`.

## Requirements

Install `uv`:

```bash
curl -fsSL https://astral.sh/uv/install.sh | sh
````

Python 3.12 or later is recommended.

## Setup

Install dependencies and create the environment:

```bash
uv sync
```

This installs all packages pinned in `uv.lock` into a local `.venv`.

## Running the notebook

Start Jupyter Lab:

```bash
uv run jupyter lab
```

or the classic interface:

```bash
uv run jupyter notebook
```

Open the notebook:

```text
Visualizing_BERT.ipynb
```
## File structure

```text
Visualizing_BERT.ipynb   # main notebook
viz_models.py            # model-loading utilities
viz_env.py               # shared imports + logging config
pyproject.toml
uv.lock
```
