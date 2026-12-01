# Contributing to Panini

Panini is maintained by **HarVa Literary & Linguistic Systems Lab (HLLS)** under the Apache-2.0 License.

## Local Development Setup
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

## Verification & Checks
Run these checks before opening a pull request:
```bash
# Backend unit tests
python -m pytest backend/tests -v

# Syntax check Streamlit UI
python -m py_compile ui/app.py
```

## Pull Request Guidelines
1. Branch from `main` with a descriptive branch name.
2. Keep changes focused and add/update tests in `backend/tests/` for new API behavior.
3. Ensure no model weights, SQLite databases, or `.env` files are committed.
