#!/usr/bin/env bash
set -euo pipefail
ruff check .
ruff format --check .
mypy .
# Qt widgets are native extension types. Load their signatures for static checks.
pylint --extension-pkg-allow-list=PyQt5 quizumi.py src/*.py
