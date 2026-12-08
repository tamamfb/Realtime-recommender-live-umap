"""Pytest configuration ensuring torch OpenMP DLLs initialize before faiss on Windows."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch  # noqa: E402, F401
