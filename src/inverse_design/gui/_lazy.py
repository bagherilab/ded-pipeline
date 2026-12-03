"""Import a module on first attribute access, so light commands stay light.

``run.sh --dry-run`` only checks the setup; importing pandas, scipy and scikit-learn
for it took minutes on a cluster login node, where every imported file is a slow
network-filesystem read.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any


class LazyModule:
    """Stands in for ``import <name>`` until an attribute is first used."""

    def __init__(self, name: str):
        self._name = name

    def _load(self) -> ModuleType:
        return importlib.import_module(self._name)

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._load(), attr)

    def __repr__(self) -> str:
        return f"<lazy module {self._name!r}>"
