"""A cluster install has no S3 extra: modules on the run path must import without boto3."""

from __future__ import annotations

import builtins
import importlib
import sys

import pytest


def test_s3_utils_imports_without_boto3(monkeypatch):
    real_import = builtins.__import__

    def no_boto(name, *args, **kwargs):
        if name.split(".")[0] in ("boto3", "botocore"):
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    for mod in [m for m in sys.modules if m.split(".")[0] in ("boto3", "botocore")]:
        monkeypatch.delitem(sys.modules, mod)
    monkeypatch.delitem(sys.modules, "inverse_design.utils.s3_utils", raising=False)
    monkeypatch.setattr(builtins, "__import__", no_boto)

    s3_utils = importlib.import_module("inverse_design.utils.s3_utils")
    assert s3_utils.is_s3_path("s3://bucket/key")
    assert not s3_utils.is_s3_path("/gscratch/run")
    with pytest.raises(ImportError, match=r"inverse-design\[s3\]"):
        s3_utils.boto3.client("s3")

    monkeypatch.undo()
    sys.modules.pop("inverse_design.utils.s3_utils", None)  # the next import gets real boto3
