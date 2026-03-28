from __future__ import annotations

from io import BytesIO

import pandas as pd
import pytest

from autoviz_ai.loader import load_dataframe, validate_upload


def test_validate_upload_rejects_extension() -> None:
    with pytest.raises(ValueError, match="Unsupported file format"):
        validate_upload("demo.json", 128, 50)


def test_validate_upload_rejects_large_file() -> None:
    with pytest.raises(ValueError, match="File is too large"):
        validate_upload("demo.csv", 51 * 1024 * 1024, 50)


def test_load_dataframe_reads_csv() -> None:
    dataframe = load_dataframe("demo.csv", b"a,b\n1,2\n3,4\n", 50)
    assert list(dataframe.columns) == ["a", "b"]
    assert dataframe.shape == (2, 2)


def test_load_dataframe_reads_xlsx() -> None:
    source = pd.DataFrame({"date": ["2026-01-01"], "value": [10]})
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        source.to_excel(writer, index=False)
    dataframe = load_dataframe("demo.xlsx", buffer.getvalue(), 50)
    assert dataframe.to_dict(orient="records")[0]["value"] == 10


def test_load_dataframe_rejects_bad_contents() -> None:
    with pytest.raises(ValueError, match="could not be parsed"):
        load_dataframe("demo.csv", b"\x00\x01garbage", 50)
