from __future__ import annotations

from io import BytesIO

import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".xlsx"}


def validate_upload(file_name: str, size_bytes: int, max_upload_size_mb: int) -> None:
    if not file_name:
        raise ValueError("Please choose a CSV or Excel file to analyze.")

    extension = "." + file_name.lower().split(".")[-1] if "." in file_name else ""
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError("Unsupported file format. Please upload a .csv or .xlsx file.")

    max_size_bytes = max_upload_size_mb * 1024 * 1024
    if size_bytes > max_size_bytes:
        raise ValueError(
            f"File is too large. Maximum supported size is {max_upload_size_mb} MB."
        )


def load_dataframe(file_name: str, file_bytes: bytes, max_upload_size_mb: int) -> pd.DataFrame:
    validate_upload(
        file_name=file_name,
        size_bytes=len(file_bytes),
        max_upload_size_mb=max_upload_size_mb,
    )
    extension = "." + file_name.lower().split(".")[-1]
    buffer = BytesIO(file_bytes)

    try:
        if extension == ".csv":
            dataframe = pd.read_csv(buffer)
        else:
            dataframe = pd.read_excel(buffer)
    except Exception as exc:
        raise ValueError("The file could not be parsed. Please verify the file contents.") from exc

    if dataframe.empty or len(dataframe.columns) == 0:
        raise ValueError("The file could not be parsed. Please verify the file contents.")

    if dataframe.columns.astype(str).str.contains("^Unnamed").all():
        raise ValueError("The uploaded file does not contain any rows to analyze.")

    dataframe.columns = [
        str(column).strip() or f"column_{index}"
        for index, column in enumerate(dataframe.columns)
    ]
    return dataframe
