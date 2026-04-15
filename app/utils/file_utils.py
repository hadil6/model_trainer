from pathlib import Path
from typing import Literal

SupportedType = Literal["csv", "pdf", "txt", "excel", "unsupported"]


SUPPORTED_EXTENSIONS = {
    ".csv":  "csv",
    ".pdf":  "pdf",
    ".txt":  "txt",
    ".xlsx": "excel",
    ".xls":  "excel",
    ".xlsm": "excel",
}


def detect_file_type(filename: str) -> SupportedType:
    extension = Path(filename).suffix.lower()
    return SUPPORTED_EXTENSIONS.get(extension, "unsupported")
