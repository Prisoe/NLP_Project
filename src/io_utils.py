from __future__ import annotations
import gzip
import json
from pathlib import Path
from typing import Iterator, Dict, Any
import pandas as pd

def _iter_json_lines(fp) -> Iterator[Dict[str, Any]]:
    for line in fp:
        line = line.strip()
        if not line:
            continue
        yield json.loads(line)

def read_amazon_json_lines(path: Path, max_rows: int | None = None) -> pd.DataFrame:
    """
    Reads Amazon review data stored as JSON Lines.
    Supports .json, .jsonl, and .json.gz/.jsonl.gz.
    """
    suffix = "".join(path.suffixes).lower()
    rows = []

    if suffix.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
            for i, obj in enumerate(_iter_json_lines(f)):
                rows.append(obj)
                if max_rows and (i + 1) >= max_rows:
                    break
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for i, obj in enumerate(_iter_json_lines(f)):
                rows.append(obj)
                if max_rows and (i + 1) >= max_rows:
                    break

    return pd.DataFrame(rows)

def read_dataset(path: Path, max_rows: int | None = None) -> pd.DataFrame:
    suffix = "".join(path.suffixes).lower()
    if suffix.endswith(".json") or suffix.endswith(".jsonl") or suffix.endswith(".json.gz") or suffix.endswith(".jsonl.gz"):
        return read_amazon_json_lines(path, max_rows=max_rows)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file type: {path.name}")
