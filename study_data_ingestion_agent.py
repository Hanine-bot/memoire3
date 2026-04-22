import json
from pathlib import Path
from typing import Dict, Optional

import pandas as pd


DEFAULT_COLUMN_MAP = {
    "study_id": "Study_ID",
    "pmid": "Study_ID",
    "id": "Study_ID",
    "title": "Title",
    "paper_title": "Title",
    "abstract": "Abstract",
    "summary": "Abstract",
    "abstract_text": "Abstract",
    "year": "Year",
    "authors": "Authors",
    "journal": "Journal",
    "keywords": "Keywords",
    "study_design": "Study_Design",
}


def load_column_map(path: Optional[str]) -> Dict[str, str]:
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in data.items()}


class StudyDataIngestionAgent:
    def __init__(self, dataset_path: str, column_map: Optional[Dict[str, str]] = None, nrows: Optional[int] = None):
        self.dataset_path = Path(dataset_path)
        self.column_map = column_map or {}
        self.nrows = nrows

    @staticmethod
    def _sniff_sep(path: Path) -> str:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            header = f.readline()
        return ";" if header.count(";") > header.count(",") else ","

    def _read(self) -> pd.DataFrame:
        suffix = self.dataset_path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(self.dataset_path, sep=self._sniff_sep(self.dataset_path), nrows=self.nrows)
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(self.dataset_path, nrows=self.nrows)
        if suffix == ".json":
            return pd.read_json(self.dataset_path)
        if suffix == ".jsonl":
            return pd.read_json(self.dataset_path, lines=True, nrows=self.nrows)
        if suffix == ".parquet":
            return pd.read_parquet(self.dataset_path)
        raise ValueError(f"Unsupported dataset format: {suffix}")

    def run(self):
        df = self._read()
        if self.nrows and len(df) > self.nrows:
            df = df.head(self.nrows).copy()

        normalized = {}
        reverse_map = {str(v).strip(): str(k).strip() for k, v in self.column_map.items()}
        for col in df.columns:
            low = str(col).strip().lower()
            user_alias = reverse_map.get(str(col).strip())
            key = user_alias.lower() if user_alias else low
            target = DEFAULT_COLUMN_MAP.get(key)
            if target:
                normalized[col] = target
        df = df.rename(columns=normalized).copy()
        for col in ["Study_ID", "Title", "Abstract", "Year", "Authors", "Journal", "Keywords", "Study_Design"]:
            if col not in df.columns:
                df[col] = ""
        if (df["Study_ID"].astype(str).str.strip() == "").all():
            df["Study_ID"] = range(1, len(df) + 1)
        df["Title"] = df["Title"].fillna("").astype(str)
        df["Abstract"] = df["Abstract"].fillna("").astype(str)
        df = df[(df["Title"].str.strip() != "") | (df["Abstract"].str.strip() != "")].copy()
        return df.to_dict("records")
