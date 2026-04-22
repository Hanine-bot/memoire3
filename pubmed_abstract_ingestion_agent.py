
from pathlib import Path
from typing import Optional
import pandas as pd


class PubMedAbstractIngestionAgent:
    def __init__(self, dataset_dir, max_abstracts: Optional[int] = None):
        self.dataset_dir = Path(dataset_dir)
        self.max_abstracts = max_abstracts

    def _read_file(self, file_path):
        abstracts = []
        current = []
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    if current:
                        abstracts.append(" ".join(current))
                        current = []
                        if self.max_abstracts and len(abstracts) >= self.max_abstracts:
                            break
                    continue
                if "	" in line:
                    parts = line.split("	", 1)
                    if len(parts) == 2:
                        _, text = parts
                        current.append(text)
        if current and (not self.max_abstracts or len(abstracts) < self.max_abstracts):
            abstracts.append(" ".join(current))
        return abstracts

    def load(self) -> pd.DataFrame:
        files = ["train.txt", "dev.txt", "test.txt"]
        rows = []
        for fname in files:
            path = self.dataset_dir / fname
            if not path.exists():
                continue
            part = self._read_file(path)
            rows.extend(part)
            if self.max_abstracts and len(rows) >= self.max_abstracts:
                rows = rows[:self.max_abstracts]
                break
        df = pd.DataFrame({"Abstract": rows})
        df["Title"] = ""
        df["Study_ID"] = range(1, len(df) + 1)
        return df
