import html
import json
import re
from typing import Dict, List, Optional

import pandas as pd

from llm_utils import build_ollama_llm


class EffectSizeExtractionAgent:
    def __init__(self, use_llm: bool = True, model: str = "llama3.2:1b", logger=None):
        self.logger = logger
        self.llm, self.llm_status = build_ollama_llm(model=model, temperature=0, use_llm=use_llm)
        self.use_llm = self.llm is not None

    @staticmethod
    def _normalize_text(text: str) -> str:
        clean = html.unescape(str(text or ""))
        clean = re.sub(r"<[^>]+>", " ", clean)
        clean = clean.replace("\u2009", " ").replace("\u202f", " ")
        return re.sub(r"\s+", " ", clean).strip()

    @staticmethod
    def _safe_float(value, default: float = 0.0) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        if pd.isna(number):
            return default
        return number

    def _log(self, message: str) -> None:
        if self.logger:
            self.logger(message)

    def _extract_via_regex(self, text: str) -> Optional[Dict]:
        ci_separator = "(?:to|,|[-\u2013\u2014])"
        patterns = [
            re.compile(
                r"(?P<etype>HR|RR|OR|IRR|SMD|MD|WMD)\s*[:=]?\s*(?P<effect>-?\d+\.?\d*)\s*[,; ]*\(?\s*95%\s*CI\s*[:=]?\s*(?P<low>-?\d+\.?\d*)\s*"
                + ci_separator
                + r"\s*(?P<high>-?\d+\.?\d*)",
                re.IGNORECASE,
            ),
            re.compile(
                r"(?P<effect>-?\d+\.?\d*)\s*\((?P<low>-?\d+\.?\d*)\s*"
                + ci_separator
                + r"\s*(?P<high>-?\d+\.?\d*)\)\s*(?P<etype>HR|RR|OR|IRR|SMD|MD|WMD)",
                re.IGNORECASE,
            ),
        ]
        for pattern in patterns:
            match = pattern.search(text)
            if match:
                return {
                    "Effect_Type": match.group("etype").upper(),
                    "Effect_Size": float(match.group("effect")),
                    "CI_Lower": float(match.group("low")),
                    "CI_Upper": float(match.group("high")),
                    "Extraction_Method": "regex",
                    "Extraction_Confidence": 0.92,
                }
        return None

    def _extract_via_llm(self, text: str) -> Optional[Dict]:
        if not self.llm:
            return None

        prompt = f"""
Extract one effect size from this abstract. Use only numbers present in the text.
Return JSON only with keys: Effect_Type, Effect_Size, CI_Lower, CI_Upper, confidence.
Text: {text}
"""
        try:
            response = self.llm.invoke(prompt)
            match = re.search(r"\{.*\}", response, re.DOTALL)
            if not match:
                return None
            data = json.loads(match.group())
            if data.get("Effect_Size") is None:
                return None
            return {
                "Effect_Type": str(data.get("Effect_Type") or "").upper() or None,
                "Effect_Size": float(data["Effect_Size"]),
                "CI_Lower": float(data["CI_Lower"]),
                "CI_Upper": float(data["CI_Upper"]),
                "Extraction_Method": "llm",
                "Extraction_Confidence": float(data.get("confidence") or 0.75),
            }
        except Exception:
            return None

    def run(self, studies_df: pd.DataFrame) -> pd.DataFrame:
        rows: List[Dict] = []
        total = len(studies_df)
        log_every = max(1, min(25, total // 8 or 1))
        if total:
            self._log(f"Extracting effect sizes from {total} study records.")

        for index, (_, row) in enumerate(studies_df.iterrows(), start=1):
            if index == 1 or index == total or index % log_every == 0:
                self._log(f"Extracting effect size {index}/{total}")
            abstract = self._normalize_text(row.get("Abstract", ""))
            if not abstract:
                continue
            result = self._extract_via_regex(abstract)
            if result is None and self.use_llm:
                result = self._extract_via_llm(abstract)
            if result and result.get("Effect_Size") is not None:
                screening_confidence = self._safe_float(row.get("confidence_score", row.get("pico_score", 0.0)))
                extraction_confidence = self._safe_float(result.get("Extraction_Confidence", 0.0))
                combined_confidence = 0.6 * screening_confidence + 0.4 * extraction_confidence
                rows.append({**row.to_dict(), **result, "combined_confidence": round(min(0.99, combined_confidence), 3)})

        output = pd.DataFrame(rows)
        if not output.empty:
            sort_columns = [column for column in ["combined_confidence", "confidence_score", "pico_score"] if column in output.columns]
            output = output.sort_values(sort_columns, ascending=False)
            output["extraction_rank"] = range(1, len(output) + 1)
        self._log(f"Extracted usable effect sizes for {len(output)} studies.")
        return output
