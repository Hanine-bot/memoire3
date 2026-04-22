import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd

from structured_pico_extraction_agent import StructuredPICOExtractionAgent


def load_pico_config(path: Union[str, Path]) -> Dict:
    file_path = Path(path)
    return json.loads(file_path.read_text(encoding="utf-8"))


class EligibilityScreeningAgent:
    def __init__(self, raw_data: Union[List[Dict], pd.DataFrame], pico_config: Dict, output_dir: Optional[str] = None, logger=None):
        self.raw_data = raw_data
        self.pico_config = pico_config or {}
        self.output_dir = Path(output_dir) if output_dir else None
        self.logger = logger
        self.extractor = StructuredPICOExtractionAgent(use_llm=True)
        self.use_llm = self.extractor.use_llm
        self.llm_status = getattr(self.extractor, "llm_status", "")

    def _log(self, message: str) -> None:
        if self.logger:
            self.logger(message)

    @staticmethod
    def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
        output = df.copy()
        columns = {str(column).strip().lower(): column for column in output.columns}
        rename_map = {}
        if "abstract" not in output.columns and "abstract_text" in columns:
            rename_map[columns["abstract_text"]] = "Abstract"
        if "title" not in output.columns:
            for candidate in ["title", "paper_title", "article_title", "study_title"]:
                if candidate in columns:
                    rename_map[columns[candidate]] = "Title"
                    break
        if "Study_ID" not in output.columns:
            for candidate in ["study_id", "pmid", "id", "abstract_id"]:
                if candidate in columns:
                    rename_map[columns[candidate]] = "Study_ID"
                    break
        output = output.rename(columns=rename_map)
        if "Abstract" not in output.columns:
            output["Abstract"] = ""
        if "Title" not in output.columns:
            output["Title"] = ""
        if "Study_ID" not in output.columns:
            output["Study_ID"] = [str(index + 1) for index in range(len(output))]
        output["Abstract"] = output["Abstract"].fillna("").astype(str)
        output["Title"] = output["Title"].fillna("").astype(str)
        return output

    @staticmethod
    def _safe_terms(target_pico: Dict, key: str) -> List[str]:
        return [str(value).strip() for value in target_pico.get(key, []) if str(value).strip()]

    @staticmethod
    def _unique_terms(values: List[str]) -> List[str]:
        output: List[str] = []
        seen = set()
        for value in values:
            clean = str(value or "").strip()
            key = clean.lower()
            if clean and key not in seen:
                seen.add(key)
                output.append(clean)
        return output

    @staticmethod
    def _tokenize(value: str) -> List[str]:
        return re.findall(r"\w+", str(value or "").lower())

    def _weights(self, target_pico: Dict) -> Dict[str, float]:
        base = {"population": 0.4, "intervention": 0.25, "comparison": 0.0, "outcome": 0.35}
        config_weights = self.pico_config.get("weights") or {}
        for key in base:
            if key in config_weights:
                try:
                    base[key] = float(config_weights[key])
                except Exception:
                    pass
        if not self._safe_terms(target_pico, "comparison"):
            base["comparison"] = 0.0
        total = sum(base.values()) or 1.0
        return {key: value / total for key, value in base.items()}

    def _thresholds(self) -> Tuple[float, float]:
        include_threshold = float(self.pico_config.get("include_threshold", 0.30))
        uncertain_threshold = float(self.pico_config.get("uncertain_threshold", 0.15))
        if uncertain_threshold > include_threshold:
            uncertain_threshold = max(0.05, include_threshold - 0.05)
        return include_threshold, uncertain_threshold

    def _context_score(self, title: str, abstract: str, terms: List[str]) -> Tuple[float, List[str], float]:
        combined_text = f"{title} {abstract}".strip()
        combined_score, combined_matches = self.extractor.score_match(combined_text, terms)
        title_score, title_matches = self.extractor.score_match(title, terms)
        abstract_score, abstract_matches = self.extractor.score_match(abstract, terms)
        matched = self._unique_terms(combined_matches + title_matches + abstract_matches)
        contextual_score = min(1.0, 0.5 * combined_score + 0.3 * abstract_score + 0.2 * title_score)
        return round(contextual_score, 3), matched, round(title_score, 3)

    def _evaluate_one(self, row: pd.Series, target_pico: Dict, weights: Dict[str, float], include_threshold: float, uncertain_threshold: float) -> Dict:
        title_text = str(row.get("Title", ""))
        abstract_text = str(row.get("Abstract", ""))
        pico = self.extractor.extract(title_text, abstract_text)
        details = {}
        total_score = 0.0
        extraction_confidence = float(pico.get("overall_confidence", 0.0) or 0.0)
        core_match_count = 0
        required_core_count = 0

        for key in ["population", "intervention", "comparison", "outcome"]:
            target_terms = self._safe_terms(target_pico, key)
            extracted_text = pico.get(key, {}).get("text")
            extracted_score, extracted_matches = self.extractor.score_match(extracted_text, target_terms)
            context_score, context_matches, title_score = self._context_score(title_text, abstract_text, target_terms)

            if extracted_text:
                score = min(1.0, max(extracted_score, 0.75 * extracted_score + 0.25 * context_score))
            else:
                score = min(1.0, 0.7 * context_score + 0.3 * title_score)

            weighted_score = score * weights[key]
            total_score += weighted_score
            matched = self._unique_terms(extracted_matches + context_matches)

            if target_terms and key in {"population", "intervention", "outcome"}:
                required_core_count += 1
                if score >= 0.45:
                    core_match_count += 1

            details[key] = {
                "target_terms": target_terms,
                "extracted": extracted_text,
                "matched": matched,
                "score": round(score, 3),
                "weighted": round(weighted_score, 3),
                "confidence": pico.get(key, {}).get("confidence", 0.0),
                "method": pico.get(key, {}).get("method"),
                "extracted_score": round(extracted_score, 3),
                "context_score": round(context_score, 3),
            }

        title = title_text.lower()
        abstract = abstract_text.lower()
        combined_text = f"{title} {abstract}"
        topic_bonus = 0.0
        for key in ["population", "intervention", "outcome"]:
            for term in self._safe_terms(target_pico, key):
                if term.lower() in combined_text:
                    topic_bonus += 0.03
        total_score = min(1.0, total_score + min(topic_bonus, 0.12))

        if required_core_count:
            coverage_ratio = core_match_count / required_core_count
            if coverage_ratio == 0:
                total_score *= 0.55
            elif coverage_ratio < 0.5:
                total_score *= 0.82
            else:
                total_score = min(1.0, total_score + 0.05 * coverage_ratio)
        else:
            coverage_ratio = 1.0

        confidence_score = min(0.99, 0.62 * total_score + 0.23 * extraction_confidence + 0.15 * coverage_ratio)

        if total_score >= include_threshold:
            decision = "include"
        elif total_score >= uncertain_threshold:
            decision = "uncertain"
        else:
            decision = "exclude"

        matched_keys = [key for key, value in details.items() if value["score"] >= 0.45]
        reason = f"Matched: {', '.join(matched_keys)}" if matched_keys else "No meaningful PICO overlap found"
        return {
            "pico": pico,
            "pico_score": round(total_score, 3),
            "extraction_confidence": round(extraction_confidence, 3),
            "confidence_score": round(confidence_score, 3),
            "decision": decision,
            "reason": reason,
            **{f"{key}_match": ", ".join(value["matched"]) for key, value in details.items()},
            **{f"{key}_confidence": value["confidence"] for key, value in details.items()},
            **{f"{key}_method": value["method"] for key, value in details.items()},
        }

    def run(self):
        df = pd.DataFrame(self.raw_data) if not isinstance(self.raw_data, pd.DataFrame) else self.raw_data.copy()
        df = self._normalize_columns(df)
        df = df.dropna(subset=["Abstract", "Title"], how="all")
        df = df[(df["Abstract"].str.strip() != "") | (df["Title"].str.strip() != "")].copy()
        df["_dedupe_key"] = (df["Title"].fillna("") + " || " + df["Abstract"].fillna("")).str.strip().str.lower()
        df = df.drop_duplicates(subset=["_dedupe_key"]).drop(columns=["_dedupe_key"])

        target_pico = self.pico_config.get("target_pico") or {}
        weights = self._weights(target_pico)
        include_threshold, uncertain_threshold = self._thresholds()

        results = []
        total = len(df)
        log_every = max(1, min(25, total // 8 or 1))
        if total:
            self._log(f"Preparing PICO screening for {total} study records.")

        for index, (_, row) in enumerate(df.iterrows(), start=1):
            if index == 1 or index == total or index % log_every == 0:
                self._log(f"Screening study {index}/{total}")
            result = self._evaluate_one(row, target_pico, weights, include_threshold, uncertain_threshold)
            results.append({**row.to_dict(), **result})

        full_df = pd.DataFrame(results)
        if not full_df.empty:
            full_df = full_df.sort_values(["confidence_score", "pico_score"], ascending=False).reset_index(drop=True)
        full_df["study_rank"] = range(1, len(full_df) + 1)
        included_df = full_df[full_df["decision"] == "include"].copy()
        uncertain_count = int((full_df["decision"] == "uncertain").sum()) if "decision" in full_df.columns else 0
        excluded_count = int((full_df["decision"] == "exclude").sum()) if "decision" in full_df.columns else 0
        self._log(f"PICO screening complete: {len(included_df)} included, {uncertain_count} uncertain, {excluded_count} excluded.")

        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            full_df.to_json(self.output_dir / "screening_results.json", orient="records", indent=2, force_ascii=False)
            included_df.to_csv(self.output_dir / "included_studies.csv", index=False)
            full_df[full_df["decision"] == "exclude"].to_csv(self.output_dir / "excluded_studies.csv", index=False)
            summary = {
                "input_records": int(len(full_df)),
                "after_basic_cleaning": int(len(full_df)),
                "included": int((full_df["decision"] == "include").sum()),
                "uncertain": int((full_df["decision"] == "uncertain").sum()),
                "excluded": int((full_df["decision"] == "exclude").sum()),
            }
            (self.output_dir / "screening_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        return full_df, included_df
