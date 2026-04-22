import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from meta_analysis_computation_agent import MetaAnalysisComputationAgent
from study_data_ingestion_agent import StudyDataIngestionAgent, load_column_map
from eligibility_screening_agent import EligibilityScreeningAgent, load_pico_config
from structured_pico_extraction_agent import StructuredPICOExtractionAgent
from evidence_visualization_agent import EvidenceVisualizationAgent
from pubmed_abstract_ingestion_agent import PubMedAbstractIngestionAgent
from effect_size_extraction_agent import EffectSizeExtractionAgent

SAFE_DEFAULT_MAX_STUDIES = 100
ALLOWED_EFFECT_TYPES = {"HR", "IRR", "MD", "OR", "RR", "SMD", "WMD"}
TEXT_TITLE_ALIASES = {"title", "paper_title", "article_title", "study_title"}
TEXT_ABSTRACT_ALIASES = {"abstract", "abstract_text", "summary"}
EFFECT_SIZE_VALUE_COLUMNS = {"es", "lci", "hci"}
EFFECT_SIZE_TYPE_COLUMNS = {"orhrrr", "effect_type", "etype"}


def _sniff_sep(path: Path) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            header = handle.readline()
    except OSError:
        return ","
    return ";" if header.count(";") > header.count(",") else ","


def _looks_like_pubmed_rct_csv(path: Path) -> bool:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            header = handle.readline().strip().lower()
    except OSError:
        return False
    return "abstract_id" in header and "abstract_text" in header


def _read_header_columns(path: Path) -> List[str]:
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            return [str(column) for column in pd.read_csv(path, sep=_sniff_sep(path), nrows=0).columns]
        if suffix in {".xlsx", ".xls"}:
            return [str(column) for column in pd.read_excel(path, nrows=0).columns]
        if suffix == ".json":
            return [str(column) for column in pd.read_json(path).head(0).columns]
        if suffix == ".jsonl":
            return [str(column) for column in pd.read_json(path, lines=True, nrows=1).columns]
        if suffix == ".parquet":
            return [str(column) for column in pd.read_parquet(path).head(0).columns]
    except Exception:
        return []
    return []


def inspect_dataset_schema(dataset_path: str) -> Dict[str, Any]:
    dataset = Path(dataset_path)
    files = sorted(path for path in dataset.glob("*") if path.is_file()) if dataset.is_dir() else [dataset]
    supported_files = [path for path in files if path.suffix.lower() in {".csv", ".xlsx", ".xls", ".json", ".jsonl", ".parquet"}]

    sample_columns: List[str] = []
    lowered_columns = set()
    scanned_files = 0

    for path in supported_files:
        columns = _read_header_columns(path)
        if not columns:
            continue
        scanned_files += 1
        if not sample_columns:
            sample_columns = columns[:12]
        lowered_columns.update(str(column).strip().lower() for column in columns)

    title_matches = sorted(TEXT_TITLE_ALIASES & lowered_columns)
    abstract_matches = sorted(TEXT_ABSTRACT_ALIASES & lowered_columns)
    missing_effect_values = sorted(EFFECT_SIZE_VALUE_COLUMNS - lowered_columns)
    effect_type_matches = sorted(EFFECT_SIZE_TYPE_COLUMNS & lowered_columns)
    missing_effect_columns = missing_effect_values.copy()
    if not effect_type_matches:
        missing_effect_columns.append("orhrrr/effect_type/etype")

    return {
        "exists": dataset.exists(),
        "is_dir": dataset.is_dir(),
        "supported_files": len(supported_files),
        "scanned_files": scanned_files,
        "sample_columns": sample_columns,
        "text_compatible": bool(title_matches or abstract_matches),
        "text_title_columns": title_matches,
        "text_abstract_columns": abstract_matches,
        "effect_size_compatible": not missing_effect_values and bool(effect_type_matches),
        "effect_size_type_columns": effect_type_matches,
        "missing_effect_columns": missing_effect_columns,
    }


def build_mode_compatibility_error(dataset_path: str, effect_size_dataset: bool) -> Optional[Dict[str, Any]]:
    schema = inspect_dataset_schema(dataset_path)
    sample_columns = schema.get("sample_columns") or []
    sample_text = ", ".join(sample_columns[:8]) if sample_columns else "No readable columns were detected."

    if effect_size_dataset:
        if schema.get("effect_size_compatible"):
            return None
        missing = ", ".join(schema.get("missing_effect_columns") or [])
        return {
            "ok": False,
            "stage": "load",
            "message": "Dataset is not empty, but it is not compatible with Direct effect sizes mode.",
            "tips": [
                f"Missing required effect-size columns: {missing}.",
                f"Detected columns: {sample_text}",
                "Use a dataset with es, lci, hci, and orhrrr/effect_type/etype columns.",
            ],
        }

    if schema.get("text_compatible"):
        return None
    return {
        "ok": False,
        "stage": "load",
        "message": "Dataset is not empty, but it does not contain recognizable Title or Abstract columns for screening.",
        "tips": [
            f"Detected columns: {sample_text}",
            "Provide a column map only if one of your columns really contains titles or abstracts.",
            "This app's screening mode expects study-level text data, not generic indicator tables.",
        ],
    }


def _stream_pubmed_rct_csv(
    path: Path,
    max_abstracts: Optional[int] = None,
    topic_terms: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    sep = _sniff_sep(path)
    records: List[Dict[str, Any]] = []
    terms = [term.strip().lower() for term in (topic_terms or []) if term and term.strip()]

    def matches_topic(text: str) -> bool:
        if not terms:
            return True
        lowered = text.lower()
        return any(term in lowered for term in terms)

    with open(path, "r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=sep)
        columns = {str(column).strip().lower(): column for column in reader.fieldnames or []}
        abstract_id_column = columns.get("abstract_id")
        abstract_text_column = columns.get("abstract_text")
        if not abstract_id_column or not abstract_text_column:
            raise ValueError("CSV does not look like PubMed RCT (missing abstract_id/abstract_text).")

        current_id = None
        current_lines: List[str] = []

        def flush(previous_id, lines):
            abstract = " ".join([str(line).strip() for line in lines if str(line).strip()]).strip()
            if not abstract or not matches_topic(abstract):
                return
            records.append(
                {
                    "Study_ID": str(previous_id),
                    "Title": "",
                    "Abstract": abstract,
                    "Year": "",
                    "Authors": "",
                    "Journal": "",
                    "Keywords": "",
                    "Study_Design": "",
                }
            )

        for row in reader:
            row_id = row.get(abstract_id_column)
            text = row.get(abstract_text_column, "")
            if current_id is None:
                current_id = row_id
                current_lines = [text]
            elif row_id == current_id:
                current_lines.append(text)
            else:
                flush(current_id, current_lines)
                if max_abstracts and len(records) >= max_abstracts:
                    break
                current_id = row_id
                current_lines = [text]

        if current_id is not None and (not max_abstracts or len(records) < max_abstracts):
            flush(current_id, current_lines)

    return records


def _iter_effect_size_chunks(path: Path):
    files = sorted(path.glob("*")) if path.is_dir() else [path]
    for file_path in files:
        suffix = file_path.suffix.lower()
        if suffix == ".csv":
            sep = _sniff_sep(file_path)
            yield from pd.read_csv(file_path, sep=sep, chunksize=50000)
            continue
        try:
            if suffix in {".xlsx", ".xls"}:
                yield pd.read_excel(file_path)
            elif suffix == ".parquet":
                yield pd.read_parquet(file_path)
        except Exception:
            continue


def _prepare_effect_size_chunk(chunk: pd.DataFrame, start_index: int = 0, effect_type: Optional[str] = None) -> pd.DataFrame:
    columns = {str(column).strip().lower(): column for column in chunk.columns}
    if not {"es", "lci", "hci"}.issubset(set(columns.keys())):
        return pd.DataFrame()

    effect_column = columns.get("orhrrr") or columns.get("effect_type") or columns.get("etype")
    if not effect_column:
        return pd.DataFrame()

    pmid_column = columns.get("pmid") or columns.get("id") or columns.get("study_id")
    dispo_column = columns.get("dispo")
    work = chunk.copy()

    if dispo_column:
        work[dispo_column] = pd.to_numeric(work[dispo_column], errors="coerce")
        work = work[work[dispo_column] > 0]

    work[columns["es"]] = pd.to_numeric(work[columns["es"]], errors="coerce")
    work[columns["lci"]] = pd.to_numeric(work[columns["lci"]], errors="coerce")
    work[columns["hci"]] = pd.to_numeric(work[columns["hci"]], errors="coerce")

    output = pd.DataFrame(
        {
            "Study_ID": work[pmid_column].astype(str) if pmid_column else range(start_index + 1, start_index + len(work) + 1),
            "Effect_Type": work[effect_column].astype(str).str.upper().str.strip(),
            "Effect_Size": work[columns["es"]],
            "CI_Lower": work[columns["lci"]],
            "CI_Upper": work[columns["hci"]],
        }
    ).dropna(subset=["Effect_Type", "Effect_Size", "CI_Lower", "CI_Upper"])

    output = output[output["Effect_Type"].isin(sorted(ALLOWED_EFFECT_TYPES))].copy()
    if effect_type:
        output = output[output["Effect_Type"] == effect_type].copy()
    return output


def _load_effect_size_dataset(path: Path, max_rows: Optional[int] = None, effect_type: Optional[str] = None) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    collected = 0
    for chunk in _iter_effect_size_chunks(path):
        output = _prepare_effect_size_chunk(chunk, start_index=collected, effect_type=effect_type)
        if output.empty:
            continue
        if max_rows:
            remaining = max(max_rows - collected, 0)
            if remaining == 0:
                break
            output = output.head(remaining)
        frames.append(output)
        collected += len(output)
        if max_rows and collected >= max_rows:
            break
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def preview_effect_size_dataset(path: str, max_preview: int = 20, effect_type: Optional[str] = None) -> Dict[str, Any]:
    dataset_path = Path(path)
    usable_rows = 0
    preview_frames: List[pd.DataFrame] = []
    preview_count = 0

    for chunk in _iter_effect_size_chunks(dataset_path):
        output = _prepare_effect_size_chunk(chunk, start_index=usable_rows, effect_type=effect_type)
        if output.empty:
            continue
        usable_rows += len(output)
        if preview_count < max_preview:
            sample = output.head(max_preview - preview_count)
            if not sample.empty:
                preview_frames.append(sample)
                preview_count += len(sample)

    preview_df = pd.concat(preview_frames, ignore_index=True) if preview_frames else pd.DataFrame()
    return {"usable_rows": int(usable_rows), "preview": preview_df.head(max_preview)}


def _normalize_effect_type(effect_type: Optional[str]) -> Optional[str]:
    value = str(effect_type or "").strip().upper()
    return value or None


def _filter_effect_type(df: pd.DataFrame, effect_type: Optional[str]) -> pd.DataFrame:
    target = _normalize_effect_type(effect_type)
    if not target or df.empty or "Effect_Type" not in df.columns:
        return df
    effect_series = df["Effect_Type"].astype(str).str.upper().str.strip()
    return df[effect_series == target].copy()


def _normalize_text_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Unify possible column names coming from different collectors.
    Guarantees at least:
      Study_ID, Title, Abstract, Year, Authors, Journal, Keywords, Study_Design
    and removes rows with empty Abstract.
    """
    normalized: List[Dict[str, Any]] = []

    for idx, row in enumerate(records):
        if row is None:
            continue

        # Handle both dict and pandas row-like objects
        item = dict(row)

        study_id = (
            item.get("Study_ID")
            or item.get("study_id")
            or item.get("pmid")
            or item.get("id")
            or f"study_{idx + 1}"
        )

        title = (
            item.get("Title")
            or item.get("title")
            or item.get("study_title")
            or ""
        )

        abstract = (
            item.get("Abstract")
            or item.get("abstract")
            or item.get("abstract_text")
            or item.get("summary")
            or ""
        )

        year = item.get("Year") or item.get("year") or ""
        authors = item.get("Authors") or item.get("authors") or ""
        journal = item.get("Journal") or item.get("journal") or ""
        keywords = item.get("Keywords") or item.get("keywords") or ""
        study_design = item.get("Study_Design") or item.get("study_design") or ""

        abstract = str(abstract).strip()
        title = str(title).strip()

        if not abstract:
            continue

        normalized.append(
            {
                "Study_ID": str(study_id),
                "Title": title,
                "Abstract": abstract,
                "Year": str(year).strip(),
                "Authors": str(authors).strip(),
                "Journal": str(journal).strip(),
                "Keywords": str(keywords).strip(),
                "Study_Design": str(study_design).strip(),
            }
        )

    return normalized


def _apply_topic_filter(records: List[Dict[str, Any]], topic_terms: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    terms = [term.strip().lower() for term in topic_terms if term and term.strip()]
    base_df = EligibilityScreeningAgent._normalize_columns(pd.DataFrame(records))
    extractor = StructuredPICOExtractionAgent(use_llm=False)

    def _score(row: pd.Series) -> Tuple[float, List[str]]:
        combined_text = f"{row.get('Title', '')} {row.get('Abstract', '')}".strip()
        combined_score, combined_matches = extractor.score_match(combined_text, terms)
        title_score, title_matches = extractor.score_match(str(row.get("Title", "")), terms)
        score = min(1.0, 0.8 * combined_score + 0.2 * title_score)
        matched = EligibilityScreeningAgent._unique_terms(combined_matches + title_matches)
        return round(score, 3), matched

    scored = base_df.apply(_score, axis=1)
    base_df["topic_score"] = scored.apply(lambda item: item[0])
    base_df["topic_matches"] = scored.apply(lambda item: ", ".join(item[1]))
    base_df["decision"] = base_df["topic_score"].apply(
        lambda score: "include" if score >= 0.45 else ("uncertain" if score >= 0.22 else "exclude")
    )
    base_df["confidence_score"] = base_df["topic_score"].apply(
        lambda score: round(min(0.99, 0.18 + 0.78 * score), 3) if score > 0 else 0.0
    )
    base_df["pico_score"] = base_df["confidence_score"]
    base_df["reason"] = base_df["topic_score"].apply(
        lambda score: "Topic match found" if score >= 0.45 else ("Partial topic overlap" if score >= 0.22 else "No topic term matched")
    )
    base_df.loc[base_df["topic_matches"].astype(str).str.strip() != "", "reason"] = base_df["topic_matches"].apply(
        lambda value: f"Matched topic terms: {value}"
    )
    base_df = base_df.sort_values(["topic_score", "confidence_score"], ascending=False).reset_index(drop=True)
    base_df["study_rank"] = range(1, len(base_df) + 1)
    included_df = base_df[base_df["decision"] == "include"].copy()
    return base_df, included_df


def make_study_key(row: Dict[str, Any]) -> str:
    payload = {
        "Study_ID": str(row.get("Study_ID", "")).strip(),
        "Title": str(row.get("Title", "")).strip(),
        "Abstract": str(row.get("Abstract", "")).strip(),
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def ensure_study_keys(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame()

    output = df.copy()
    if "study_key" not in output.columns:
        output["study_key"] = output.apply(lambda row: make_study_key(row.to_dict()), axis=1)
    return output


def load_text_records(
    dataset_path: str,
    column_map_path: Optional[str] = None,
    topic_terms: Optional[List[str]] = None,
    max_records: Optional[int] = None,
) -> List[Dict[str, Any]]:
    dataset = Path(dataset_path)
    column_map = load_column_map(column_map_path)
    target_limit = int(max_records) if max_records not in (None, 0, "", "0") else None

    if dataset.is_dir():
        csv_files = list(dataset.glob("*.csv"))
        if csv_files:
            records: List[Dict[str, Any]] = []
            for file_path in csv_files:
                remaining = None if target_limit is None else max(target_limit - len(records), 0)
                if remaining == 0:
                    break
                if _looks_like_pubmed_rct_csv(file_path):
                    records.extend(_stream_pubmed_rct_csv(file_path, max_abstracts=remaining, topic_terms=topic_terms))
                else:
                    records.extend(StudyDataIngestionAgent(str(file_path), column_map, nrows=remaining).run())
        else:
            records = PubMedAbstractIngestionAgent(dataset, max_abstracts=target_limit).load().to_dict("records")
    else:
        if dataset.suffix.lower() == ".csv" and _looks_like_pubmed_rct_csv(dataset):
            records = _stream_pubmed_rct_csv(dataset, max_abstracts=target_limit, topic_terms=topic_terms)
        else:
            records = StudyDataIngestionAgent(str(dataset), column_map, nrows=target_limit).run()

    return _normalize_text_records(records)


def screen_records(
    records: List[Dict[str, Any]],
    pico_path: Optional[str] = None,
    topic_terms: Optional[List[str]] = None,
    logger=print,
) -> Dict[str, Any]:
    def log(message: str):
        if logger:
            logger(message)

    if not records:
        return {
            "ok": False,
            "stage": "load",
            "message": "Dataset is empty after loading. No valid non-empty abstracts were found.",
            "tips": [
                "Check whether your dataset uses abstract_text instead of abstract.",
                "Make sure the file actually contains non-empty abstract rows.",
                "If needed, provide a column map file.",
            ],
        }

    pico_config = load_pico_config(pico_path) if pico_path else None

    if topic_terms:
        log("STEP 2: Topic filtering")
        full_df, included_df = _apply_topic_filter(records, topic_terms)
    else:
        if pico_config is None:
            return {
                "ok": False,
                "stage": "config",
                "message": "PICO config is required unless topic terms are provided.",
            }

        log("STEP 2: PICO screening")
        filter_agent = EligibilityScreeningAgent(records, pico_config, output_dir=None, logger=log)
        if not filter_agent.use_llm:
            log(f"LLM fallback disabled: {filter_agent.llm_status}")
        full_df, included_df = filter_agent.run()

    full_df = ensure_study_keys(full_df)
    included_df = ensure_study_keys(included_df)
    screening_summary = {
        "input_records": int(len(full_df)),
        "after_basic_cleaning": int(len(full_df)),
        "included": int((full_df["decision"] == "include").sum()),
        "uncertain": int((full_df["decision"] == "uncertain").sum()) if "decision" in full_df.columns else 0,
        "excluded": int((full_df["decision"] == "exclude").sum()) if "decision" in full_df.columns else int(len(full_df) - len(included_df)),
    }
    return {
        "ok": True,
        "full_df": full_df,
        "included_df": included_df,
        "screening_summary": screening_summary,
    }


def select_screened_studies(full_df: pd.DataFrame, decision_filter: str = "include+uncertain", max_studies: Optional[int] = None, logger=print) -> pd.DataFrame:
    def log(message: str):
        if logger:
            logger(message)

    if full_df is None or full_df.empty:
        return pd.DataFrame()

    work = ensure_study_keys(full_df)
    decision_filter = (decision_filter or "include+uncertain").lower().strip()
    if "decision" in work.columns and decision_filter == "include":
        work = work[work["decision"] == "include"].copy()
    elif "decision" in work.columns:
        work = work[work["decision"].isin(["include", "uncertain"])].copy()

    sort_columns = [column for column in ["confidence_score", "pico_score"] if column in work.columns]
    if sort_columns:
        work = work.sort_values(sort_columns, ascending=False)

    if max_studies and len(work) > int(max_studies):
        log(f"Limiting the meta-analysis set to the top {int(max_studies)} screened studies.")
        work = work.head(int(max_studies))

    return work.reset_index(drop=True)


def extract_effect_sizes(studies_df: pd.DataFrame, logger=print) -> pd.DataFrame:
    if studies_df is None or studies_df.empty:
        return pd.DataFrame()

    agent = EffectSizeExtractionAgent(use_llm=True, logger=logger)
    if logger and not agent.use_llm:
        logger(f"LLM fallback disabled: {agent.llm_status}")
    output = agent.run(ensure_study_keys(studies_df))
    return ensure_study_keys(output)


def load_full_effect_size_dataset(dataset_path: str) -> pd.DataFrame:
    return ensure_study_keys(_load_effect_size_dataset(Path(dataset_path), max_rows=None, effect_type=None))


def filter_effect_sizes(df: pd.DataFrame, effect_type: Optional[str] = None) -> pd.DataFrame:
    return ensure_study_keys(_filter_effect_type(df, effect_type))


def run_pipeline(
    dataset_path: str,
    pico_path: Optional[str] = None,
    output_dir: str = "outputs",
    column_map_path: Optional[str] = None,
    effect_type: Optional[str] = None,
    model: str = "auto",
    max_studies: Optional[int] = None,
    decision_filter: str = "include+uncertain",
    topic_terms: Optional[List[str]] = None,
    effect_size_dataset: bool = False,
    logger=print,
) -> Dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    def log(message: str):
        if logger:
            logger(message)

    try:
        max_studies = int(max_studies) if max_studies not in (None, 0, "", "0") else None
    except (TypeError, ValueError):
        max_studies = None

    if max_studies is None:
        max_studies = SAFE_DEFAULT_MAX_STUDIES
        log(f"Using safe default max_studies={SAFE_DEFAULT_MAX_STUDIES} to avoid memory issues.")

    effect_type = _normalize_effect_type(effect_type)
    if effect_type and effect_type not in ALLOWED_EFFECT_TYPES:
        supported_types = ", ".join(sorted(ALLOWED_EFFECT_TYPES))
        return {
            "ok": False,
            "stage": "config",
            "message": f"Unsupported effect type filter '{effect_type}'. Choose one of: {supported_types}.",
            "output_dir": str(output_path),
        }

    pico_config = load_pico_config(pico_path) if pico_path else None
    dataset = Path(dataset_path)
    column_map = load_column_map(column_map_path)

    try:
        if effect_size_dataset:
            log("STEP 1: Load effect-size dataset")
            schema_error = build_mode_compatibility_error(str(dataset), effect_size_dataset=True)
            if schema_error:
                schema_error["output_dir"] = str(output_path)
                return schema_error
            stats_df = _load_effect_size_dataset(dataset, max_rows=max_studies, effect_type=effect_type)
            if stats_df.empty:
                suffix = f" for effect type {effect_type}" if effect_type else ""
                return {
                    "ok": False,
                    "stage": "load",
                    "message": f"Effect-size dataset has no usable rows{suffix} after numeric cleaning. Make sure some rows have dispo>0 and valid es/lci/hci/orhrrr values.",
                    "output_dir": str(output_path),
                }

            if effect_type:
                log(f"Loaded direct effect sizes restricted to {effect_type}")

            screening_summary = {
                "input_records": int(len(stats_df)),
                "after_basic_cleaning": int(len(stats_df)),
                "included": int(len(stats_df)),
                "uncertain": 0,
                "excluded": 0,
            }
            selected_df = stats_df.copy()
            stats_df.to_csv(output_path / "extracted_statistics.csv", index=False)
            selected_df.to_csv(output_path / "selected_for_meta.csv", index=False)

        else:
            log("STEP 1: Load abstract dataset")
            schema_error = build_mode_compatibility_error(str(dataset), effect_size_dataset=False)
            if schema_error:
                schema_error["output_dir"] = str(output_path)
                return schema_error
            load_rows = max(max_studies * 4, 300)

            if dataset.is_dir():
                csv_files = list(dataset.glob("*.csv"))
                if csv_files:
                    records = []
                    for file_path in csv_files:
                        remaining = max(load_rows - len(records), 0)
                        if remaining == 0:
                            break
                        if _looks_like_pubmed_rct_csv(file_path):
                            records.extend(_stream_pubmed_rct_csv(file_path, max_abstracts=remaining, topic_terms=topic_terms))
                        else:
                            records.extend(StudyDataIngestionAgent(str(file_path), column_map, nrows=remaining).run())
                else:
                    records = PubMedAbstractIngestionAgent(dataset, max_abstracts=load_rows).load().to_dict("records")
            else:
                if dataset.suffix.lower() == ".csv" and _looks_like_pubmed_rct_csv(dataset):
                    records = _stream_pubmed_rct_csv(dataset, max_abstracts=load_rows, topic_terms=topic_terms)
                else:
                    records = StudyDataIngestionAgent(str(dataset), column_map, nrows=load_rows).run()

            # IMPORTANT FIX
            records = _normalize_text_records(records)

            if not records:
                return {
                    "ok": False,
                    "stage": "load",
                    "message": "Dataset is empty after loading. No valid non-empty abstracts were found.",
                    "output_dir": str(output_path),
                    "tips": [
                        "Check whether your dataset uses abstract_text instead of abstract.",
                        "Make sure the file actually contains non-empty abstract rows.",
                        "If needed, provide a column map file.",
                    ],
                }

            if topic_terms:
                log("STEP 2: Topic filtering")
                full_df, included_df = _apply_topic_filter(records, topic_terms)
            else:
                if pico_config is None:
                    return {
                        "ok": False,
                        "stage": "config",
                        "message": "PICO config is required unless topic terms are provided.",
                        "output_dir": str(output_path),
                    }

                log("STEP 2: PICO screening")
                filter_agent = EligibilityScreeningAgent(records, pico_config, output_dir=str(output_path), logger=log)
                if not filter_agent.use_llm:
                    log(f"LLM fallback disabled: {filter_agent.llm_status}")
                full_df, included_df = filter_agent.run()

            screening_summary = {
                "input_records": int(len(full_df)),
                "after_basic_cleaning": int(len(full_df)),
                "included": int((full_df["decision"] == "include").sum()),
                "uncertain": int((full_df["decision"] == "uncertain").sum()) if "decision" in full_df.columns else 0,
                "excluded": int((full_df["decision"] == "exclude").sum()) if "decision" in full_df.columns else int(len(full_df) - len(included_df)),
            }
            full_df.to_csv(output_path / "screening_results.csv", index=False)

            if included_df.empty:
                return {
                    "ok": False,
                    "stage": "filter",
                    "message": "No studies passed screening.",
                    "output_dir": str(output_path),
                    "screening_summary": screening_summary,
                    "tips": [
                        "Try simpler topic keywords.",
                        "For PICO, leave Comparison empty first.",
                        "Use Population and Outcome terms that match your dataset.",
                    ],
                }

            decision_filter = (decision_filter or "include+uncertain").lower().strip()
            if decision_filter == "include+uncertain":
                selected_df = full_df[full_df["decision"].isin(["include", "uncertain"])].copy()
            else:
                selected_df = included_df.copy()

            sort_columns = [column for column in ["confidence_score", "pico_score"] if column in selected_df.columns]
            if sort_columns:
                selected_df = selected_df.sort_values(sort_columns, ascending=False)

            if len(selected_df) > max_studies:
                log(f"Limiting the meta-analysis set to the top {max_studies} screened studies.")
                selected_df = selected_df.head(max_studies)

            selected_df.to_csv(output_path / "selected_for_meta.csv", index=False)

            log("STEP 3: Effect size extraction")
            stats_agent = EffectSizeExtractionAgent(use_llm=True, logger=log)
            if not stats_agent.use_llm:
                log(f"LLM fallback disabled: {stats_agent.llm_status}")
            stats_df = stats_agent.run(selected_df)

            if effect_type and not stats_df.empty:
                log(f"Filtering extracted effects to {effect_type}")
                stats_df = _filter_effect_type(stats_df, effect_type)

            stats_df.to_csv(output_path / "extracted_statistics.csv", index=False)

            if stats_df.empty:
                message = "Studies passed screening, but no effect sizes were found in the abstracts."
                if effect_type:
                    message = f"Effect sizes were extracted, but none matched the requested effect type ({effect_type})."
                return {
                    "ok": False,
                    "stage": "extract",
                    "message": message,
                    "output_dir": str(output_path),
                    "screening_summary": screening_summary,
                    "tips": [
                        "Use abstracts that report HR/RR/OR/MD/SMD with 95% CI.",
                        "Try more focused topic terms.",
                        "This dataset may be better for screening demo than final meta-analysis.",
                    ],
                }

        (output_path / "screening_summary.json").write_text(json.dumps(screening_summary, indent=2), encoding="utf-8")

        log("STEP 4: Meta-analysis")
        meta_agent = MetaAnalysisComputationAgent()
        meta = meta_agent.run(stats_df, model=model)
        if meta is None:
            return {
                "ok": False,
                "stage": "meta",
                "message": "Meta-analysis could not be computed.",
                "output_dir": str(output_path),
                "screening_summary": screening_summary,
            }

        meta_df = meta["df"]
        meta_df.to_csv(output_path / "meta_analysis_dataset.csv", index=False)
        meta_serializable = {key: value for key, value in meta.items() if key != "df"}
        (output_path / "meta_result.json").write_text(json.dumps(meta_serializable, indent=2), encoding="utf-8")
        sensitivity_df = meta_agent.sensitivity_analysis(meta_df, model=model)
        sensitivity_path = output_path / "sensitivity_analysis.csv"
        if sensitivity_df is not None and not sensitivity_df.empty:
            sensitivity_df.to_csv(sensitivity_path, index=False)

        log("STEP 5: Plotting and sensitivity analysis")
        plotter = EvidenceVisualizationAgent()
        forest_path = output_path / "forest_plot.png"
        funnel_path = output_path / "funnel_plot.png"
        sensitivity_plot_path = output_path / "sensitivity_plot.png"
        plotter.render_forest(meta_df, meta, save_path=forest_path)
        plotter.render_funnel(meta_df, meta, save_path=funnel_path)
        plotter.render_sensitivity(sensitivity_df, meta, save_path=sensitivity_plot_path)

        return {
            "ok": True,
            "output_dir": str(output_path),
            "screening_summary": screening_summary,
            "memory_note": f"Loaded and displayed lightweight previews only. max_studies={max_studies}.",
            "screening_results_path": str(output_path / "screening_results.csv") if (output_path / "screening_results.csv").exists() else None,
            "selected_for_meta": str(output_path / "selected_for_meta.csv"),
            "stats_path": str(output_path / "extracted_statistics.csv"),
            "meta": meta_serializable,
            "forest_plot": str(forest_path),
            "funnel_plot": str(funnel_path),
            "sensitivity_path": str(sensitivity_path) if sensitivity_path.exists() else None,
            "sensitivity_plot": str(sensitivity_plot_path),
        }

    except Exception as exc:
        return {
            "ok": False,
            "stage": "runtime",
            "message": f"Unexpected error: {exc}",
            "output_dir": str(output_path),
        }


def main():
    parser = argparse.ArgumentParser(description="Stable multi-mode meta-analysis pipeline")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--pico", default=None)
    parser.add_argument("--column-map", default=None)
    parser.add_argument("--effect-type", default=None)
    parser.add_argument("--model", default="auto", choices=["auto", "fixed", "random"])
    parser.add_argument("--max-studies", default=None, type=int)
    parser.add_argument("--decision-filter", default="include+uncertain", choices=["include", "include+uncertain"])
    parser.add_argument("--topic-terms", default=None)
    parser.add_argument("--effect-size-dataset", action="store_true")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    topic_terms = [term.strip() for term in args.topic_terms.split(",") if term.strip()] if args.topic_terms else None
    if not args.effect_size_dataset and not args.pico and not topic_terms:
        print("Error: provide --pico or --topic-terms unless using --effect-size-dataset")
        sys.exit(1)

    result = run_pipeline(
        dataset_path=args.dataset,
        pico_path=args.pico,
        output_dir=args.output_dir,
        column_map_path=args.column_map,
        effect_type=args.effect_type,
        model=args.model,
        max_studies=args.max_studies,
        decision_filter=args.decision_filter,
        topic_terms=topic_terms,
        effect_size_dataset=args.effect_size_dataset,
        logger=print,
    )
    if not result.get("ok"):
        print(f"Error ({result.get('stage')}): {result.get('message')}")
        sys.exit(1)

    print(f"Done. Outputs saved to: {result.get('output_dir')}")


if __name__ == "__main__":
    main()
