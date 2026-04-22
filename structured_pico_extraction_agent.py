import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from llm_utils import build_ollama_llm


@dataclass
class Candidate:
    text: str
    confidence: float
    source_sentence: str
    method: str = "rule"


class StructuredPICOExtractionAgent:
    def __init__(self, use_llm: bool = True, model: str = "llama3.2:1b"):
        self.population_patterns = [
            r"(?:adults?|children|elderly|patients|subjects|participants)\s+(?:with|having|diagnosed with)\s+([^.;]+)",
            r"(\d+)\s+(?:adults?|children|patients|subjects|participants)\b([^.;]*)",
            r"patients?\s+(?:were|was)\s+([^.;]+)",
            r"in\s+patients?\s+with\s+([^.;]+)",
        ]
        self.intervention_patterns = [
            r"(?:treated with|received|assigned to|allocated to|underwent|administered)\s+([^.;]+)",
            r"randomized to\s+([^.;]+?)(?:\s+or\s+|\s+versus\s+|\s+vs\.?\s+|\s+compared with\s+|[.;]|$)",
            r"intervention(?: group)?\s*(?:received|was given)?\s*([^.;]+)",
            r"therapy\s+with\s+([^.;]+)",
        ]
        self.comparison_patterns = [
            r"(?:compared with|versus|vs\.?|against)\s+([^.;]+)",
            r"(placebo|standard care|usual care|control group|controls?)",
            r"comparison(?: group)?\s*(?:received|was given)?\s*([^.;]+)",
        ]
        self.outcome_patterns = [
            r"(?:primary|secondary)\s+outcome(?:s)?\s+(?:was|were)\s+([^.;]+)",
            r"(?:endpoint|end point)(?:s)?\s+(?:was|were)\s+([^.;]+)",
            r"(?:change in|reduction in|increase in|improvement in|assessed|measured)\s+([^.;]+)",
            r"(?:mortality|survival|response rate|liver function|glycemic control|blood pressure)([^.;]*)",
        ]
        self.llm, self.llm_status = build_ollama_llm(model=model, temperature=0, use_llm=use_llm)
        self.use_llm = self.llm is not None

    @staticmethod
    def _sentences(text: str) -> List[str]:
        text = re.sub(r"\s+", " ", text or "").strip()
        if not text:
            return []
        parts = re.split(r"(?<=[.!?])\s+", text)
        return [part.strip() for part in parts if part.strip()]

    @staticmethod
    def _rule_confidence(sentence: str, match_text: str, base: float = 0.65) -> float:
        bonus = 0.0
        sentence_lower = sentence.lower()
        if any(keyword in sentence_lower for keyword in ["randomized", "trial", "placebo", "primary outcome", "assigned", "survival"]):
            bonus += 0.12
        if len(match_text.split()) >= 2:
            bonus += 0.08
        return min(0.98, base + bonus)

    def _extract_best(self, sentences: List[str], patterns: List[str], base: float):
        best = None
        for sentence in sentences:
            for pattern in patterns:
                match = re.search(pattern, sentence, flags=re.IGNORECASE)
                if match:
                    text = next((group for group in match.groups()[::-1] if group), match.group(0)).strip(" ,;:-")
                    if len(text) < 2:
                        text = match.group(0).strip(" ,;:-")
                    candidate = Candidate(
                        text=text,
                        confidence=self._rule_confidence(sentence, text, base),
                        source_sentence=sentence,
                        method="rule",
                    )
                    if best is None or candidate.confidence > best.confidence:
                        best = candidate
        return best

    def _extract_via_llm(self, text: str) -> Dict[str, Candidate]:
        if not self.llm or not text.strip():
            return {}

        prompt = f"""
Extract PICO from this abstract.
Return strict JSON with keys: population, intervention, comparison, outcome.
Each key must be an object with keys: text, confidence.
Use confidence between 0 and 1.
If missing, use {{"text": null, "confidence": 0}}.
Abstract:
{text}
"""
        try:
            response = self.llm.invoke(prompt)
            match = re.search(r"\{.*\}", response, re.DOTALL)
            if not match:
                return {}
            data = json.loads(match.group())
            output: Dict[str, Candidate] = {}
            for key in ["population", "intervention", "comparison", "outcome"]:
                item = data.get(key) or {}
                text_value = item.get("text")
                confidence = float(item.get("confidence") or 0.0)
                if text_value:
                    output[key] = Candidate(
                        text=str(text_value).strip(),
                        confidence=max(0.0, min(confidence, 0.99)),
                        source_sentence="llm",
                        method="llm",
                    )
            return output
        except Exception:
            return {}

    def extract(self, title: str, abstract: str) -> Dict:
        text = f"{title}. {abstract}".strip()
        sentences = self._sentences(text)
        rule_candidates = {
            "population": self._extract_best(sentences, self.population_patterns, 0.60),
            "intervention": self._extract_best(sentences, self.intervention_patterns, 0.66),
            "comparison": self._extract_best(sentences, self.comparison_patterns, 0.62),
            "outcome": self._extract_best(sentences, self.outcome_patterns, 0.68),
        }
        llm_needed = any(candidate is None or candidate.confidence < 0.72 for candidate in rule_candidates.values())
        llm_candidates = self._extract_via_llm(text) if llm_needed else {}

        def choose(key: str):
            rule_candidate = rule_candidates.get(key)
            llm_candidate = llm_candidates.get(key)
            if llm_candidate and (rule_candidate is None or llm_candidate.confidence > rule_candidate.confidence + 0.05 or (not rule_candidate.text and llm_candidate.text)):
                return llm_candidate
            return rule_candidate

        chosen = {key: choose(key) for key in ["population", "intervention", "comparison", "outcome"]}
        overall = sum((candidate.confidence if candidate else 0.0) for candidate in chosen.values()) / 4.0

        def as_dict(candidate: Optional[Candidate]):
            if candidate is None:
                return {"text": None, "confidence": 0.0, "source_sentence": None, "method": None}
            return {
                "text": candidate.text,
                "confidence": round(candidate.confidence, 3),
                "source_sentence": candidate.source_sentence,
                "method": candidate.method,
            }

        return {
            "population": as_dict(chosen["population"]),
            "intervention": as_dict(chosen["intervention"]),
            "comparison": as_dict(chosen["comparison"]),
            "outcome": as_dict(chosen["outcome"]),
            "overall_confidence": round(overall, 3),
        }

    @staticmethod
    def _normalize_match_text(value: Optional[str]) -> str:
        text = re.sub(r"[^a-z0-9]+", " ", str(value or "").lower())
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _stem_token(token: str) -> str:
        if len(token) > 4 and token.endswith("ies"):
            return token[:-3] + "y"
        for suffix in ["ing", "ers", "er", "ed", "es", "s"]:
            if len(token) > 4 and token.endswith(suffix):
                return token[: -len(suffix)]
        return token

    @classmethod
    def _tokenize_match_text(cls, value: Optional[str]) -> List[str]:
        normalized = cls._normalize_match_text(value)
        if not normalized:
            return []
        return [cls._stem_token(token) for token in normalized.split() if token]

    @classmethod
    def score_match(cls, extracted_text: Optional[str], target_terms: List[str]) -> Tuple[float, List[str]]:
        if not target_terms:
            return 1.0, []
        if not extracted_text:
            return 0.0, []

        normalized_text = cls._normalize_match_text(extracted_text)
        text_tokens = set(cls._tokenize_match_text(extracted_text))
        matched: List[str] = []
        term_scores: List[float] = []

        for term in target_terms:
            normalized_term = cls._normalize_match_text(term)
            if not normalized_term:
                continue

            term_tokens = set(cls._tokenize_match_text(term))
            overlap = len(term_tokens & text_tokens) / len(term_tokens) if term_tokens else 0.0
            exact_phrase = normalized_term in normalized_text or normalized_text in normalized_term

            if exact_phrase:
                score = 1.0
            elif overlap >= 0.8:
                score = 0.9
            elif overlap >= 0.6:
                score = 0.72
            elif overlap >= 0.4:
                score = 0.5
            elif any(token in text_tokens for token in term_tokens if len(token) >= 5):
                score = 0.32
            else:
                score = 0.0

            term_scores.append(score)
            if score >= 0.45:
                matched.append(term)

        if not term_scores or max(term_scores) <= 0:
            return 0.0, []
        return round(sum(term_scores) / len(term_scores), 3), matched
