import numpy as np
import pandas as pd
from scipy import stats


class MetaAnalysisComputationAgent:
    """Perform valid inverse-variance meta-analysis on comparable study metrics."""

    @staticmethod
    def _metric_from_effect_type(effect_type: str) -> str:
        effect_type = str(effect_type).upper().strip()
        if effect_type in {"HR", "RR", "OR", "IRR"}:
            return "ratio"
        if effect_type == "SMD":
            return "smd"
        return "md"

    @staticmethod
    def _metric_label(metric: str) -> str:
        if metric == "ratio":
            return "HR/RR/OR"
        if metric == "smd":
            return "SMD"
        return "MD/WMD"

    def _prepare_data(self, df: pd.DataFrame):
        work = df.copy()
        initial_count = len(work)

        required_columns = ["Effect_Type", "Effect_Size", "CI_Lower", "CI_Upper"]
        for column in required_columns:
            if column not in work.columns:
                return pd.DataFrame(), initial_count, 0, None

        numeric_columns = ["Effect_Size", "CI_Lower", "CI_Upper", "Sample_Size", "P_Value"]
        for column in numeric_columns:
            if column in work.columns:
                work[column] = pd.to_numeric(work[column], errors="coerce")

        work["Effect_Type"] = work["Effect_Type"].astype(str).str.upper().str.strip()
        if "Effect_Metric" in work.columns:
            work["Effect_Metric"] = work["Effect_Metric"].astype(str).str.lower().str.strip()
        else:
            work["Effect_Metric"] = work["Effect_Type"].map(self._metric_from_effect_type)

        work = work.dropna(subset=["Effect_Metric", "Effect_Size", "CI_Lower", "CI_Upper"])
        work = work[work["CI_Upper"] > work["CI_Lower"]]
        work = work.replace([np.inf, -np.inf], np.nan)
        work = work.dropna(subset=["Effect_Size", "CI_Lower", "CI_Upper", "Effect_Metric"])

        if work.empty:
            return pd.DataFrame(), initial_count, 0, None

        dominant_metric = work["Effect_Metric"].mode().iloc[0]
        mixed_metric_excluded = int((work["Effect_Metric"] != dominant_metric).sum())
        work = work[work["Effect_Metric"] == dominant_metric].copy()

        if dominant_metric == "ratio":
            work = work[(work["Effect_Size"] > 0) & (work["CI_Lower"] > 0) & (work["CI_Upper"] > 0)]
            work["Pooled_Scale_Effect"] = np.log(work["Effect_Size"])
            work["SE"] = (np.log(work["CI_Upper"]) - np.log(work["CI_Lower"])) / (2 * 1.96)
            null_effect = 1.0
            xscale = "log"
        else:
            work["Pooled_Scale_Effect"] = work["Effect_Size"]
            work["SE"] = (work["CI_Upper"] - work["CI_Lower"]) / (2 * 1.96)
            null_effect = 0.0
            xscale = "linear"

        work["Variance"] = work["SE"] ** 2
        work = work.replace([np.inf, -np.inf], np.nan)
        work = work.dropna(subset=["Pooled_Scale_Effect", "SE", "Variance"])
        work = work[work["SE"] > 0]

        return work, initial_count, mixed_metric_excluded, dominant_metric, null_effect, xscale

    def _compute_meta_result(
        self,
        work: pd.DataFrame,
        initial_count: int,
        mixed_metric_excluded: int,
        metric: str,
        null_effect: float,
        xscale: str,
        model: str = "auto",
    ):
        y_values = work["Pooled_Scale_Effect"].to_numpy(dtype=float)
        variances = work["Variance"].to_numpy(dtype=float)
        study_count = len(work)
        model_choice = str(model or "auto").strip().lower()
        if model_choice not in {"auto", "fixed", "random"}:
            model_choice = "auto"

        fixed_weights = 1.0 / variances
        fixed_weight_sum = np.sum(fixed_weights)
        if fixed_weight_sum <= 0:
            return None

        fixed_mean = np.sum(fixed_weights * y_values) / fixed_weight_sum
        q_stat = float(np.sum(fixed_weights * (y_values - fixed_mean) ** 2))
        q_df = max(study_count - 1, 0)

        c_value = fixed_weight_sum - (np.sum(fixed_weights ** 2) / fixed_weight_sum)
        tau2 = 0.0
        if q_df > 0 and c_value > 0:
            tau2 = max(0.0, (q_stat - q_df) / c_value)

        i2 = 0.0
        if q_df > 0 and q_stat > 0:
            i2 = max(0.0, (q_stat - q_df) / q_stat) * 100.0

        heterogeneity_p_value = 1.0
        if q_df > 0:
            heterogeneity_p_value = float(1 - stats.chi2.cdf(q_stat, q_df))

        use_random = study_count > 1 and i2 >= 50.0
        if model_choice == "fixed":
            use_random = False
        elif model_choice == "random":
            use_random = study_count > 1

        if use_random:
            pooled_weights = 1.0 / (variances + tau2)
            model_label = "Random-effects (DerSimonian-Laird)"
        else:
            pooled_weights = fixed_weights
            model_label = "Fixed-effect" if study_count > 1 else "Fixed-effect (single study)"

        pooled_weight_sum = np.sum(pooled_weights)
        if pooled_weight_sum <= 0:
            return None

        pooled_mean = np.sum(pooled_weights * y_values) / pooled_weight_sum
        pooled_se = np.sqrt(1.0 / pooled_weight_sum)
        z_score = pooled_mean / pooled_se if pooled_se > 0 else 0.0
        p_value = float(2 * stats.norm.sf(abs(z_score)))

        ci_low = pooled_mean - 1.96 * pooled_se
        ci_high = pooled_mean + 1.96 * pooled_se

        if metric == "ratio":
            pooled_effect = float(np.exp(pooled_mean))
            pooled_low = float(np.exp(ci_low))
            pooled_high = float(np.exp(ci_high))
        else:
            pooled_effect = float(pooled_mean)
            pooled_low = float(ci_low)
            pooled_high = float(ci_high)

        work = work.copy()
        work["Weight"] = pooled_weights / pooled_weight_sum
        excluded_count = initial_count - len(work)

        return {
            "df": work,
            "k": int(study_count),
            "excluded": int(excluded_count),
            "mixed_type_excluded": int(mixed_metric_excluded),
            "effect_type": self._metric_label(metric),
            "effect_metric": metric,
            "model": model_label,
            "model_requested": model_choice,
            "is_random": bool(use_random),
            "q_stat": float(q_stat),
            "tau2": float(tau2),
            "i2": float(i2),
            "heterogeneity_p_value": float(heterogeneity_p_value),
            "z_score": float(z_score),
            "p_value": float(p_value),
            "pooled_effect": pooled_effect,
            "low": pooled_low,
            "high": pooled_high,
            "mean": pooled_effect,
            "null_effect": float(null_effect),
            "xscale": xscale,
        }

    def run(self, df: pd.DataFrame, model: str = "auto"):
        try:
            prepared = self._prepare_data(df)
            if prepared[0].empty:
                return None

            work, initial_count, mixed_metric_excluded, metric, null_effect, xscale = prepared
            return self._compute_meta_result(work, initial_count, mixed_metric_excluded, metric, null_effect, xscale, model=model)
        except Exception as exc:
            print(f"Error in MetaAnalysisComputationAgent: {exc}")
            return None

    def sensitivity_analysis(self, df: pd.DataFrame, model: str = "auto") -> pd.DataFrame:
        base_result = self.run(df, model=model)
        if base_result is None:
            return pd.DataFrame()

        pooled_df = base_result["df"].copy().reset_index(drop=True)
        if len(pooled_df) < 2:
            return pd.DataFrame()

        rows = []
        for index in range(len(pooled_df)):
            reduced_df = pooled_df.drop(index=index).reset_index(drop=True)
            result = self.run(reduced_df, model=model)
            if result is None:
                continue

            omitted = pooled_df.iloc[index]
            label = str(
                omitted.get("Study_ID")
                or omitted.get("PMID")
                or omitted.get("Title")
                or f"Study {index + 1}"
            ).strip()
            title = str(omitted.get("Title") or "").strip()
            rows.append(
                {
                    "omitted_study": label,
                    "omitted_title": title,
                    "remaining_studies": int(result["k"]),
                    "pooled_effect": float(result["pooled_effect"]),
                    "low": float(result["low"]),
                    "high": float(result["high"]),
                    "i2": float(result["i2"]),
                    "model": result["model"],
                    "effect_type": result["effect_type"],
                    "delta_from_full": float(result["pooled_effect"] - base_result["pooled_effect"]),
                }
            )

        return pd.DataFrame(rows)
