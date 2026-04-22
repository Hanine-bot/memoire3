import matplotlib.pyplot as plt
import numpy as np


class EvidenceVisualizationAgent:
    @staticmethod
    def _study_labels(df):
        for column in ["Study_ID", "PMID", "Title"]:
            if column in df.columns:
                return [str(value) for value in df[column].tolist()]
        return [str(index + 1) for index in range(len(df))]

    def render_forest(self, df, res, save_path=None):
        if df is None or df.empty:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.text(0.5, 0.5, "No data to plot", ha="center", va="center")
            ax.axis("off")
        else:
            plot_df = df.copy().sort_values(by="Effect_Size", ascending=True).reset_index(drop=True)
            study_count = len(plot_df)
            fig_height = max(4, study_count * 0.45 + 2.5)
            fig, ax = plt.subplots(figsize=(10, fig_height))

            y_positions = np.arange(study_count, 0, -1)
            ax.hlines(y_positions, plot_df["CI_Lower"], plot_df["CI_Upper"], color="black", linewidth=1)

            if "Weight" in plot_df.columns:
                marker_sizes = 40 + (plot_df["Weight"].to_numpy() * 500)
            else:
                marker_sizes = np.full(study_count, 70)

            ax.scatter(plot_df["Effect_Size"], y_positions, s=marker_sizes, marker="s", color="black", zorder=3, label="Studies")

            pooled_y = 0
            pooled_effect = res["pooled_effect"]
            pooled_low = res["low"]
            pooled_high = res["high"]
            ax.errorbar(
                pooled_effect,
                pooled_y,
                xerr=[[pooled_effect - pooled_low], [pooled_high - pooled_effect]],
                fmt="D",
                color="crimson",
                capsize=4,
                markersize=8,
                zorder=4,
                label="Pooled",
            )

            ax.axvline(res.get("null_effect", 1.0), color="gray", linestyle="--", linewidth=1)
            if res.get("xscale") == "log":
                ax.set_xscale("log")

            y_labels = self._study_labels(plot_df) + ["Pooled"]
            ax.set_yticks(np.append(y_positions, pooled_y))
            ax.set_yticklabels(y_labels)
            ax.set_ylim(-1, study_count + 1)
            ax.set_xlabel(res.get("effect_type", "Effect"))
            ax.set_title(f"Forest Plot ({res.get('model', 'Meta-analysis')}) | I^2={res.get('i2', 0):.1f}%")
            ax.grid(axis="x", linestyle="--", alpha=0.25)
            ax.legend(loc="best")
            fig.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=200, bbox_inches="tight")
            plt.close(fig)
        return fig

    def render_funnel(self, df, res, save_path=None):
        if df is None or df.empty or "SE" not in df.columns:
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.text(0.5, 0.5, "Not enough data for funnel plot", ha="center", va="center")
            ax.axis("off")
        else:
            plot_df = df.copy().dropna(subset=["Effect_Size", "SE"])
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.scatter(plot_df["Effect_Size"], plot_df["SE"], alpha=0.8)
            ax.invert_yaxis()
            ax.set_xlabel(res.get("effect_type", "Effect"))
            ax.set_ylabel("SE")
            ax.set_title("Funnel Plot")
            ax.grid(alpha=0.2)
            fig.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=200, bbox_inches="tight")
            plt.close(fig)
        return fig

    def render_sensitivity(self, sensitivity_df, meta_res, save_path=None):
        if sensitivity_df is None or sensitivity_df.empty:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.text(0.5, 0.5, "Not enough studies for sensitivity analysis", ha="center", va="center")
            ax.axis("off")
        else:
            plot_df = sensitivity_df.copy().sort_values(by="pooled_effect", ascending=True).reset_index(drop=True)
            plot_df["label"] = plot_df["omitted_study"].astype(str)
            fig_height = max(4, len(plot_df) * 0.42 + 2.0)
            fig, ax = plt.subplots(figsize=(10, fig_height))

            y_positions = np.arange(len(plot_df), 0, -1)
            xerr = np.vstack(
                [
                    plot_df["pooled_effect"].to_numpy() - plot_df["low"].to_numpy(),
                    plot_df["high"].to_numpy() - plot_df["pooled_effect"].to_numpy(),
                ]
            )
            ax.errorbar(
                plot_df["pooled_effect"],
                y_positions,
                xerr=xerr,
                fmt="o",
                color="#11335d",
                ecolor="#0c7c86",
                capsize=4,
                markersize=5,
            )
            ax.axvline(meta_res.get("pooled_effect", 0.0), color="crimson", linestyle="--", linewidth=1.4, label="Full model")
            ax.axvline(meta_res.get("null_effect", 1.0), color="gray", linestyle=":", linewidth=1, label="Null effect")
            if meta_res.get("xscale") == "log":
                ax.set_xscale("log")

            ax.set_yticks(y_positions)
            ax.set_yticklabels(plot_df["label"].tolist())
            ax.set_ylim(0, len(plot_df) + 1)
            ax.set_xlabel(meta_res.get("effect_type", "Effect"))
            ax.set_title("Leave-One-Out Sensitivity Analysis")
            ax.grid(axis="x", linestyle="--", alpha=0.25)
            ax.legend(loc="best")
            fig.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=200, bbox_inches="tight")
            plt.close(fig)
        return fig
