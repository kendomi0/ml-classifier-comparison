import json
import pandas as pd
import seaborn
import matplotlib.pyplot as plt
from pathlib import Path
from ml_comparison.plotting import (
    output_dir
)

TIERS = 4

TIER_FILES = {
    "tiers": "ml_comparison/cost_calculations/results_with_costs.csv",
    "silhouettes": "ml_comparison/cost_calculations/silhouette_scores.csv",
    "gaps": "ml_comparison/cost_calculations/gaps.json",
    "mins_maxes": "ml_comparison/cost_calculations/tier_mins_maxes.csv"
}

def get_silhouettes_by_dataset(silhouettes_csv: str | Path, datasets: list | dict, classes: str) -> dict:
    silhouette_df = pd.read_csv(silhouettes_csv)
    silhouette_dict = {}
    for dataset in datasets:
        silhouette_dict[dataset] = silhouette_df[silhouette_df["dataset"] == dataset].drop(columns="dataset").rename(columns={"silhouette": "Score"}).copy().to_html(
            classes=classes,
            index=False)
    return silhouette_dict


def get_gaps_by_dataset(gaps_json: str | Path) -> dict:
    with open(gaps_json, "r", encoding="utf-8") as file:
        gaps_dict = json.load(file)
    return gaps_dict


def get_tier_rows_for_dataset(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    return df[df["dataset"] == dataset].drop(columns=["median_time", "dataset"]).copy()


def is_given_group(current: pd.DataFrame, cost_tier: int, classifier: str, evaluation_method: str) -> pd.Series:
    return (current["cost_tier"] == cost_tier) & (current["classifier"] == classifier) & (current["evaluation_method"] == evaluation_method)


def get_group_normalization_methods(current: pd.DataFrame, is_target, normalization_methods: dict) -> str:
    count = (is_target).sum()
    if count > 1:
        normalizations = "all"
        if count < len(normalization_methods):
            normalizations = current["normalization_method"].tolist()
            normalizations = (", ").join(normalizations)
    else:
        normalizations = current.loc[is_target, 'normalization_method'].iloc[0]
    return normalizations


def get_grouped_row(current: pd.DataFrame, classifier: str, evaluation_method: str, cost_tier: int, normalization_methods: dict) -> dict:
    is_target = is_given_group(
        current=current,
        cost_tier=cost_tier,
        classifier=classifier,
        evaluation_method=evaluation_method
    )
    normalizations = get_group_normalization_methods(
        current=current,
        is_target=is_target,
        normalization_methods=normalization_methods
    )
    new_row = {
        'classifier': classifier,
        'evaluation method': evaluation_method,
        'normalization method': normalizations,
        "cost tier": cost_tier,
        }
    return new_row


def get_tiers_by_dataset(tiers_csv: str | Path, datasets: list | dict, normalization_methods: list | dict, classes: str) -> dict:
    costs_df = pd.read_csv(tiers_csv)
    costs_dict = {}
    for dataset in datasets:
        costs_dict[dataset] = []
        current = get_tier_rows_for_dataset(costs_df, dataset)
        groups = current.groupby(["classifier", "evaluation_method", "cost_tier"])["normalization_method"]
        for (classifier, evaluation_method, cost_tier), _ in groups:
            new_row = get_grouped_row(
                current=current,
                classifier=classifier,
                evaluation_method=evaluation_method,
                cost_tier=cost_tier,
                normalization_methods=normalization_methods
            )
            costs_dict[dataset].append(new_row)
        converted_df = pd.DataFrame(costs_dict[dataset])
        converted_df = converted_df.sort_values('cost tier')
        costs_dict[dataset] = converted_df.to_html(
            classes=classes,
            index=False
        )
    return costs_dict


MIN_MAX_COLUMN_NAME = "Median (s)"

MIN_MAX_COLUMNS = {
    "min": f"Minimum {MIN_MAX_COLUMN_NAME}",
    "max": F"Maximum {MIN_MAX_COLUMN_NAME}"
}


def get_mins_maxes_by_tier(mins_maxes_csv: str | Path, tiers: int, classes: str) -> dict:
    mins_maxes_df = pd.read_csv(mins_maxes_csv)
    mins_maxes_by_tier = {}
    for i in range(1, tiers+1):
        rows = mins_maxes_df[mins_maxes_df["cost_tier"] == i].drop(columns=["cost_tier"])
        renamed_rows = rows.rename(columns={"dataset": "Dataset", "min_median": MIN_MAX_COLUMNS['min'], "max_median": MIN_MAX_COLUMNS['max']})
        mins_maxes_by_tier[i] = renamed_rows.to_html(
            classes=classes,
            index=False
        )
    return mins_maxes_by_tier


def get_mins_maxes_by_dataset(mins_maxes_csv: str | Path, datasets: list | dict, classes: str) -> dict:
    mins_maxes_df = pd.read_csv(mins_maxes_csv)
    mins_maxes_by_dataset = {}
    for dataset in datasets:
        rows = mins_maxes_df[mins_maxes_df["dataset"] == dataset].drop(columns=["dataset"])
        renamed_rows = rows.rename(columns={"cost_tier": "Cost Tier", "min_median": MIN_MAX_COLUMNS['min'], "max_median": MIN_MAX_COLUMNS['max']})
        mins_maxes_by_dataset[dataset] = renamed_rows.to_html(
            classes=classes,
            index=False
        )
    return mins_maxes_by_dataset


def visualize_tiers(tiers_csv: str | Path, datasets: list | dict, tiers: int) -> None:
    df = pd.read_csv(tiers_csv)

    light_palette = ["#32127A", "#783012", "#127830", "#DF00FF", "#FFDD00"]
    dark_palette = ["#99FFFF", "#CC99FF", "#FF9999", "#CCFF99", "#FF99FF"]

    for dataset in datasets:
        for use_dark in [True, False]:
            if use_dark:
                theme = "dark"
                style = "dark_background"
                palette = dark_palette
            else:
                theme = "light"
                style = "default"
                palette = light_palette
            plt.style.use(style)
            dataset_df = df[df["dataset"] == dataset]
            seaborn.stripplot(
                data=dataset_df,
                x="median_time",
                hue="cost_tier",
                palette=palette[:tiers]
            )

            plt.xscale("log")

            plt.xlabel("Median Runtime (s)")
            plt.ylabel("Cost Tier")
            plt.title(f"Tiers by Runtime ({dataset.title()})")
            legend = plt.gca().get_legend()
            if legend is not None:
                legend.set_title("Cost Tier")
            plt.gca().xaxis.set_major_formatter("{x:g}")

            file_path = f"{dataset.replace(" ", "_")}_tiers_{theme}.png"
            plt.savefig(output_dir / "tier_plots" / file_path, dpi=300, bbox_inches="tight")
            plt.close()


if __name__ == "__main__":
    from ml_comparison.data import datasets_dict

    visualize_tiers(
        tiers_csv=TIER_FILES["tiers"],
        datasets=datasets_dict,
        tiers=4
    )