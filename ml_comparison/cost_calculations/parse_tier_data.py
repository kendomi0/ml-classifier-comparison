import json
import pandas as pd
import seaborn
import matplotlib.pyplot as plt
from ml_comparison.utils import (
    load_json,
    save_json
)
from pathlib import Path
from ml_comparison.plotting import (
    BASE_DIR,
    output_dir
)

TIERS = 4

OUTPUT_PATH = lambda path: BASE_DIR / "cost_calculations" / path


TIER_OUTPUT_PATHS = {
    "tiers": OUTPUT_PATH("tiers_by_dataset_html.json"),
    "silhouettes": OUTPUT_PATH("silhouettes_by_dataset_html.json"),
    "mm_by_dataset": OUTPUT_PATH("mins_maxes_by_dataset_html.json"),
    "mm_by_cost_tier": OUTPUT_PATH("mins_maxes_by_cost_tier_html.json")
}


TIER_FILES = {
    "tiers": pd.read_csv("ml_comparison/cost_calculations/results_with_costs.csv"),
    "silhouettes": pd.read_csv("ml_comparison/cost_calculations/silhouette_scores.csv"),
    "gaps": "ml_comparison/cost_calculations/gaps.json",
    "mins_maxes": pd.read_csv("ml_comparison/cost_calculations/tier_mins_maxes.csv")
}


def get_silhouettes_by_dataset(silhouettes_df: pd.DataFrame, datasets: list | dict, classes: str, path: str | Path) -> None:
    silhouettes_df = silhouettes_df.copy()
    silhouette_dict = {}
    for dataset in datasets:
        silhouette_dict[dataset] = silhouettes_df[silhouettes_df["dataset"] == dataset].drop(columns="dataset").rename(columns={"silhouette": "Score"}).copy().to_html(
            classes=classes,
            index=False)
    save_json(silhouette_dict, path)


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


def get_tiers_by_dataset(costs_df: pd.DataFrame, datasets: list | dict, normalization_methods: list | dict, classes: str, path: str | Path) -> None:
    costs_df = costs_df.copy()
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
    save_json(costs_dict, path)


MIN_MAX_COLUMN_NAME = "Median (s)"

MIN_MAX_COLUMNS = {
    "min": f"Minimum {MIN_MAX_COLUMN_NAME}",
    "max": F"Maximum {MIN_MAX_COLUMN_NAME}"
}


def get_min_maxes_by_category(category: str, category_items: list | dict | int, mins_maxes_df: pd.DataFrame, classes: str, path: str | Path) -> None:
    mins_maxes_df = mins_maxes_df.copy()
    mins_maxes_by_category = {}
    items = range(1, category_items + 1) if isinstance(category_items, int) else category_items
    if isinstance(category_items, int):
        items = range(1, category_items + 1)
    for item in items:
        rows = mins_maxes_df[mins_maxes_df[category] == item].drop(columns=[category])
        column = rows.columns[0]
        renamed_rows = rows.rename(columns={rows.columns[0]: column.replace("_", " ").title(), "min_median": MIN_MAX_COLUMNS['min'], "max_median": MIN_MAX_COLUMNS['max']})
        mins_maxes_by_category[item] = renamed_rows.to_html(
            classes=classes,
            index=False
        )
    save_json(mins_maxes_by_category, path)


def visualize_tiers(costs_df: pd.DataFrame, datasets: list | dict, tiers: int) -> None:
    costs_df = costs_df.copy()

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
            dataset_df = costs_df[costs_df["dataset"] == dataset]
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
    from ml_comparison.classifiers import normalization_methods

    get_tiers_by_dataset(
        costs_df=TIER_FILES["tiers"],
        datasets=datasets_dict,
        normalization_methods=normalization_methods,
        classes="table mt-0 text-base capitalize",
        path=TIER_OUTPUT_PATHS["tiers"]
    )
    
    get_silhouettes_by_dataset(
        silhouettes_df=TIER_FILES["silhouettes"],
        datasets=datasets_dict,
        classes="table text-base",
        path=TIER_OUTPUT_PATHS["silhouettes"]
    )
    
    get_min_maxes_by_category(
        category="cost_tier",
        category_items=TIERS,
        mins_maxes_df=TIER_FILES["mins_maxes"],
        classes="table text-base mt-0 capitalize-cells",
        path=TIER_OUTPUT_PATHS["mm_by_cost_tier"]
    )
    
    get_min_maxes_by_category(
        category="dataset",
        category_items=datasets_dict,
        mins_maxes_df=TIER_FILES["mins_maxes"],
        classes="table text-base mt-0 capitalize-cells",
        path=TIER_OUTPUT_PATHS["mm_by_dataset"]
        )

    visualize_tiers(
        costs_df=TIER_FILES["tiers"],
        datasets=datasets_dict,
        tiers=4
    )
