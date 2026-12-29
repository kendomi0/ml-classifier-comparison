import json
import pandas as pd

TIER_FILES = {
    "tiers": "ml_comparison/cost_calculations/results_with_costs.csv",
    "silhouettes": "ml_comparison/cost_calculations/silhouette_scores.csv",
    "gaps": "ml_comparison/cost_calculations/gaps.json"
}

def get_silhouettes_by_dataset(silhouettes_csv, datasets, classes):
    silhouette_df = pd.read_csv(silhouettes_csv)
    silhouette_dict = {}
    for dataset in datasets:
        silhouette_dict[dataset] = silhouette_df[silhouette_df["dataset"] == dataset].drop(columns="dataset").rename(columns={"silhouette": "Score"}).copy().to_html(
            classes=classes,
            index=False)
    return silhouette_dict


def get_gaps_by_dataset(gaps_json):
    with open(gaps_json, "r", encoding="utf-8") as file:
        gaps_dict = json.load(file)
    return gaps_dict


def get_tiers_by_dataset(tiers_csv, datasets, norm_methods, classes):
    costs_df = pd.read_csv(tiers_csv)
    costs_dict = {}
    for dataset in datasets:
        costs_dict[dataset] = []
        current = costs_df[costs_df["dataset"] == dataset].drop(columns=["median_time", "dataset"]).copy()
        groups = current.groupby(["classifier", "evaluation_method", "cost_tier"])["normalization_method"]
        for (classifier, evaluation_method, cost_tier), _ in groups:
            is_target = (current["cost_tier"] == cost_tier) & (current["classifier"] == classifier) & (current["evaluation_method"] == evaluation_method)
            count = (is_target).sum()
            if count > 1:
                normalizations = "all"
                if count < len(norm_methods):
                    normalizations = current["normalization_method"].tolist()
                    normalizations = (", ").join(normalizations)
            else:
                normalizations = current.loc[is_target, 'normalization_method'].iloc[0]
            new_row = {'classifier': classifier, 'evaluation method': evaluation_method, 'normalization method': normalizations, "cost tier": cost_tier}
            costs_dict[dataset].append(new_row)
        converted_df = pd.DataFrame(costs_dict[dataset])
        converted_df = converted_df.sort_values('cost tier')
        costs_dict[dataset] = converted_df.to_html(
            classes=classes,
            index=False
        )
    return costs_dict
