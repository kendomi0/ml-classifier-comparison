import json
import pandas as pd
from ml_comparison.data import datasets_dict
from ml_comparison.classifiers import normalization_methods

TIER_FILES = {
    "tiers": "ml_comparison/cost_calculations/results_with_costs.csv",
    "silhouettes": "ml_comparison/cost_calculations/silhouette_scores.csv",
    "gaps": "ml_comparison/cost_calculations/gaps.json"
}

def get_silhouettes_by_dataset():
    silhouette_df = pd.read_csv(TIER_FILES["silhouettes"])
    silhouette_dict = {}
    for dataset in datasets_dict:
        silhouette_dict[dataset] = silhouette_df[silhouette_df["dataset"] == dataset].drop(columns="dataset").rename(columns={"silhouette": "Score"}).copy().to_html(
            classes="table text-base",
            index=False)
    return silhouette_dict


def get_gaps_by_dataset():
    with open(TIER_FILES["gaps"], "r", encoding="utf-8") as file:
        gaps_dict = json.load(file)
    return gaps_dict


def get_tiers_by_dataset():
    costs_df = pd.read_csv(TIER_FILES["tiers"])
    costs_dict = {}
    for dataset in datasets_dict:
        costs_dict[dataset] = []
        current = costs_df[costs_df["dataset"] == dataset].drop(columns=["median_time", "dataset"]).copy()
        groups = current.groupby(["classifier", "evaluation_method", "cost_tier"])["normalization_method"]
        for (classifier, evaluation_method, cost_tier), _ in groups:
            is_target = (current["cost_tier"] == cost_tier) & (current["classifier"] == classifier) & (current["evaluation_method"] == evaluation_method)
            count = (is_target).sum()
            if count > 1:
                normalizations = "all"
                if count < len(normalization_methods):
                    normalizations = current["normalization_method"].tolist()
                    normalizations = (", ").join(normalizations)
            else:
                normalizations = current.loc[is_target, 'normalization_method'].iloc[0]
            new_row = {'classifier': classifier, 'evaluation method': evaluation_method, 'normalization method': normalizations, "cost tier": cost_tier}
            costs_dict[dataset].append(new_row)
        converted_df = pd.DataFrame(costs_dict[dataset])
        converted_df = converted_df.sort_values('cost tier')
        costs_dict[dataset] = converted_df.to_html(
            classes="table mt-0 text-base capitalize",
            index=False
        )
    return costs_dict
