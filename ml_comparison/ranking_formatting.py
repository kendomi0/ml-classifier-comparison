from typing import TYPE_CHECKING, Optional
from dataclasses import dataclass
from ml_comparison.cost_calculations.cost_tiers import get_cost_tier

if TYPE_CHECKING:
    from ml_comparison.classifiers import ClassificationResult


@dataclass
class FormattedResult:
    dataset: str
    evaluation_method: str
    classifier: str
    normalization_method: str
    formatted_score: str
    cost_tier: int
    formatted_runtime: str
    ranking: Optional[int] = None


combination_headings = {
    "some": "Top {number_of_combos} out of {total_results} Results",
    "all": "All Results",
    "best": "Top Result",
    "only": "Results",
}


def format_percent(percent):
    return f"{percent:.2f}%"


def get_given_results(results, number_of_combinations):
    return results[:number_of_combinations]


def rank_results(results):
    ranked_results = sorted(
        results, key=lambda result: (-result.score, result.cost_tier, result.runtime)
    )
    return ranked_results


def get_given_ranked_results(results, number_of_combinations):
    ranked_results = rank_results(results)
    given_ranked_results = get_given_results(ranked_results, number_of_combinations)
    return given_ranked_results


def display_combinations_heading(results, number_of_combos):
    heading = ""
    total_results = len(results)
    if number_of_combos == 1:
        if total_results == 1:
            heading = combination_headings["only"]
        else:
            heading = combination_headings["best"]
    elif total_results > number_of_combos:
        heading = combination_headings["some"].format(
            number_of_combos=number_of_combos, total_results=total_results
        )
    else:
        heading = combination_headings["all"]
    return heading


def get_unduplicated_scores(results):
    scores = [result.score for result in results]
    unduplicated_scores = list(set(scores))
    return sorted(unduplicated_scores, reverse=True)


def get_table_headers(number_of_combinations, show_classifier, show_normalization):
    headers = [
        "Dataset",
        "Evaluation Method",
        "Classifier",
        "Normalization Method",
        "Accuracy",
        "Runtime (s)",
        "Computational Cost Tier",
    ]
    if number_of_combinations > 1:
        headers = [
            item for item in headers if item not in ["Dataset", "Evaluation Method"]
        ]
        headers.insert(0, "Ranking")
    if not show_classifier:
        headers.remove("Classifier")
    if not show_normalization:
        headers.remove("Normalization Method")
    return headers


def are_there_multiple_methods(results: list[ClassificationResult], method_type):
    methods = [getattr(result, method_type) for result in results]
    return len(set(methods)) > 1


def show_method_as_table_header(
    results: list[ClassificationResult], method_type, number_of_combinations
):
    if number_of_combinations < 1:
        raise ValueError("Number of combinations cannot be less than 1")
    if number_of_combinations == 1:
        return True
    multiple_methods = are_there_multiple_methods(results, method_type)
    return multiple_methods


def format_results(results: list[ClassificationResult], number_of_combinations):
    decimal_places = 3
    results = get_given_ranked_results(results, number_of_combinations)
    scores = get_unduplicated_scores(results)
    formatted_results = []
    for result in results:
        formatted_result = FormattedResult(
            dataset=result.dataset.title(),
            evaluation_method=result.evaluation_method.title(),
            classifier=result.classifier_name.title(),
            normalization_method=result.normalization_method.title(),
            formatted_score=format_percent(result.score),
            cost_tier=get_cost_tier(result),  # type: ignore
            formatted_runtime=f"{result.runtime:.{decimal_places}f}",
            ranking=scores.index(result.score) + 1,
        )
        formatted_results.append(formatted_result)
    return formatted_results
