from dotenv import load_dotenv

load_dotenv()

from ml_comparison.classifiers import (
    classify,
    evaluation_methods,
    classifier_map,
    normalization_methods,
    is_prohibited,
)
from ml_comparison.data import datasets_dict

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from ml_comparison.classifiers import ClassificationResult

RUNS = 10


def create_result_dict(result: ClassificationResult, run: int):
    result_dict = {
        "dataset": result.dataset,
        "classifier": result.classifier_name,
        "evaluation_method": result.evaluation_method,
        "normalization_method": result.normalization_method,
        "runtime": result.runtime,
        "run": run,
    }
    return result_dict


def run_benchmark():
    all_results = []
    for dataset_name, data in datasets_dict.items():
        for evaluation_method in evaluation_methods:
            for classifier_name, classifier_function in classifier_map.items():
                for normalization_method in normalization_methods:
                    if is_prohibited(
                        dataset=dataset_name,
                        evaluation_method=evaluation_method,
                        classifier=classifier_name,
                        normalization_method=normalization_method,
                    ):
                        continue
                    X, y = data
                    for i in range(1, RUNS + 1):
                        result = classify(
                            classifier_function=classifier_function,
                            classifier_name=classifier_name,
                            X=X,
                            y=y,
                            current_dataset=dataset_name,
                            normalization_method=normalization_method,
                            evaluation_method=evaluation_method,
                        )
                        result_dict = create_result_dict(result, i)
                        all_results.append(result_dict)
    return all_results


if __name__ == "__main__":
    results = run_benchmark()
    results_dataframe = pd.DataFrame(results)
    results_dataframe.to_csv(
        "ml_comparison/cost_calculations/raw_results.csv", index=False
    )
