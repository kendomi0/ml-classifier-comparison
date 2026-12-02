from ml_comparison.benchmarking import (
    create_result_dict,
    run_benchmark,
)

from ml_comparison.classifiers import (
    ClassificationResult,
    classifier_map,
    normalization_methods,
    evaluation_methods,
    is_prohibited
)

from ml_comparison.data import (
    datasets_dict
)

def test_create_result_dict():
    result = ClassificationResult(
        classifier_name="naive bayes",
        evaluation_method="holdout",
        normalization_method="minmax",
        dataset="blobs",
        score=97.18,
        runtime=0.142,
    )
    run = 4
    result_dict = create_result_dict(result, run)
    expected_result_dict = {
        "dataset": "blobs",
        "classifier": "naive bayes",
        "evaluation_method": "holdout",
        "normalization_method": "minmax",
        "runtime": 0.142,
        "run": 4
    }
    assert result_dict == expected_result_dict


def test_run_benchmark(mocker):
    mock_classify = mocker.patch("ml_comparison.benchmarking.classify")
    run_benchmark()
    assert all(
        any(
            call.kwargs["classifier_name"] == clf_name
            and call.kwargs["normalization_method"] == normalization_method
            and call.kwargs["evaluation_method"] == evaluation_method
            and call.kwargs["current_dataset"] == dataset
            for call in mock_classify.call_args_list
        )
        for clf_name in list(classifier_map)
        for normalization_method in list(normalization_methods)
        for evaluation_method in evaluation_methods
        for dataset in datasets_dict
        if not is_prohibited(
            classifier=clf_name,
            normalization_method=normalization_method,
            evaluation_method=evaluation_method,
            dataset=dataset,
        )
    )
