from unittest.mock import MagicMock
from sklearn.model_selection import KFold, GridSearchCV
from sklearn import datasets
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.base import clone
import pytest
from ml_comparison.classifiers import (
    get_best,
    classify_holdout,
    classify_holdout_knn,
    run_classifier,
    classifier_map,
    normalization_methods,
    classify_random_subsampling,
    classify_random_subsampling_knn,
    classify,
    classify_split,
    classify_kfold,
    classify_kfold_knn,
    classify_loo,
    classify_loo_knn,
    ClassificationResult,
    accuracy_to_percent,
    extract_selections,
    is_prohibited,
    KNN_VALUES
)
from ml_comparison.data import datasets_dict

@pytest.mark.parametrize(
    "classifier", [("artificial neural networks"), ("support vector machine")]
)
def test_is_prohibited(classifier):
    dataset = "blobs"
    normalization_method = "unnormalized"
    evaluation_method = "leave-one-out"
    assert is_prohibited(dataset=dataset, normalization_method=normalization_method, evaluation_method=evaluation_method, classifier=classifier) is True


def test_get_best():
    test_dict = {"Anna": 91, "Jenna": 76, "Lucy": 100, "Joe": 67}
    best_name, best_score = get_best(test_dict)
    assert best_name == "Lucy"
    assert best_score == 100


@pytest.mark.parametrize(
    "score, expected_score", [(1.0, 100.0), (0.9734526, 97.35), (0.936, 93.6)]
)
def test_accuracy_to_percent(score, expected_score):
    converted_score = accuracy_to_percent(score)
    assert converted_score == expected_score


def test_classify_holdout():
    X, y = datasets.make_circles(
        n_samples=1000, shuffle=True, noise=0.05, random_state=42, factor=0.8
    )
    clf = GaussianNB()
    clf_name = "naive bayes"
    current_dataset = "blobs"
    normalization_method = "unnormalized"
    result = classify_holdout(
        clf, clf_name, X, y, current_dataset, normalization_method
    )
    assert isinstance(result, ClassificationResult)


def test_classify_holdout_knn():
    X, y = datasets.make_circles(
        n_samples=1000, shuffle=True, noise=0.05, random_state=42, factor=0.8
    )
    clf_name = "k-nearest-neighbor"
    current_dataset = "blobs"
    normalization_method = "unnormalized"
    result = classify_holdout_knn(clf_name, X, y, current_dataset, normalization_method)
    assert isinstance(result, ClassificationResult)


@pytest.mark.parametrize(
    "current_dataset, normalization_method",
    [
        ("noisy circles", "unnormalized"),
        ("noisy moons", "minmax"),
        ("blobs", "zscore"),
        ("varied", "unnormalized"),
        ("varied", "minmax"),
    ],
)
def test_classify_random_subsampling(current_dataset, normalization_method):
    clf = MagicMock()
    clf_name = "naive bayes"
    clf.score.return_value = 0.9
    X, y = datasets.make_circles(
        n_samples=1000, shuffle=True, noise=0.05, random_state=42, factor=0.8
    )
    result = classify_random_subsampling(
        clf, clf_name, X, y, current_dataset, normalization_method
    )
    assert isinstance(result, ClassificationResult)


@pytest.mark.parametrize(
    "current_dataset, normalization_method",
    [
        ("noisy circles", "unnormalized"),
        ("noisy moons", "minmax"),
        ("blobs", "zscore"),
        ("anisotropic", "unnormalized"),
        ("varied", "minmax"),
    ],
)
def test_classify_random_subsampling_knn(current_dataset, normalization_method):
    X, y = datasets.make_circles(
        n_samples=1000, shuffle=True, noise=0.05, random_state=42, factor=0.8
    )
    clf_name = "k-nearest-neighbor"
    result = classify_random_subsampling_knn(
        clf_name, X, y, current_dataset, normalization_method
    )
    assert isinstance(result, ClassificationResult)


def test_classify_split():
    scaler = clone(normalization_methods["minmax"])
    pipe = make_pipeline(scaler, KNeighborsClassifier())
    model = GridSearchCV(pipe, {"kneighborsclassifier__n_neighbors": KNN_VALUES}, cv=5)
    current_dataset = "blobs"
    X, y = datasets_dict[current_dataset]
    splitter = KFold(n_splits=3, shuffle=True)
    scores, best_ks = classify_split(model, splitter, X, y)
    assert scores
    assert best_ks
    for score in scores:
        assert 0 < score <= 1.0
    for k in best_ks:
        assert k in KNN_VALUES


def test_classify_kfold():
    clf_name = "naive bayes"
    clf = classifier_map[clf_name]
    current_dataset = "blobs"
    normalization_method = "unnormalized"
    X, y = datasets_dict[current_dataset]
    result = classify_kfold(clf, clf_name, X, y, current_dataset, normalization_method)
    assert isinstance(result, ClassificationResult)


def test_classify_kfold_knn():
    classifier_name = "k-nearest-neighbor"
    current_dataset = "blobs"
    normalization_method = "minmax"
    X, y = datasets_dict[current_dataset]
    result = classify_kfold_knn(
        classifier_name, X, y, current_dataset, normalization_method
    )
    assert isinstance(result, ClassificationResult)


def test_classify_loo():
    current_dataset = "blobs"
    X, y = datasets_dict[current_dataset]
    clf_name = "naive bayes"
    clf = classifier_map[clf_name]
    normalization_method = "unnormalized"
    result = classify_loo(clf, clf_name, X, y, current_dataset, normalization_method)
    assert isinstance(result, ClassificationResult)


def test_classify_loo_knn():
    current_dataset = "blobs"
    X, y = datasets_dict[current_dataset]
    normalization_method = "unnormalized"
    result = classify_loo_knn(
        "k-nearest-neighbor", X, y, current_dataset, normalization_method
    )
    assert isinstance(result, ClassificationResult)


@pytest.mark.parametrize(
    "clf_name, current_dataset, normalization_method, evaluation_method",
    [
        ("naive bayes", "blobs", "unnormalized", "holdout"),
        ("decision tree", "anisotropic", "minmax", "random subsampling"),
        ("naive bayes", "blobs", "unnormalized", "kfold"),
        ("decision tree", "blobs", "zscore", "leave-one-out"),
        ("k-nearest-neighbor", "blobs", "unnormalized", "holdout"),
        ("k-nearest-neighbor", "varied", "zscore", "random subsampling"),
        ("k-nearest-neighbor", "blobs", "unnormalized", "kfold"),
        ("k-nearest-neighbor", "blobs", "unnormalized", "leave-one-out"),
    ],
)
def test_classify(
    clf_name, current_dataset, normalization_method, evaluation_method, mocker
):
    mock_dict = mocker.patch("ml_comparison.classifiers.evaluation_methods")
    clf = classifier_map[clf_name]
    X, y = datasets_dict[current_dataset]
    classify(
        classifier_function=clf,
        classifier_name=clf_name,
        X=X,
        y=y,
        current_dataset=current_dataset,
        normalization_method=normalization_method,
        evaluation_method=evaluation_method,
    )
    if clf_name != "k-nearest-neighbor":
        mock_dict[evaluation_method][0].assert_called_once()
    else:
        mock_dict[evaluation_method][1].assert_called_once()

@pytest.mark.parametrize(
        "classifier",
        [("artificial neural networks"),
         ("support vector machine")
        ]
)
def test_run_classifier_one_disabled_combination(mocker, classifier):
    current_dataset = "blobs"
    X, y = datasets_dict[current_dataset]
    mocker.patch("ml_comparison.classifiers.classify")
    with pytest.raises(ValueError):
        run_classifier(
            X,
            y,
            dataset=current_dataset,
            evaluation_method="leave-one-out",
            selected_normalization_methods=["unnormalized"],
            selected_classifiers=[classifier],
        )


@pytest.mark.parametrize(
        "selections, method_type",
        [
            (["all"], normalization_methods),
            (["all"], classifier_map),
        ]
)
def test_extract_selections_all(selections, method_type):
    extracted_selections = extract_selections(selections, method_type)
    assert extracted_selections == method_type.keys()


@pytest.mark.parametrize(
        "selections, method_type",
        [
            (["unnormalized", "minmax"], normalization_methods),
            (["naive bayes", "support vector machine"], classifier_map),
        ]
)
def test_extract_selections_default(selections, method_type):
    extracted_selections = extract_selections(selections, method_type)
    assert extracted_selections == selections


@pytest.mark.parametrize(
    "evaluation_method", ["holdout", "random subsampling", "kfold", "leave-one-out"]
)
def test_run_classifier_all_classifiers_all_normalization(evaluation_method, mocker):
    current_dataset = "blobs"
    X, y = datasets_dict[current_dataset]
    mock_classify = mocker.patch("ml_comparison.classifiers.classify")
    mock_get_cost_tier = mocker.patch("ml_comparison.classifiers.get_cost_tier")
    mock_get_cost_tier.return_value = 2
    run_classifier(
        X,
        y,
        dataset=current_dataset,
        selected_classifiers=["all"],
        selected_normalization_methods=["all"],
        evaluation_method=evaluation_method,
    )

    clfs = list(classifier_map)
    norm_methods = list(normalization_methods)

    assert all(
        any(
            call.kwargs["classifier_name"] == clf_name and call.kwargs["normalization_method"] == normalization_method
            for call in mock_classify.call_args_list
        )
        for clf_name in clfs
        for normalization_method in norm_methods
        if not is_prohibited(
                classifier=clf_name,
                normalization_method=normalization_method,
                evaluation_method=evaluation_method,
                dataset=current_dataset
                )
        )


@pytest.mark.parametrize(
    "classifier, current_dataset, selected_normalizations, evaluation_method",
    [
        (["artificial neural networks"], "blobs", ["unnormalized"], "holdout"),
        (["decision tree"], "varied", ["zscore"], "random subsampling"),
        (["support vector machine"], "noisy circles", ["unnormalized"], "kfold"),
        (["naive bayes"], "noisy moons", ["minmax"], "leave-one-out"),
    ],
)
def test_run_classifier_one_classifier_one_normalization(
    current_dataset, classifier, selected_normalizations, evaluation_method
):
    X, y = datasets_dict[current_dataset]
    result_lst = run_classifier(
        X,
        y,
        dataset=current_dataset,
        selected_classifiers=classifier,
        selected_normalization_methods=selected_normalizations,
        evaluation_method=evaluation_method,
    )
    assert len(result_lst) == 1
    assert all(isinstance(result, ClassificationResult) for result in result_lst)


@pytest.mark.parametrize(
    "classifiers, current_dataset, evaluation_method",
    [
        (["artificial neural networks"], "blobs", "holdout"),
        (["decision tree"], "varied", "random subsampling"),
        (["support vector machine"], "noisy circles", "kfold"),
        (["naive bayes"], "noisy moons", "leave-one-out"),
    ],
)
def test_run_classifier_one_classifier_all_normalization(
    current_dataset, classifiers, evaluation_method, mocker
):
    normalization_method = ["all"]
    X, y = datasets_dict[current_dataset]
    mock_run = mocker.patch("ml_comparison.classifiers.classify")
    mock_get_cost_tier = mocker.patch("ml_comparison.classifiers.get_cost_tier")
    mock_get_cost_tier.return_value = 2
    norm_methods = list(normalization_methods)
    run_classifier(
        X,
        y,
        dataset=current_dataset,
        selected_classifiers=classifiers,
        selected_normalization_methods=normalization_method,
        evaluation_method=evaluation_method,
    )

    norm_methods = list(normalization_methods)

    assert all(
        any(call.kwargs["normalization_method"] == normalization_method for call in mock_run.call_args_list)
        for normalization_method in norm_methods
    )


@pytest.mark.parametrize(
    "current_dataset, normalization_method, evaluation_method",
    [
        ("blobs", ["unnormalized"], "holdout"),
        ("anisotropic", ["minmax"], "random subsampling"),
        ("varied", ["zscore"], "kfold"),
        ("noisy moons", ["unnormalized"], "leave-one-out"),
    ],
)
def test_run_classifier_all_classifiers_one_normalization(
    current_dataset, normalization_method, evaluation_method, mocker
):
    mock_run = mocker.patch("ml_comparison.classifiers.classify")
    mock_get_cost_tier = mocker.patch("ml_comparison.classifiers.get_cost_tier")
    mock_get_cost_tier.return_value = 2
    classifier = ["all"]
    X, y = datasets_dict[current_dataset]
    run_classifier(
        X,
        y,
        dataset=current_dataset,
        selected_classifiers=classifier,
        selected_normalization_methods=normalization_method,
        evaluation_method=evaluation_method,
    )

    clfs = list(classifier_map)

    assert all(
        any(call.kwargs["classifier_name"] == clf_name for call in mock_run.call_args_list)
        for clf_name in clfs
        if not is_prohibited(classifier=clf_name, evaluation_method=evaluation_method, normalization_method=normalization_method, dataset=current_dataset)
    )