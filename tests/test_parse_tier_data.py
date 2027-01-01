import pytest
import pandas as pd
import json
import textwrap
from ml_comparison.cost_calculations.parse_tier_data import (
    get_tiers_by_dataset,
    get_gaps_by_dataset,
    get_silhouettes_by_dataset,
    get_group_normalization_methods,
    get_grouped_row,
    get_tier_rows_for_dataset,
    is_given_group,
    MIN_MAX_COLUMNS,
    get_min_maxes_by_category,
    visualize_tiers
)
from ml_comparison.classifiers import normalization_methods
from ml_comparison.cost_calculations import parse_tier_data

test_datasets = ["blobs", "anisotropic"]

@pytest.fixture(name="sample_tiers_csv")
def _sample_tiers_csv(tmp_path):
    file = tmp_path / "sample.csv"
    file.write_text(textwrap.dedent(
    """\
    dataset,classifier,evaluation_method,normalization_method,median_time,cost_tier
    anisotropic,artificial neural networks,holdout,minmax,0.0032266345000379996,1
    anisotropic,artificial neural networks,holdout,unnormalized,0.0027019784999993,1
    blobs,artificial neural networks,holdout,minmax,0.00797198799998,2
    blobs,artificial neural networks,holdout,unnormalized,0.00498641000001495,2
    blobs,artificial neural networks,holdout,zscore,0.004859314000015,2
    """
    ))
    return file


def test_get_silhouettes_by_dataset(tmp_path):
    file = tmp_path / "sample.csv"
    file.write_text(textwrap.dedent(
    """\
    dataset,k,silhouette
    anisotropic,3,0.7765041814469398
    anisotropic,4,0.8363232435479879
    anisotropic,5,0.87682582951338
    blobs,3,0.6898483588847801
    blobs,4,0.7490232134245937
    blobs,5,0.7970790671280076
    """
    ))
    silhouette_table = get_silhouettes_by_dataset(
        silhouettes_csv=file,
        datasets=test_datasets,
        classes=""
    )

    expected_anisotropic = {
        "k": [3, 4, 5],
        "Score": [0.7765041814469398, 0.8363232435479879, 0.87682582951338]
    }
    expected_anisotropic_df = pd.DataFrame(expected_anisotropic)

    expected_blobs = {
        "k": [3, 4, 5],
        "Score": [0.6898483588847801, 0.7490232134245937, 0.7970790671280076]
    }
    expected_blobs_df = pd.DataFrame(expected_blobs)

    assert silhouette_table["anisotropic"] == expected_anisotropic_df.to_html(
        classes="",
        index=False
    )

    assert silhouette_table["blobs"] == expected_blobs_df.to_html(
        classes="",
        index=False
    )

def test_get_gaps_by_dataset(tmp_path):
    sample_gaps = {
        "anisotropic": [1.785, 0.81, 0.76],
        "blobs": [1.297, 1.1, 0.903]
    }
    file = tmp_path / "config.json"
    file.write_text(json.dumps(sample_gaps), encoding="utf-8")
    gaps = get_gaps_by_dataset(
        gaps_json=file
    )
    assert gaps["anisotropic"] == sample_gaps["anisotropic"]
    assert gaps["blobs"] == sample_gaps["blobs"]


def test_get_tier_rows_for_dataset(sample_tiers_csv):
    sample_tiers_df = pd.read_csv(sample_tiers_csv)
    actual = get_tier_rows_for_dataset(sample_tiers_df, "anisotropic")
    expected_dict = {
        "classifier": ["artificial neural networks", "artificial neural networks"],
        "evaluation_method": ["holdout", "holdout"],
        "normalization_method": ["minmax", "unnormalized"],
        "cost_tier": [1, 1]
    }
    expected_df = pd.DataFrame(expected_dict)
    pd.testing.assert_frame_equal(actual, expected_df)


def test_is_given_group(sample_tiers_csv):
    sample_tiers_df = pd.read_csv(sample_tiers_csv)
    current = get_tier_rows_for_dataset(sample_tiers_df, "anisotropic")
    actual = is_given_group(
        current=current,
        cost_tier=1,
        classifier="artificial neural networks",
        evaluation_method="holdout"
    )
    expected = (pd.Series([True, True]))
    pd.testing.assert_series_equal(actual, expected)


def test_get_group_normalization_methods(sample_tiers_csv):
    current = get_tier_rows_for_dataset(pd.read_csv(sample_tiers_csv), "anisotropic")
    is_target = is_given_group(
        current=current,
        cost_tier=1,
        classifier="artificial neural networks",
        evaluation_method="holdout"
    )
    actual = get_group_normalization_methods(
        current=current,
        is_target=is_target,
        normalization_methods=normalization_methods
    )
    assert actual == "minmax, unnormalized"


def test_get_grouped_row(sample_tiers_csv):
    current = get_tier_rows_for_dataset(pd.read_csv(sample_tiers_csv), "anisotropic")
    sample_tiers_df = pd.read_csv(sample_tiers_csv)

    classifier = str(sample_tiers_df.iloc[0, 1])
    evaluation_method = str(sample_tiers_df.iloc[0, 2])
    cost_tier = int(str(sample_tiers_df.iloc[0, 5]))
    normalizations = [str(sample_tiers_df.iloc[0, 3]), str(sample_tiers_df.iloc[1, 3])]
    normalizations = (", ").join(normalizations)

    actual = get_grouped_row(
        current=current,
        classifier=classifier,
        evaluation_method=evaluation_method,
        normalization_methods=normalization_methods,
        cost_tier=cost_tier
    )
    assert actual == {
        "classifier": classifier,
        "evaluation method": evaluation_method,
        "normalization method": normalizations,
        "cost tier": cost_tier
    }


def test_get_tiers_by_dataset(sample_tiers_csv):
    tier_table = get_tiers_by_dataset(
        tiers_csv=sample_tiers_csv,
        datasets=test_datasets,
        normalization_methods=normalization_methods,
        classes=""
    )

    expected_anisotropic = {
        "classifier": ["artificial neural networks"],
        "evaluation method": ["holdout"],
        "normalization method": ["minmax, unnormalized"],
        "cost tier": [1]
    }
    expected_anisotropic_df = pd.DataFrame(expected_anisotropic)
    expected_blobs = {
        "classifier": ["artificial neural networks"],
        "evaluation method": ["holdout"],
        "normalization method": ["all"],
        "cost tier": [2]
    }
    expected_blobs_df = pd.DataFrame(expected_blobs)

    assert tier_table["anisotropic"] == expected_anisotropic_df.to_html(
            classes="",
            index=False
        )
    assert tier_table["blobs"] == expected_blobs_df.to_html(
            classes="",
            index=False
        )


@pytest.fixture(name="sample_mins_maxes_csv")
def _sample_mins_maxes_csv(tmp_path):
    file = tmp_path / "sample.csv"
    file.write_text(textwrap.dedent(
    """\
    dataset,cost_tier,min_median,max_median
    anisotropic,1,0.0009773810000126,0.0032266345000379996
    anisotropic,2,0.006762874000003151,0.0110624040000004
    blobs,1,0.00113579900002485,0.00161793699999175
    blobs,2,0.004859314000015,0.015369083500019049
    """
    ))
    return file

@pytest.mark.parametrize(
    "category, category_items", [
        ("cost_tier", 2),
        ("dataset", ["anisotropic", "blobs"])]
)
def test_get_mins_maxes_by_category(sample_mins_maxes_csv, category, category_items):
    actual = get_min_maxes_by_category(
        category=category,
        category_items=category_items,
        mins_maxes_csv=sample_mins_maxes_csv,
        classes=""
    )

    sample_mins_maxes_df = pd.read_csv(sample_mins_maxes_csv)
    expected = {}
    datasets = ["anisotropic", "blobs"]
    if category == "cost_tier":
        expected_tier1 = {
            "Dataset": datasets,
            MIN_MAX_COLUMNS["min"]: [sample_mins_maxes_df.iloc[0,2], sample_mins_maxes_df.iloc[2,2]],
            MIN_MAX_COLUMNS["max"]: [sample_mins_maxes_df.iloc[0,3], sample_mins_maxes_df.iloc[2,3]]
        }
        expected_tier2 = {
            "Dataset": datasets,
            MIN_MAX_COLUMNS["min"]: [sample_mins_maxes_df.iloc[1,2], sample_mins_maxes_df.iloc[3,2]],
            MIN_MAX_COLUMNS["max"]: [sample_mins_maxes_df.iloc[1,3], sample_mins_maxes_df.iloc[3,3]]
        }
        expected[1] = pd.DataFrame(expected_tier1)
        expected[2] = pd.DataFrame(expected_tier2)

        assert actual[1] == expected[1].to_html(
        classes="",
        index=False
    )
        assert actual[2] == expected[2].to_html(
            classes="",
            index=False
        )
    if category == "dataset":
        expected_anisotropic = {
            "Cost Tier": [1,2],
            MIN_MAX_COLUMNS["min"]: [sample_mins_maxes_df.iloc[0,2], sample_mins_maxes_df.iloc[1,2]],
            MIN_MAX_COLUMNS["max"]: [sample_mins_maxes_df.iloc[0,3], sample_mins_maxes_df.iloc[1,3]]
        }
        expected_blobs = {
            "Cost Tier": [1,2],
            MIN_MAX_COLUMNS["min"]: [sample_mins_maxes_df.iloc[2,2], sample_mins_maxes_df.iloc[3,2]],
            MIN_MAX_COLUMNS["max"]: [sample_mins_maxes_df.iloc[2,3], sample_mins_maxes_df.iloc[3,3]]
        }
        expected["anisotropic"] = pd.DataFrame(expected_anisotropic)
        expected["blobs"] = pd.DataFrame(expected_blobs)

        assert actual["anisotropic"] == expected["anisotropic"].to_html(
            classes="",
            index=False
        )
        assert actual["blobs"] == expected["blobs"].to_html(
            classes="",
            index=False
        )


def test_visualize_tiers(mocker, sample_tiers_csv, monkeypatch, tmp_path):
    mock_seaborn = mocker.patch("ml_comparison.cost_calculations.parse_tier_data.seaborn")
    sample_tiers_df = pd.read_csv(sample_tiers_csv)

    monkeypatch.setattr(parse_tier_data, "output_dir", tmp_path)
    (tmp_path / "tier_plots").mkdir()

    visualize_tiers(
        tiers_csv=sample_tiers_csv,
        datasets=test_datasets,
        tiers=2
    )

    assert mock_seaborn.stripplot.call_count == len(test_datasets) * 2
    for call in mock_seaborn.stripplot.call_args_list:
        assert call.kwargs["x"] == "median_time"
        assert call.kwargs["hue"] == "cost_tier"

    dataset_dfs = [
        call.kwargs["data"]
        for call in mock_seaborn.stripplot.call_args_list 
        if "data" in call.kwargs
    ]

    for dataset in test_datasets:
        dataset_df = sample_tiers_df[sample_tiers_df["dataset"] == dataset]
        assert any(dataset_df.equals(df) for df in dataset_dfs)