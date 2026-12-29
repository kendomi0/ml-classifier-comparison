import pytest
import pandas as pd
import json
import textwrap
from ml_comparison.cost_calculations.parse_tier_data import (
    get_tiers_by_dataset,
    get_gaps_by_dataset,
    get_silhouettes_by_dataset
)
from ml_comparison.classifiers import normalization_methods

test_datasets = ["blobs", "anisotropic"]

def test_get_tiers_by_dataset(tmp_path):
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
    )
    )
    tier_table = get_tiers_by_dataset(
        tiers_csv=file,
        datasets=test_datasets,
        norm_methods=normalization_methods,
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