from dotenv import load_dotenv

load_dotenv()

from flask import Flask, render_template, request
from ml_comparison.data import datasets_dict
from ml_comparison.classifiers import (
    evaluation_methods,
    classifier_map,
    normalization_methods,
)
import uuid
from ml_comparison.classifiers import run_classifier
from ml_comparison.ranking_formatting import (
    display_combinations_heading,
    format_results,
    get_table_headers,
    show_method_as_table_header,
)
import json
import pandas as pd

app = Flask(__name__)

results_store = {}

WEBSITE_NAME = "Machine Learning Classifier Comparison"

classifier_choices = list(classifier_map.keys())
classifier_choices.append("all")

normalization_choices = list(normalization_methods.keys())
normalization_choices.append("all")

selection = {
    "dataset": {
        "number": "1",
        "legend": "Dataset",
        "choices": datasets_dict.keys(),
    },
    "evaluation": {
        "number": "2",
        "legend": "Evaluation Method",
        "choices": evaluation_methods.keys(),
    },
    "classifier": {
        "number": "3",
        "legend": "Classifier",
        "choices": classifier_choices,
    },
    "normalization": {
        "number": "4",
        "legend": "Normalization Method",
        "choices": normalization_choices,
    },
}


@app.route("/")
def start():
    return render_template("start_page.html", WEBSITE_NAME=WEBSITE_NAME)


@app.route("/selection")
def select_options():
    disabled_choices = ""
    return render_template(
        "selection.html",
        disabled_choices=disabled_choices,
        selection=selection,
        WEBSITE_NAME=WEBSITE_NAME,
    )


@app.route("/process", methods=["POST"])
def process_data():
    dataset = request.form["dataset"]
    X, y = datasets_dict[dataset]
    evaluation = request.form["evaluation"]
    classifiers = request.form.getlist("classifier")
    normalizations = request.form.getlist("normalization")
    results = run_classifier(
        X=X,
        y=y,
        dataset=dataset,
        selected_classifiers=classifiers,
        selected_normalization_methods=normalizations,
        evaluation_method=evaluation,
    )

    results_key = str(uuid.uuid4())
    results_store[results_key] = results

    results_length = len(results)
    return render_template(
        "process_data.html",
        results_key=results_key,
        results_length=results_length,
        dataset=dataset,
        WEBSITE_NAME=WEBSITE_NAME,
    )


@app.route("/display", methods=["POST"])
def display_results():
    dataset = request.form["dataset"]
    results_key = request.form["results_key"]
    results = results_store.get(results_key)
    number_of_combos = request.form["number-of-combos"]
    if number_of_combos != "all":
        number_of_combos = int(number_of_combos)
    else:
        number_of_combos = len(results)
    show_normalization_table_header = show_method_as_table_header(
        results, "normalization_method", number_of_combos
    )
    show_classifier_header = show_method_as_table_header(
        results, "classifier_name", number_of_combos
    )
    heading = display_combinations_heading(results, number_of_combos)
    combinations = format_results(results, number_of_combos)
    results_store.pop(results_key, None)
    table_headers = get_table_headers(
        number_of_combinations=number_of_combos,
        show_classifier=show_classifier_header,
        show_normalization=show_normalization_table_header,
    )
    return render_template(
        "display_results.html",
        combinations=combinations,
        number_of_combinations=number_of_combos,
        show_normalization_header=show_normalization_table_header,
        show_classifier_header=show_classifier_header,
        dataset=dataset,
        heading=heading,
        table_headers=table_headers,
        WEBSITE_NAME=WEBSITE_NAME,
    )


@app.route("/docs")
def show_docs():
    return render_template("/docs/app_evolution.html", WEBSITE_NAME=WEBSITE_NAME)

@app.route("/docs/computational-cost-tiers")
def show_computational_cost_tiers_docs():
    silhouette_df = pd.read_csv("ml_comparison/cost_calculations/silhouette_scores.csv")
    silhouette_dict = {}
    for dataset in datasets_dict:
        silhouette_dict[dataset] = silhouette_df[silhouette_df["dataset"] == dataset].drop(columns="dataset").rename(columns={"silhouette": "Score"}).copy().to_html(
            classes="table text-base",
            index=False)
    
    with open("ml_comparison/cost_calculations/gaps.json", "r", encoding="utf-8") as file:
        gaps_dict = json.load(file)

    costs_df = pd.read_csv("ml_comparison/cost_calculations/results_with_costs.csv")
    costs_dict = {}
    for i in range(1,5):
        costs_dict[i] = costs_df[costs_df["cost_tier"] == i].drop(columns=["median_time", "cost_tier"]).rename(columns=lambda x: x.replace("_", " ")).copy()
        for dataset in datasets_dict:
            for classifier in classifier_map:
                for evaluation_method in evaluation_methods:
                    current = costs_dict[i]
                    results_with_different_normalizations = current[(current["dataset"] == dataset) & (current["classifier"] == classifier) & (current["evaluation method"] == evaluation_method)].copy()
                    if len(results_with_different_normalizations) == 3:
                        costs_dict[i] = current.loc[~((current["dataset"] == dataset) & (current["classifier"] == classifier) & (current["evaluation method"] == evaluation_method))]
                        costs_dict[i].loc[len(costs_dict[i])] = [dataset, classifier, evaluation_method, "All"]
                    elif len(results_with_different_normalizations) > 1:
                        normalizations = results_with_different_normalizations["normalization method"].tolist()
                        costs_dict[i] = current.loc[~((current["dataset"] == dataset) & (current["classifier"] == classifier) & (current["evaluation method"] == evaluation_method))]
                        costs_dict[i].loc[len(costs_dict[i])] = [dataset, classifier, evaluation_method, (", ").join(normalizations)]
        costs_dict[i] = costs_dict[i].to_html(
            classes="table mt-0 text-base capitalize",
            index=False
        )

    return render_template("/docs/computational_cost_tiers.html",
                           WEBSITE_NAME=WEBSITE_NAME,
                           silhouette_dict=silhouette_dict,
                           gaps_dict=gaps_dict,
                           costs_dict=costs_dict
                           )
