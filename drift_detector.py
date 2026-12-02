import json
from pathlib import Path

import numpy as np
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset


BASE_DIR = Path(__file__).resolve().parent
RANDOM_SEED = 42
DRIFTED_SHARE = 0.90
KS_THRESHOLD = 0.05


def load_reference_data():
    column_names = {
        "sepal length (cm)": "sepal_length",
        "sepal width (cm)": "sepal_width",
        "petal length (cm)": "petal_length",
        "petal width (cm)": "petal_width",
    }
    data = pd.read_csv(BASE_DIR / "data" / "dataset.csv")
    return data.rename(columns=column_names)[list(column_names.values())].astype(float)


def create_current_data(reference_data):
    rng = np.random.default_rng(RANDOM_SEED)
    current_data = reference_data.sample(
        n=len(reference_data), replace=True, random_state=RANDOM_SEED
    ).reset_index(drop=True)
    drifted_count = round(len(current_data) * DRIFTED_SHARE)
    drifted_indices = rng.permutation(len(current_data))[:drifted_count]

    # Synthetic traffic follows the shifted Locust task; these are not captured logs.
    noise = rng.normal(0, 0.5, size=drifted_count)
    current_data.loc[drifted_indices, "sepal_length"] = 12.4 + noise
    current_data.loc[drifted_indices, "sepal_width"] = 8.5
    current_data.loc[drifted_indices, "petal_length"] = 15.0
    current_data.loc[drifted_indices, "petal_width"] = 4.8 + noise
    return current_data


def detect_drift():
    print("Starting feature distribution audit...\n")
    reference_data = load_reference_data()
    current_data = create_current_data(reference_data)
    print(f"Reference rows: {len(reference_data)}; target excluded")
    print(f"Synthetic current rows: {len(current_data)}")
    print(
        f"Shifted rows: {round(len(current_data) * DRIFTED_SHARE)}; "
        f"random seed: {RANDOM_SEED}"
    )
    print(f"Numeric test: KS; p-value threshold: {KS_THRESHOLD}\n")

    drift_report = Report(
        metrics=[
            DataDriftPreset(
                num_stattest="ks",
                num_stattest_threshold=KS_THRESHOLD,
            )
        ]
    )
    drift_report.run(reference_data=reference_data, current_data=current_data)
    return drift_report


if __name__ == "__main__":
    report = detect_drift()
    report_html_path = BASE_DIR / "data_drift_report.html"
    report.save_html(str(report_html_path))
    print(f"HTML report saved: {report_html_path}")

    report_json = json.loads(report.json())
    drift_metrics = report_json["metrics"][0]["result"]
    number_of_features = drift_metrics["number_of_columns"]
    number_of_drifted_features = drift_metrics["number_of_drifted_columns"]
    share_of_drifted_features = drift_metrics["share_of_drifted_columns"]

    print(f"Features analyzed: {number_of_features}")
    print(f"Drifted features: {number_of_drifted_features}")
    print(f"Share of drifted features: {share_of_drifted_features:.2%}")

    ALERT_THRESHOLD = 0.50
    print("\nChecking drift alert threshold...")
    if share_of_drifted_features >= ALERT_THRESHOLD:
        print("=" * 70)
        print("CRITICAL ALERT: DATA DRIFT DETECTED")
        print(
            f"Drift share {share_of_drifted_features:.2%} "
            f"reached the threshold {ALERT_THRESHOLD:.2%}."
        )
        print("High risk of silent model failure in production.")
        print("Recommendation: investigate data and consider model retraining.")
        print("=" * 70)
    else:
        print("No drift alert: feature drift share is below the threshold.")
