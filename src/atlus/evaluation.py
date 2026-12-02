"""Regression metrics, city-level predictions, and readable diagnostic plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .preprocessing import prepare_image


def regression_metrics(actual, predicted):
    return dict(mae=float(mean_absolute_error(actual, predicted)),
                rmse=float(np.sqrt(mean_squared_error(actual, predicted))),
                r2=float(r2_score(actual, predicted)))


def prediction_table(manifest, predicted):
    table = manifest[["city_id", "city", "country"]].copy()
    table["actual_traffic_index"] = manifest.traffic_index.to_numpy()
    # Keep predictions/residuals at equal precision across CSV round trips.
    table["predicted_traffic_index"] = np.asarray(predicted, dtype=np.float64)
    table["residual"] = table.actual_traffic_index - table.predicted_traffic_index
    table["absolute_error"] = table.residual.abs()
    return table


def diagnostic_plots(table, output_dir, prefix="test_ridge"):
    out = Path(output_dir)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    actual, predicted = table.actual_traffic_index, table.predicted_traffic_index
    low, high = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
    axes[0].scatter(actual, predicted, alpha=0.7)
    axes[0].plot([low, high], [low, high], "k--", linewidth=1)
    axes[0].set(xlabel="Actual Traffic Index", ylabel="Predicted Traffic Index", title="Held-out cities")
    axes[1].scatter(predicted, table.residual, alpha=0.7)
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set(xlabel="Predicted Traffic Index", ylabel="Residual (actual − predicted)", title="Held-out residuals")
    fig.tight_layout()
    fig.savefig(out / f"{prefix}_diagnostics.png", dpi=160)
    plt.close(fig)


def development_plots(manifest, assignments, dataset_root, output_dir, config):
    """Only development images/targets are displayed before final evaluation."""
    partitions = assignments.set_index("city_id").loc[manifest.city_id, "partition"]
    dev = manifest.loc[partitions.to_numpy() == "development"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(dev.traffic_index, bins=18, edgecolor="white")
    ax.set(xlabel="Traffic Index (original units)", ylabel="Cities", title="Development target distribution")
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "target_distribution.png", dpi=160)
    plt.close(fig)
    examples = dev.head(3)
    fig, axes = plt.subplots(len(examples), 2, figsize=(9, 4 * len(examples)), squeeze=False)
    for index, row in enumerate(examples.itertuples()):
        path = Path(dataset_root) / row.image_path
        with Image.open(path) as original:
            axes[index, 0].imshow(original)
        axes[index, 1].imshow(prepare_image(path, config))
        axes[index, 0].set_title(f"{row.city} — original")
        axes[index, 1].set_title(f"Full network — {config['image_size']} × {config['image_size']}")
        for ax in axes[index]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "preprocessing_examples.png", dpi=160)
    plt.close(fig)
