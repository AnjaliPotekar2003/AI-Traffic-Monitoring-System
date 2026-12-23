"""Automated tests for Matplotlib data explorer and CPU benchmark utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from utils.benchmark_store import BASELINE_BENCHMARKS, load_benchmarks, save_benchmarks
from utils.matplotlib_plots import (
    figure_to_png_bytes,
    plot_benchmark_comparison_mpl,
    plot_category_bar_mpl,
    plot_correlation_heatmap_mpl,
    plot_density_series_mpl,
    plot_dwell_histogram_mpl,
)


def test_matplotlib_figures_render_and_export_png() -> None:
    counting = [
        {"class_name": "Car", "direction": "Incoming"},
        {"class_name": "Car", "direction": "Outgoing"},
        {"class_name": "Bus", "direction": "Incoming"},
    ]
    density = [
        {"timestamp_sec": 0.5, "region_name": "Overall", "vehicle_count": 2},
        {"timestamp_sec": 1.0, "region_name": "Overall", "vehicle_count": 6},
    ]
    tracking = [
        {"track_id": 1, "first_seen_sec": 0.2, "last_seen_sec": 2.4},
        {"track_id": 2, "first_seen_sec": 1.0, "last_seen_sec": 3.5},
    ]
    df_corr = pd.DataFrame(
        {
            "avg_fps": [8.4, 15.2, 23.6],
            "total_counted_vehicles": [3, 5, 8],
            "avg_inference_ms": [105.6, 61.5, 29.4],
        }
    )

    figs = [
        plot_category_bar_mpl(counting),
        plot_density_series_mpl(density),
        plot_dwell_histogram_mpl(tracking, bins=5),
        plot_correlation_heatmap_mpl(df_corr),
        plot_benchmark_comparison_mpl(BASELINE_BENCHMARKS),
    ]
    for fig in figs:
        png = figure_to_png_bytes(fig, dpi=100)
        assert png.startswith(b"\x89PNG")
        assert len(png) > 1000


def test_benchmark_store_load_and_save(tmp_path: Path) -> None:
    bench_file = tmp_path / "bench.json"
    default_rows = load_benchmarks(bench_file)
    assert len(default_rows) == len(BASELINE_BENCHMARKS)
    save_benchmarks(default_rows, bench_file)
    assert bench_file.exists()
    reloaded = load_benchmarks(bench_file)
    assert reloaded[0]["backend"] == "PyTorch CPU"
