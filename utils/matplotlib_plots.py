"""Matplotlib visualization builders for academic data exploration and report export.

Produces clean, high-DPI Matplotlib figures (without requiring Seaborn) for
SQLite traffic analytics tables and CPU benchmark comparisons.
"""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive thread-safe backend for Streamlit/headless runs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure


def _apply_theme(fig: Figure, ax: plt.Axes, academic_light: bool = True, show_grid: bool = True) -> None:
    """Apply either a crisp white academic paper theme or a dark dashboard theme."""
    if academic_light:
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#F8FAFC")
        fg = "#0F172A"
        grid_color = "#CBD5E1"
    else:
        fig.patch.set_facecolor("#0E1117")
        ax.set_facecolor("#161B22")
        fg = "#E2E8F0"
        grid_color = "#334155"

    ax.tick_params(colors=fg)
    ax.xaxis.label.set_color(fg)
    ax.yaxis.label.set_color(fg)
    ax.title.set_color(fg)
    for spine in ax.spines.values():
        spine.set_color(grid_color)
    if show_grid:
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6, color=grid_color)
    else:
        ax.grid(False)


def figure_to_png_bytes(fig: Figure, dpi: int = 300) -> bytes:
    """Serialize a Matplotlib Figure to PNG bytes for download."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf.getvalue()


def plot_category_bar_mpl(
    counting_rows: List[Dict[str, Any]],
    academic_light: bool = True,
    show_grid: bool = True,
    annotate_values: bool = True,
) -> Figure:
    """Create a Matplotlib bar chart of counted vehicles by category and direction."""
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    df = pd.DataFrame(counting_rows)
    if df.empty:
        ax.text(0.5, 0.5, "No counting records available", ha="center", va="center")
        _apply_theme(fig, ax, academic_light, show_grid)
        return fig

    grouped = df.groupby(["class_name", "direction"]).size().unstack(fill_value=0)
    for col in ("Incoming", "Outgoing"):
        if col not in grouped.columns:
            grouped[col] = 0
    grouped = grouped[["Incoming", "Outgoing"]]

    x = np.arange(len(grouped.index))
    width = 0.36
    bars_in = ax.bar(x - width / 2, grouped["Incoming"], width, label="Incoming", color="#10B981")
    bars_out = ax.bar(x + width / 2, grouped["Outgoing"], width, label="Outgoing", color="#F59E0B")

    ax.set_xticks(x)
    ax.set_xticklabels(grouped.index, fontsize=10)
    ax.set_ylabel("Vehicle Count")
    ax.set_title("Vehicle Count by Category & Direction (Matplotlib)", fontweight="bold")
    ax.legend(framealpha=0.85)

    if annotate_values:
        for bar_group in (bars_in, bars_out):
            for bar in bar_group:
                h = bar.get_height()
                if h > 0:
                    ax.annotate(
                        f"{int(h)}",
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                        color="#0F172A" if academic_light else "#E2E8F0",
                    )

    _apply_theme(fig, ax, academic_light, show_grid)
    fig.tight_layout()
    return fig


def plot_density_series_mpl(
    density_rows: List[Dict[str, Any]],
    low_max: int = 5,
    medium_max: int = 12,
    academic_light: bool = True,
    show_grid: bool = True,
) -> Figure:
    """Create a Matplotlib time-series density chart with LOW/MEDIUM threshold lines."""
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    df = pd.DataFrame(density_rows)
    if df.empty:
        ax.text(0.5, 0.5, "No density records available", ha="center", va="center")
        _apply_theme(fig, ax, academic_light, show_grid)
        return fig

    overall = df[df["region_name"] == "Overall"].sort_values("timestamp_sec")
    if overall.empty:
        overall = df.sort_values("timestamp_sec")

    t = overall["timestamp_sec"].to_numpy()
    cnt = overall["vehicle_count"].to_numpy()

    ax.plot(t, cnt, color="#2563EB", linewidth=2.0, label="Unique Vehicles")
    ax.fill_between(t, cnt, color="#3B82F6", alpha=0.22)
    ax.axhline(low_max, color="#22C55E", linestyle="--", linewidth=1.2, label=f"LOW Max ({low_max})")
    ax.axhline(medium_max, color="#EF4444", linestyle="--", linewidth=1.2, label=f"MEDIUM Max ({medium_max})")

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Vehicles in Frame")
    ax.set_title("Traffic Density Over Time with Congestion Thresholds", fontweight="bold")
    ax.legend(loc="upper right", framealpha=0.85)

    _apply_theme(fig, ax, academic_light, show_grid)
    fig.tight_layout()
    return fig


def plot_dwell_histogram_mpl(
    tracking_rows: List[Dict[str, Any]],
    bins: int = 12,
    academic_light: bool = True,
    show_grid: bool = True,
) -> Figure:
    """Plot a Matplotlib histogram of how long tracked vehicles remained in view."""
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    df = pd.DataFrame(tracking_rows)
    if df.empty:
        ax.text(0.5, 0.5, "No tracking records available", ha="center", va="center")
        _apply_theme(fig, ax, academic_light, show_grid)
        return fig

    durations = (df["last_seen_sec"] - df["first_seen_sec"]).clip(lower=0.0)
    ax.hist(durations, bins=max(3, int(bins)), color="#8B5CF6", edgecolor="#FFFFFF", alpha=0.88)
    mean_val = float(durations.mean())
    ax.axvline(mean_val, color="#EF4444", linestyle="--", linewidth=1.5, label=f"Mean: {mean_val:.2f} s")

    ax.set_xlabel("Tracked Dwell Duration (seconds)")
    ax.set_ylabel("Number of Vehicles")
    ax.set_title("Distribution of Tracked Vehicle Dwell Duration", fontweight="bold")
    ax.legend()

    _apply_theme(fig, ax, academic_light, show_grid)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap_mpl(
    df_numeric: pd.DataFrame,
    academic_light: bool = True,
    title: str = "Feature Correlation Matrix (Matplotlib)",
) -> Figure:
    """Render an annotated correlation heatmap for numeric columns."""
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    num = df_numeric.select_dtypes(include=[np.number]).dropna(axis=1, how="all")
    # Drop constant columns to avoid NaN correlation
    num = num.loc[:, num.nunique() > 1]

    if num.shape[1] < 2:
        ax.text(0.5, 0.5, "Need at least 2 varying numeric columns for correlation.", ha="center", va="center")
        _apply_theme(fig, ax, academic_light, show_grid=False)
        return fig

    corr = num.corr().fillna(0.0)
    im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = list(corr.columns)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_title(title, fontweight="bold")

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr.iloc[i, j]
            text_col = "#FFFFFF" if abs(val) > 0.55 else ("#0F172A" if academic_light else "#E2E8F0")
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_col, fontsize=8.5)

    _apply_theme(fig, ax, academic_light, show_grid=False)
    fig.tight_layout()
    return fig


def plot_benchmark_comparison_mpl(
    benchmark_rows: List[Dict[str, Any]],
    academic_light: bool = True,
    show_grid: bool = True,
) -> Figure:
    """Create a 2-panel Matplotlib comparison of Inference Latency (ms) & Overall FPS."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    df = pd.DataFrame(benchmark_rows)
    if df.empty:
        ax1.text(0.5, 0.5, "No benchmark data", ha="center", va="center")
        ax2.text(0.5, 0.5, "No benchmark data", ha="center", va="center")
        _apply_theme(fig, ax1, academic_light, show_grid)
        _apply_theme(fig, ax2, academic_light, show_grid)
        return fig

    labels = df["label"].tolist()
    x = np.arange(len(labels))
    colors = ["#F59E0B" if "PyTorch" in lbl else "#10B981" for lbl in labels]

    b1 = ax1.bar(x, df["avg_inference_ms"], color=colors, width=0.52)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax1.set_ylabel("Latency (ms / frame) — Lower is Faster")
    ax1.set_title("Average Inference Latency", fontweight="bold")
    for bar in b1:
        h = bar.get_height()
        ax1.annotate(f"{h:.1f} ms", (bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5,
                     color="#0F172A" if academic_light else "#E2E8F0")

    b2 = ax2.bar(x, df["overall_fps"], color=colors, width=0.52)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax2.set_ylabel("Throughput (FPS) — Higher is Better")
    ax2.set_title("Overall End-to-End Throughput", fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax2.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5,
                     color="#0F172A" if academic_light else "#E2E8F0")

    _apply_theme(fig, ax1, academic_light, show_grid)
    _apply_theme(fig, ax2, academic_light, show_grid)
    fig.tight_layout()
    return fig
