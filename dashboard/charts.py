"""Shared Plotly chart builders and consistent color themes for the dashboard."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


VEHICLE_COLOR_MAP: Dict[str, str] = {
    "Car": "#10B981",
    "Motorcycle": "#F59E0B",
    "Bus": "#3B82F6",
    "Truck": "#EF4444",
    "Bicycle": "#06B6D4",
}

DIRECTION_COLOR_MAP: Dict[str, str] = {
    "Incoming": "#10B981",
    "Outgoing": "#F59E0B",
}

DENSITY_COLOR_MAP: Dict[str, str] = {
    "LOW": "#22C55E",
    "MEDIUM": "#F59E0B",
    "HIGH": "#EF4444",
}


def style_figure(fig: go.Figure, height: int = 360) -> go.Figure:
    """Apply consistent clean styling and hover behavior to a Plotly figure."""
    fig.update_layout(
        height=height,
        margin=dict(t=48, b=24, l=24, r=24),
        hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def make_fps_gauge(fps_value: float, title: str = "Throughput (FPS)") -> go.Figure:
    """Create a sleek speedometer-style gauge for CPU processing FPS."""
    max_range = max(40.0, float(fps_value) * 1.3)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(float(fps_value), 2),
            title={"text": title, "font": {"size": 15}},
            number={"suffix": " FPS", "font": {"size": 26}},
            gauge={
                "axis": {"range": [0, max_range]},
                "bar": {"color": "#3B82F6"},
                "steps": [
                    {"range": [0, 8], "color": "rgba(239, 68, 68, 0.22)"},
                    {"range": [8, 18], "color": "rgba(245, 158, 11, 0.22)"},
                    {"range": [18, max_range], "color": "rgba(16, 185, 129, 0.22)"},
                ],
            },
        )
    )
    return style_figure(fig, height=250)


def make_speed_gauge(speed_kmh: float, title: str = "Average Speed", max_kmh: float = 140.0) -> go.Figure:
    """Create a speedometer gauge for calibrated vehicle speeds."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(float(speed_kmh), 1),
            title={"text": title, "font": {"size": 15}},
            number={"suffix": " km/h", "font": {"size": 24}},
            gauge={
                "axis": {"range": [0, max(max_kmh, speed_kmh * 1.2)]},
                "bar": {"color": "#10B981"},
                "steps": [
                    {"range": [0, 40], "color": "rgba(16, 185, 129, 0.18)"},
                    {"range": [40, 80], "color": "rgba(245, 158, 11, 0.18)"},
                    {"range": [80, max_kmh], "color": "rgba(239, 68, 68, 0.22)"},
                ],
            },
        )
    )
    return style_figure(fig, height=240)


def make_category_chart(
    category_counts: Dict[str, int],
    chart_type: str = "Bar",
    title: str = "Vehicle Category Distribution",
) -> go.Figure:
    """Build an interactive Bar or Donut chart of vehicle categories."""
    df = pd.DataFrame(
        {"Category": list(category_counts.keys()), "Count": list(category_counts.values())}
    )
    if chart_type == "Donut":
        fig = px.pie(
            df,
            names="Category",
            values="Count",
            hole=0.48,
            color="Category",
            color_discrete_map=VEHICLE_COLOR_MAP,
            title=title,
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
    else:
        fig = px.bar(
            df,
            x="Category",
            y="Count",
            color="Category",
            color_discrete_map=VEHICLE_COLOR_MAP,
            text_auto=True,
            title=title,
        )
        fig.update_layout(showlegend=False)
    return style_figure(fig, height=340)


def make_density_timeline(density_rows: List[Dict[str, Any]], show_regions: bool = True) -> go.Figure:
    """Plot overall and per-region vehicle density over time with threshold bands."""
    df = pd.DataFrame(density_rows)
    if not show_regions:
        df = df[df["region_name"] == "Overall"]
    if df.empty:
        df = pd.DataFrame(density_rows)

    fig = px.line(
        df,
        x="timestamp_sec",
        y="vehicle_count",
        color="region_name",
        markers=False,
        title="Traffic Density Timeline (Unique Vehicles per Zone)",
        labels={"timestamp_sec": "Time (s)", "vehicle_count": "Vehicles", "region_name": "Zone"},
    )
    return style_figure(fig, height=350)
