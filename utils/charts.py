"""Shared Plotly styling so every page looks like one product."""
from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

TEAL, NAVY, AMBER, RED, GREY = "#0E7C86", "#14212B", "#F2A541", "#D1495B", "#8A99A6"
VEHICLE_COLORS = {"car": "#2563EB", "motorcycle": "#F2A541", "bus": "#10A37F", "truck": "#7C5CC4"}
WEATHER_COLORS = {"dry": "#E8B04B", "drizzle": "#9CC7D9", "light_rain": "#4F9FC4", "moderate_rain": "#2B6E9E",
                  "heavy_rain": "#173F66", "unknown": GREY}
WEEK_COLORS = {"Weekday": TEAL, "Weekend": AMBER}
CATEGORY_COLORS = {"school": "#E07A5F", "university": "#9C6ADE", "mall": "#E5A00D", "office": "#3D5A80",
                   "hospital": "#D1495B", "station": "#0E7C86", "market": "#81B29A", "nightlife": "#B5179E",
                   "all cameras": "#14212B"}
SEQ_SCALE = ["#F1F7F8", "#BFE0E3", "#6FB8C0", "#0E7C86", "#0B4F57"]
DIV_SCALE = ["#2B6E9E", "#9CC7D9", "#F5F5F5", "#F2C18B", "#D1495B"]


def style(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=44, b=10), font=dict(family="Inter, sans-serif", size=13, color=NAVY),
        plot_bgcolor="white", paper_bgcolor="white", showlegend=legend, title_font=dict(size=15),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, title_text=""),
        hoverlabel=dict(bgcolor="white", font_size=12))
    fig.update_xaxes(showgrid=False, linecolor="#D5DDE3", ticks="outside", tickcolor="#D5DDE3")
    fig.update_yaxes(gridcolor="#EDF1F4", zeroline=False)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def camera_map(cams, color: str | None = None, size: str | None = None, hover: list[str] | None = None,
               height: int = 520, color_map: dict | None = None, continuous: bool = False):
    """Camera map built with go.Scattermap (renders more reliably than px.scatter_map)."""
    hover = hover or ["camera_id"]
    text = cams["location_en"].fillna("").astype(str) + "<br>" + cams[hover].astype(str).apply(
        lambda r: "<br>".join(f"{k}: {v}" for k, v in r.items()), axis=1)
    fig = go.Figure()
    if color and not continuous:
        for value, part in cams.groupby(color):
            fig.add_trace(go.Scattermap(lat=part["latitude"], lon=part["longitude"], mode="markers", name=str(value),
                                        marker=dict(size=11, color=(color_map or {}).get(value)),
                                        text=text.loc[part.index], hovertemplate="%{text}<extra></extra>"))
    else:
        marker = dict(size=11, color=TEAL)
        if color:
            vals = cams[color].astype(float)
            marker = dict(color=vals, colorscale=SEQ_SCALE, showscale=True,
                          colorbar=dict(thickness=10, len=0.6, title=dict(text=color.replace("_", " "))))
            if size:
                sv = cams[size].astype(float)
                marker["size"] = 7 + 14 * (sv - sv.min()) / max(sv.max() - sv.min(), 1e-9)
        fig.add_trace(go.Scattermap(lat=cams["latitude"], lon=cams["longitude"], mode="markers", marker=marker,
                                    text=text, hovertemplate="%{text}<extra></extra>", showlegend=False))
    fig.update_layout(map=dict(style="carto-positron", zoom=11.2, center=dict(lat=13.765, lon=100.53)),
                      height=height, margin=dict(l=0, r=0, t=0, b=0),
                      legend=dict(orientation="h", y=1.0, x=0, bgcolor="rgba(255,255,255,.8)"))
    return fig


def kpi(col, label: str, value: str, help_text: str | None = None) -> None:
    col.metric(label, value, help=help_text)


def note(text: str) -> None:
    st.caption(text)
