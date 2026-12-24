"""Reusable visual helpers for the premium dashboard UI."""

import plotly.express as px
import streamlit as st


PLOTLY_TEMPLATE = "plotly_dark"
PLOTLY_COLORS = ["#9b8afb", "#22d3ee", "#f472b6", "#a3e635", "#fbbf24", "#60a5fa"]


def render_page_header(eyebrow: str, title: str, subtitle: str, icon: str) -> None:
    st.caption(eyebrow.upper())
    st.title(title, icon=icon)
    st.caption(subtitle)


def format_inr(value: float) -> str:
    return f"₹{value:,.0f}"


def style_figure(figure, *, height: int = 340):
    figure.update_layout(
        template=PLOTLY_TEMPLATE,
        height=height,
        margin={"l": 12, "r": 12, "t": 28, "b": 12},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, Arial, sans-serif", "color": "#cbd5e1"},
        legend={"bgcolor": "rgba(0,0,0,0)", "font": {"color": "#cbd5e1"}},
        hoverlabel={"bgcolor": "#111827", "font": {"color": "#f8fafc"}},
    )
    figure.update_xaxes(showgrid=False, zeroline=False, linecolor="#273449")
    figure.update_yaxes(gridcolor="#273449", zeroline=False)
    return figure


def render_plot(figure, alt: str, *, height: int = 340) -> None:
    st.plotly_chart(
        style_figure(figure, height=height),
        width="stretch",
        theme=None,
        config={"displayModeBar": False, "responsive": True},
        alt=alt,
    )


def empty_state(message: str) -> None:
    st.info(message, icon=":material/info:")
