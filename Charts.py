"""Part C - chart contract. Every function returns a matplotlib Figure and never saves a file."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed(tickets):
    return tickets[tickets["resolution_hours"].notna()]


def chart_city_bar(tickets):
    closed = _closed(tickets)
    means = closed[closed["city"].isin(METROS)].groupby("city")["resolution_hours"].mean().reindex(METROS)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(means.index, means.values, color="#4c78a8")
    ax.set_ylim(bottom=0)
    for i, v in enumerate(means.values):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom")
    ax.set_title(f"{means.idxmax()} is slowest at {means.max():.1f} h, "
                 f"{means.idxmin()} fastest at {means.min():.1f} h")
    ax.set_xlabel("Metro city")
    ax.set_ylabel("Mean resolution time (hours)")
    return fig


def chart_resolution_hist(tickets):
    values = _closed(tickets)["resolution_hours"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(values, bins=30, color="#59a14f", edgecolor="white")
    ax.axvline(values.median(), color="black", linestyle="--")
    ax.set_title(f"Half of tickets close within {values.median():.1f} h, "
                 f"but the slowest 10% take over {values.quantile(0.9):.0f} h")
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Number of tickets")
    return fig


def chart_corr_heatmap(features):
    corr = features.select_dtypes("number").corr()
    others = corr["churned"].drop("churned")
    top = others.abs().idxmax()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=75, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    fig.colorbar(im, ax=ax, label="Correlation")
    ax.set_title(f"Churn is most correlated with {top} (r = {others[top]:.2f})")
    fig.tight_layout()
    return fig