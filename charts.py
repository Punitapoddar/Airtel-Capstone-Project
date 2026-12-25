import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


def chart_city_bar(tickets):

    metro_cities = [
        "Bengaluru",
        "Delhi",
        "Hyderabad",
        "Mumbai"
    ]

    data = tickets[
        tickets["city"].isin(metro_cities)
    ]

    city_means = (
        data.groupby("city")["resolution_hours"]
        .mean()
        .reindex(metro_cities)
    )

    fig, ax = plt.subplots()

    city_means.plot(kind="bar", ax=ax)

    ax.set_title("1. Average Resolution Hours by City")
    ax.set_xlabel("City")
    ax.set_ylabel("Average Resolution Hours")
    ax.set_ylim(bottom=0)

    return fig


def chart_resolution_hist(tickets):

    fig, ax = plt.subplots()

    ax.hist(
        tickets["resolution_hours"].dropna(),
        bins=30
    )

    ax.set_title("2. Distribution of Resolution Hours")
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Frequency")

    return fig


def chart_corr_heatmap(features):

    correlation = features.corr(numeric_only=True)

    fig, ax = plt.subplots()

    image = ax.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    ax.set_title("3. Subscriber Features Correlation Matrix")

    ax.set_xticks(range(len(correlation.columns)))
    ax.set_yticks(range(len(correlation.columns)))

    ax.set_xticklabels(
        correlation.columns,
        rotation=90
    )

    ax.set_yticklabels(correlation.columns)

    fig.colorbar(image, ax=ax)

    fig.tight_layout()

    return fig