import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from charts import (
    chart_city_bar,
    chart_resolution_hist,
    chart_corr_heatmap
)


def load_data():
    tickets = pd.read_csv("data/clean/tickets.csv")
    features = pd.read_csv("outputs/subscriber_features.csv")
    return tickets, features


def test_city_bar_chart():
    tickets, _ = load_data()

    fig = chart_city_bar(tickets)

    assert any(char.isdigit() for char in fig.axes[0].get_title())
    assert fig.axes[0].get_ylim()[0] == 0
    assert fig.axes[0].get_legend() is None

    plt.close(fig)


def test_resolution_histogram():
    tickets, _ = load_data()

    fig = chart_resolution_hist(tickets)

    assert any(char.isdigit() for char in fig.axes[0].get_title())
    assert len(fig.axes[0].patches) > 5

    plt.close(fig)


def test_correlation_heatmap():
    _, features = load_data()

    fig = chart_corr_heatmap(features)

    assert any(char.isdigit() for char in fig.axes[0].get_title())

    plt.close(fig)