import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def histogram(df: pd.DataFrame, column: str, title: str = None):
    if column not in df:
        raise ValueError(f"Column '{column}' was not found.")
    return px.histogram(df, x=column, title=title or f"Distribution of {column}")


def bar_chart(df: pd.DataFrame, column: str, title: str = None):
    counts = df[column].value_counts(dropna=False).reset_index()
    counts.columns = [column, "count"]
    return px.bar(counts, x=column, y="count", title=title or f"Frequency of {column}")


def box_plot(df: pd.DataFrame, x: str, y: str = None):
    return px.box(df, x=x, y=y, title=f"Box plot of {y or x} by {x}")


def scatter_plot(df: pd.DataFrame, x: str, y: str, color: str = None):
    return px.scatter(df, x=x, y=y, color=color, title=f"{y} by {x}")


def correlation_heatmap(df: pd.DataFrame):
    numerical = df.select_dtypes(include=["number"])
    if numerical.shape[1] < 2:
        raise ValueError("At least two numerical columns are required.")
    corr = numerical.corr()
    figure = go.Figure(data=go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index,
        colorscale="RdBu", zmin=-1, zmax=1,
        text=corr.round(2).values, texttemplate="%{text}",
    ))
    figure.update_layout(title="Numerical Feature Correlation", xaxis_title="Feature", yaxis_title="Feature")
    return figure
