"""Charts for the analysis. Run:  python charts.py  (EDA charts only)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter

from data_prep import NUMERIC, ROOT, TARGET, clean, load_raw

FIGURES = ROOT / "reports" / "figures"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b8b8b8"
LAKH = 100_000

sns.set_theme(style="whitegrid", rc={
    "axes.edgecolor": "#cccccc", "grid.color": "#ececec", "text.color": "#191919",
    "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False})
in_lakh = FuncFormatter(lambda v, _: f"{v / LAKH:g}")


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=130)
    plt.close(fig)


def eda_charts():
    df = clean(load_raw())

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df[TARGET].clip(upper=30 * LAKH), bins=60, color=BLUE, ax=ax)
    ax.xaxis.set_major_formatter(in_lakh)
    ax.set(title="Most used cars sell below ₹10 lakh",
           xlabel="Selling price (₹ lakh, last bar = 30 or more)", ylabel="Cars")
    save(fig, "01_price_distribution.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    by_age = df[df["age"] <= 15].groupby("age")[TARGET].median()
    ax.plot(by_age.index, by_age.values, color=BLUE, lw=2, marker="o")
    ax.yaxis.set_major_formatter(in_lakh)
    ax.set_ylim(0)
    ax.set(title="Older cars sell for less", xlabel="Car age (years)",
           ylabel="Median price (₹ lakh)")
    save(fig, "02_price_by_age.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, col, label in [(axes[0], "km_driven", "Kilometres driven"),
                           (axes[1], "max_power", "Max power (bhp)")]:
        ax.scatter(df[col], df[TARGET], s=9, alpha=0.25, color=BLUE, linewidths=0)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(in_lakh)
        ax.set(xlabel=label)
    axes[0].set_xlim(0, 300_000)
    axes[0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
    axes[0].set(ylabel="Price (₹ lakh, log scale)", title="Price vs distance driven")
    axes[1].set(title="Price vs engine power")
    save(fig, "03_price_vs_km_and_power.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, col in zip(axes, ["fuel", "transmission"]):
        order = df.groupby(col)[TARGET].median().sort_values(ascending=False).index
        sns.boxplot(df, x=col, y=TARGET, order=order, color=BLUE, width=0.5,
                    showfliers=False, ax=ax, boxprops={"alpha": 0.6})
        counts = df[col].value_counts()
        ax.set_xticks(range(len(order)), [f"{k}\n({counts[k]:,} cars)" for k in order])
        ax.yaxis.set_major_formatter(in_lakh)
        ax.set(title=f"Price by {col}", xlabel="", ylabel="Price (₹ lakh)")
    save(fig, "04_price_by_fuel_and_transmission.png")

    fig, ax = plt.subplots(figsize=(7, 5.5))
    corr = df[[TARGET, *NUMERIC]].corr(method="spearman")
    sns.heatmap(corr, annot=True, fmt=".2f", vmin=-1, vmax=1, ax=ax, linewidths=2,
                cmap=sns.blend_palette([ORANGE, "#f0f0f0", BLUE], as_cmap=True))
    ax.set_title("Rank correlation between numeric columns")
    save(fig, "05_correlation.png")


def model_charts(metrics, test_table, importance):
    results = metrics["results"]
    best = metrics["best_model"]

    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    names = sorted(results, key=lambda n: results[n]["mae"], reverse=True)
    values = [results[n]["mae"] for n in names]
    bars = ax.barh(names, values, height=0.55,
                   color=[BLUE if n == best else GREY for n in names])
    ax.bar_label(bars, [f"₹{v:,.0f}" for v in values], padding=4)
    ax.margins(x=0.15)
    ax.grid(False)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Average error on test cars (lower is better)")
    save(fig, "06_model_comparison.png")

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(test_table["actual"], test_table["predicted"], s=12, alpha=0.35,
               color=BLUE, linewidths=0)
    ends = [test_table["actual"].min(), test_table["actual"].max()]
    ax.plot(ends, ends, color="#666666", lw=1.5, ls="--")
    ax.set(xscale="log", yscale="log", title=f"{best}: actual vs predicted",
           xlabel="Actual price (₹ lakh, log scale)",
           ylabel="Predicted price (₹ lakh, log scale)")
    ax.xaxis.set_major_formatter(in_lakh)
    ax.yaxis.set_major_formatter(in_lakh)
    save(fig, "07_actual_vs_predicted.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ordered = importance.sort_values()
    bars = ax.barh(ordered.index, ordered.values, height=0.6,
                   color=[BLUE if f in metrics["features"] else GREY
                          for f in ordered.index])
    ax.bar_label(bars, [f"₹{v:,.0f}" for v in ordered.values], padding=4)
    ax.margins(x=0.15)
    ax.grid(False)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Error increase when a column is shuffled (grey = dropped)")
    save(fig, "08_feature_importance.png")


if __name__ == "__main__":
    eda_charts()
    print(f"Charts saved in {FIGURES}")
