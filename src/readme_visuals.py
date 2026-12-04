"""Render the Box n' Lap README graphics from saved aggregate results."""

import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = ROOT / "figures" / "readme"
PROJECT = "Box n' Lap"
TAGLINE = "Box earlier. Lap faster."
BACKGROUND = "#191c21"
PANEL = "#242931"
TEXT = "#f4f5f7"
MUTED = "#bcc4cf"
GRID = "#404751"
RED = "#ff6965"
COLORS = {"rnn": "#75cafa", "lstm": RED, "gru": "#f6c878", "baseline": MUTED}
ARCHITECTURES = ("rnn", "lstm", "gru")
MARKERS = {"rnn": "o", "lstm": "s", "gru": "^"}
MAE = "mean_mae_seconds"
SEED_SD = "std_mae_seconds"
BASELINES = {"persistence": "Persistence", "moving_average": "Moving average", "linear_regression": "Linear regression"}


def read_csv(relative_path):
    with (RESULTS / relative_path).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def read_json(relative_path):
    return json.loads((RESULTS / relative_path).read_text(encoding="utf-8"))


def model_label(row):
    if row["architecture"] == "baseline":
        return BASELINES[row["configuration"]]
    inputs = "Lap-only" if row["feature_set"] == "LAPONLY" else "Full"
    return f'{row["architecture"].upper()} · {inputs} {row["prediction_mode"]} · h{row["hidden_size"]}'


def canvas(title, subtitle, height):
    fig = plt.figure(figsize=(9.6, height), facecolor=BACKGROUND)
    fig.text(0.035, 1 - 0.23 / height, PROJECT, color=RED, fontsize=12, weight="bold", va="top")
    fig.text(0.035, 1 - 0.51 / height, title, color=TEXT, fontsize=22, weight="bold", va="top")
    fig.text(0.035, 1 - 0.92 / height, subtitle, color=MUTED, fontsize=12, va="top")
    return fig


def axis(fig, bounds, grid="x"):
    ax = fig.add_axes(bounds, facecolor=BACKGROUND)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, linewidth=0.65)
    ax.tick_params(colors=MUTED, length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def save(fig, name, title):
    fig.savefig(OUTPUT / f"{name}.svg", metadata={"Title": f"{PROJECT} | {title}", "Date": None})
    plt.close(fig)


def banner(splits):
    years = f'{splits["train"]["years"][0]}-{splits["test"]["years"][-1]}'
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="960" height="234" viewBox="0 0 960 234" role="img" aria-labelledby="title description">
  <title id="title">{escape(PROJECT)}</title>
  <desc id="description">{escape(TAGLINE)} Formula 1 race pace forecasting with RNN, LSTM and GRU on the {years} dataset.</desc>
  <rect width="960" height="234" rx="14" fill="{BACKGROUND}"/>
  <path d="M38 34h39l-10 7H38z" fill="{RED}"/>
  <path d="M641 62h278M641 94h278M641 126h278M641 158h278M680 49v127M741 49v127M802 49v127M863 49v127" fill="none" stroke="{GRID}"/>
  <path d="M641 136h42l18-18h40l22-36h40l15 15h37l25-27h39" fill="none" stroke="{RED}" stroke-width="3" stroke-linejoin="round"/>
  <path d="M641 154h63l20-13h46l22-20h44l22 8 29-17h32" fill="none" stroke="#75cafa" stroke-width="2" stroke-linejoin="round"/>
  <path d="M641 164h54l22-9h83l22-15h43l27-9h27" fill="none" stroke="#f6c878" stroke-width="2" stroke-linejoin="round"/>
  <g font-family="system-ui, Segoe UI, sans-serif">
    <text x="36" y="103" fill="{TEXT}" font-size="64" font-weight="750">{escape(PROJECT)}</text>
    <text x="39" y="139" fill="{RED}" font-size="22" font-weight="650">{escape(TAGLINE)}</text>
    <text x="39" y="173" fill="{TEXT}" font-size="21">Formula 1 race pace forecasting</text>
    <text x="39" y="207" fill="{MUTED}" font-size="16" letter-spacing="1.1">RNN / LSTM / GRU</text>
    <text x="919" y="207" fill="{MUTED}" font-size="16" text-anchor="end">{years}</text>
  </g>
</svg>
"""
    (OUTPUT / "banner.svg").write_text(svg, encoding="utf-8", newline="\n")


def dataset_timeline(splits):
    title = "Dataset timeline"
    fig = canvas(title, "Next-lap targets with five completed clean-pace laps", 2.6)
    ax = fig.add_axes((0.04, 0.12, 0.92, 0.42))
    ax.set(xlim=(0, 4), ylim=(0, 1))
    ax.set_axis_off()
    start = 0
    for split, label in (("train", "Training"), ("validation", "Validation"), ("test", "Held-out test")):
        row = splits[split]
        width = len(row["years"])
        color = RED if split == "test" else MUTED
        ax.axvspan(start, start + width - 0.06, color=PANEL, linewidth=0)
        ax.hlines(0.99, start, start + width - 0.06, color=color, linewidth=3)
        center = start + (width - 0.06) / 2
        ax.text(center, 0.73, label, color=color, ha="center", weight="bold", fontsize=13)
        ax.text(center, 0.46, "–".join(map(str, row["years"])), ha="center", fontsize=15, weight="bold")
        ax.text(center, 0.19, f'{row["eligible_windows"]["5"]:,} targets', ha="center", color=MUTED)
        start += width
    save(fig, "dataset_timeline", title)


def leaderboard(rows, primary, cohort):
    title = "Held-out model leaderboard"
    fig = canvas(title, f"{cohort}  /  Neural means across three seeds", 6.5)
    ax = axis(fig, (0.42, 0.11, 0.51, 0.70))
    ordered = sorted(rows, key=lambda row: float(row[MAE]))
    labels = []
    for index, row in enumerate(ordered):
        value = float(row[MAE])
        if row["feature_set"] == "LAPONLY":
            ax.axhspan(index - 0.47, index + 0.47, color=PANEL, linewidth=0)
        label = model_label(row)
        if row["configuration"] == primary:
            label += " (primary)"
        labels.append(label)
        ax.barh(index, value, color=COLORS[row["architecture"]], height=0.53)
        ax.text(value + 0.016, index, f"{value:.4f}", va="center", fontsize=11)
    ax.set(yticks=range(len(ordered)), yticklabels=labels, xlabel="Mean absolute error (s)",
           xlim=(0, max(float(row[MAE]) for row in ordered) + 0.15))
    for tick, row in zip(ax.get_yticklabels(), ordered):
        if row["feature_set"] == "LAPONLY":
            tick.set(color=COLORS[row["architecture"]], weight="bold")
    ax.invert_yaxis()
    save(fig, "test_leaderboard", title)


def direct_vs_residual(rows, cohort):
    title = "Direct vs residual prediction"
    fig = canvas(title, f"{cohort}  /  Matched FULL inputs and hidden size 64", 4.1)
    ax = axis(fig, (0.10, 0.21, 0.84, 0.47))
    matched = {
        (row["architecture"], row["prediction_mode"]): row
        for row in rows if row["feature_set"] == "FULL" and row["hidden_size"] == "64"
    }
    for index, architecture in enumerate(ARCHITECTURES):
        color = COLORS[architecture]
        for mode, shift, fill in (("direct", -0.17, BACKGROUND), ("residual", 0.17, color)):
            row = matched[architecture, mode]
            value, deviation = float(row[MAE]), float(row[SEED_SD])
            ax.barh(index + shift, value, height=0.24, color=fill, edgecolor=color, linewidth=1.5,
                    xerr=deviation, error_kw={"ecolor": TEXT, "capsize": 3, "elinewidth": 1.1})
            ax.text(value + deviation + 0.018, index + shift, f"{value:.4f}", va="center", fontsize=11)
    ax.set(yticks=range(3), yticklabels=[arch.upper() for arch in ARCHITECTURES],
           xlabel="Held-out MAE (s)", xlim=(0, max(float(row[MAE]) + float(row[SEED_SD]) for row in matched.values()) + 0.12))
    ax.invert_yaxis()
    fig.text(0.035, 0.042, "Outline = direct  /  Solid = residual  /  Error bars = ±1 seed SD", color=MUTED)
    save(fig, "direct_vs_residual", title)


def feature_ablation(rows, validation_year, targets):
    title = "Feature ablation"
    fig = canvas(title, f"{validation_year} validation  /  {targets:,} targets  /  Residual models", 4.4)
    ax = axis(fig, (0.12, 0.25, 0.81, 0.37), grid="y")
    features = ("FULL", "NOTYRE", "NOIDENTITY", "LAPONLY")
    by_case = {(row["architecture"], row["feature_set"]): row for row in rows}
    for shift, architecture in zip((-0.12, 0, 0.12), ARCHITECTURES):
        cases = [by_case[architecture, feature] for feature in features]
        ax.errorbar([index + shift for index in range(len(features))],
                    [float(row[MAE]) for row in cases], yerr=[float(row[SEED_SD]) for row in cases],
                    color=COLORS[architecture], marker=MARKERS[architecture], capsize=4,
                    linestyle="none", label=architecture.upper())
    persistence = float(rows[0]["persistence_mae_seconds"])
    ax.axhline(persistence, color=MUTED, linestyle="--", label="Persistence")
    ax.set(xticks=range(len(features)), ylabel="Validation MAE (s)", xlim=(-0.38, len(features) - 0.62),
           xticklabels=[f'{feature}\nInputs: {by_case["rnn", feature]["input_size"]}' for feature in features])
    ax.yaxis.set_major_locator(MultipleLocator(0.005))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.07), ncols=4, frameon=False)
    fig.text(0.035, 0.055, f"Error bars = ±1 sample SD across three seeds  /  Persistence MAE = {persistence:.3f} s",
             color=MUTED)
    save(fig, "feature_ablation", title)


def validation_vs_test(rows, validation_year, test_year, targets, test_targets):
    title = "Validation vs held-out test"
    fig = canvas(title, f"Residual models  /  {validation_year}: {targets:,} targets  /  {test_year}: {test_targets:,} targets", 4.9)
    ax = axis(fig, (0.36, 0.19, 0.56, 0.49))
    persistence = next(float(row["mean_validation_mae_seconds"]) for row in rows
                       if row["configuration"] == "persistence")
    residual = [row for row in rows if row["prediction_mode"] == "residual"]
    residual.sort(key=lambda row: (row["feature_set"] != "LAPONLY", row["hidden_size"],
                                   ARCHITECTURES.index(row["architecture"])))
    ax.axvline(0, color=MUTED, linewidth=1, linestyle="--")
    for index, row in enumerate(residual):
        color = COLORS[row["architecture"]]
        validation = 100 * (1 - float(row["mean_validation_mae_seconds"]) / persistence)
        test = float(row["mae_improvement_vs_persistence_pct"])
        if row["feature_set"] == "LAPONLY":
            ax.axhspan(index - 0.46, index + 0.46, color=PANEL, linewidth=0)
        ax.plot([validation, test], [index + 0.13, index - 0.13], color=color, linewidth=1.1)
        ax.scatter(validation, index + 0.13, facecolor=BACKGROUND, edgecolor=color, zorder=3, s=44)
        ax.scatter(test, index - 0.13, color=color, marker="D", zorder=3, s=30)
    ax.set(yticks=range(len(residual)), yticklabels=[model_label(row) for row in residual],
           xlim=(-0.5, 6), xlabel="MAE improvement over season-matched persistence (%)")
    ax.invert_yaxis()
    handles = [
        Line2D([], [], marker="o", markerfacecolor=BACKGROUND, color=MUTED, linestyle="none",
               label=f"{validation_year} validation"),
        Line2D([], [], marker="D", color=MUTED, linestyle="none", label=f"{test_year} held-out test"),
    ]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1.02), ncols=2, frameon=False)
    fig.text(0.035, 0.045, "Positive values indicate lower MAE than persistence in that season.", color=MUTED)
    save(fig, "validation_vs_test", title)


def paired_bootstrap(rows, final_rows, test_year):
    title = "Paired race-bootstrap intervals"
    primary = next(row for row in rows if row["comparison_role"] == "primary")
    subtitle = (f'{test_year} held-out test  /  {int(primary["n_samples"]):,} targets across '
                f'{primary["n_grands_prix"]} Grands Prix  /  {int(primary["bootstrap_replicates"]):,} race resamples')
    fig = canvas(title, subtitle, 7.4)
    configurations = {row["configuration"]: row for row in final_rows}
    groups = (
        ("Residual models  /  Detail scale", (0.42, 0.49, 0.50, 0.29), ("residual",)),
        ("Direct models and other baselines  /  Wider scale", (0.42, 0.15, 0.50, 0.22), ("direct", "baseline")),
    )
    for panel_title, bounds, modes in groups:
        ax = axis(fig, bounds)
        ax.set_title(panel_title, loc="left", pad=11, fontsize=13)
        ax.axvline(0, color=MUTED, linewidth=1, linestyle="--")
        cases = [row for row in rows if configurations[row["configuration"]]["prediction_mode"] in modes]
        cases.sort(key=lambda row: float(row["mean_mae_difference_seconds"]))
        labels = []
        for index, row in enumerate(cases):
            configuration = configurations[row["configuration"]]
            value = float(row["mean_mae_difference_seconds"])
            lower, upper = float(row["ci95_lower_seconds"]), float(row["ci95_upper_seconds"])
            color = COLORS[configuration["architecture"]]
            is_primary = row["comparison_role"] == "primary"
            labels.append(model_label(configuration) + (" (primary)" if is_primary else ""))
            if is_primary:
                ax.axhspan(index - 0.44, index + 0.44, color=PANEL, linewidth=0)
            ax.errorbar(value, index, xerr=[[value - lower], [upper - value]], color=color, capsize=3,
                        fmt="o", markerfacecolor=BACKGROUND if lower <= 0 <= upper else color,
                        markersize=7 if is_primary else 5.5, elinewidth=2.4 if is_primary else 1.5)
        ax.set(yticks=range(len(cases)), yticklabels=labels, ylim=(len(cases) - 0.5, -0.5))
        ax.margins(x=0.10)
        for tick, row in zip(ax.get_yticklabels(), cases):
            if row["comparison_role"] == "primary":
                tick.set(color=RED, weight="bold")
    fig.text(0.42, 0.078, "Model MAE minus persistence MAE (s)", color=TEXT)
    fig.text(0.035, 0.032, "Negative favors the model  /  Open markers: 95% interval includes zero  /  Other comparisons are secondary",
             color=MUTED, fontsize=11)
    save(fig, "paired_bootstrap", title)


def main():
    splits = read_json("preprocessing_summary.json")["splits"]
    evaluation = read_json("final_test/evaluation.json")
    test_rows = read_csv("final_test/configuration_summary.csv")
    ablations = read_csv("feature_ablation/configuration_summary.csv")
    intervals = read_csv("final_test/paired_race_bootstrap.csv")
    validation_year = splits["validation"]["years"][0]
    test_year = splits["test"]["years"][0]
    validation_targets = splits["validation"]["eligible_windows"]["5"]
    test_targets = evaluation["test_targets"]
    test_races = intervals[0]["n_grands_prix"]
    test_cohort = f"{test_year} held-out test  /  {test_targets:,} targets across {test_races} Grands Prix"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    banner(splits)
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 12, "text.color": TEXT,
        "axes.labelcolor": TEXT, "savefig.facecolor": BACKGROUND, "svg.hashsalt": PROJECT,
    }):
        dataset_timeline(splits)
        leaderboard(test_rows, evaluation["primary_comparison"]["configuration"], test_cohort)
        direct_vs_residual(test_rows, test_cohort)
        feature_ablation(ablations, validation_year, validation_targets)
        validation_vs_test(test_rows, validation_year, test_year, validation_targets, test_targets)
        paired_bootstrap(intervals, test_rows, test_year)


if __name__ == "__main__":
    main()
