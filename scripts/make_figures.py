"""Rebuild the result figures (3 to 6) from the JSON files in final_eval/s5/."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "final_eval" / "s5"
OUT = ROOT / "paper_figures"

CITIES = {
    "delhi_cp": "Delhi CP",
    "hyderabad_abids": "Hyderabad Abids",
    "chennai_omr": "Chennai OMR",
    "bengaluru_mg_road": "Bengaluru MG Road",
}
MODES = {
    "kairos": ("KAIROS", "o", "#0f9d8c"),
    "prior_only": ("Prior only", "^", "#3b5bdb"),
    "actuated": ("Actuated", "D", "#f2a93b"),
    "maxpressure": ("MaxPressure", "s", "#8a93a6"),
}


def values(name, mode, key):
    runs = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))["per_seed"][mode]
    return np.array([r[key] for r in runs], dtype=float)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=180)
    fig.savefig(OUT / f"{name}.svg")
    plt.close(fig)


def delay_by_city():
    fig, ax = plt.subplots(figsize=(10, 5))
    for y, city in enumerate(CITIES):
        fixed = values(f"{city}_s5", "fixed", "timeloss_s").mean()
        for mode, (label, marker, color) in MODES.items():
            change = 100 * (values(f"{city}_s5", mode, "timeloss_s").mean() / fixed - 1)
            ax.scatter(change, y, marker=marker, color=color, s=70, label=label if y == 0 else None)
    ax.axvline(0, color="#555", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(CITIES)), list(CITIES.values()))
    ax.invert_yaxis()
    ax.set_xlabel("Change in mean time loss vs fixed-time (%), lower is better")
    ax.set_title("Mean delay relative to fixed-time (five seeds)")
    ax.legend()
    save(fig, "fig3_consistency_dotplot")


def ambulance_by_city():
    fig, ax = plt.subplots(figsize=(10, 5))
    for y, city in enumerate(CITIES):
        fixed = values(f"{city}_s5", "fixed", "amb_s").mean()
        ours = values(f"{city}_s5", "kairos", "amb_s").mean()
        ax.plot([ours, fixed], [y, y], color="#bbb", zorder=1)
        for x, label, color in ((fixed, "Fixed-time", "#8a93a6"), (ours, "KAIROS", "#0f9d8c")):
            ax.scatter(x, y, color=color, s=80, zorder=2, label=label if y == 0 else None)
            ax.annotate(f"{x:.0f}s", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
    ax.set_yticks(range(len(CITIES)), list(CITIES.values()))
    ax.set_ylim(len(CITIES) - 0.5, -0.6)
    ax.set_xlabel("Mean ambulance transit time (s), unfinished trips counted at the time limit")
    ax.set_title("Ambulance transit time (five seeds)")
    ax.legend()
    save(fig, "fig4_ambulance_dumbbell")


def shield_on_off():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    panels = (
        ("ws_conflicts", "Green on flagged lane (junction-s)"),
        ("timeloss_s", "Mean time loss (s)"),
        ("amb_s", "Ambulance transit (s)"),
    )
    cities = ("bengaluru_mg_road", "delhi_cp")
    x = np.arange(len(cities))
    for ax, (key, title) in zip(axes, panels):
        for shift, suffix, label, color in ((-0.2, "_noshield", "Shield off", "#f2a93b"), (0.2, "", "Shield on", "#0f9d8c")):
            heights = [values(f"{c}_chaos{suffix}_s5", "kairos", key).mean() for c in cities]
            ax.bar_label(ax.bar(x + shift, heights, 0.4, color=color, label=label), fmt="%.0f")
        ax.set_xticks(x, [CITIES[c] for c in cities])
        ax.margins(y=0.2)
        ax.set_title(title, fontsize=10)
    axes[0].legend()
    fig.suptitle("Road blockage with an injected wrong-side flag (five seeds)")
    save(fig, "fig5_chaos_shield")


def noise_curve():
    names = ["delhi_cp_s5", "delhi_cp_noise15_drop10_s5", "delhi_cp_noise30_drop20_s5"]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 5))
    for mode in ("kairos", "prior_only"):
        label, marker, color = MODES[mode]
        runs = [values(n, mode, "timeloss_s") for n in names]
        ax.errorbar(x, [r.mean() for r in runs], yerr=[r.std(ddof=1) for r in runs],
                    marker=marker, color=color, label=label, capsize=4)
    ax.axhline(values(names[0], "fixed", "timeloss_s").mean(), color="#555", linestyle="--", label="Fixed-time")
    ax.set_xticks(x, ["Clean", "15% noise, 10% dropout", "30% noise, 20% dropout"])
    ax.set_ylabel("Mean time loss (s)")
    ax.set_title("Delhi CP under simulated sensor noise (five seeds)")
    ax.legend()
    save(fig, "fig6_noise_curve")


if __name__ == "__main__":
    delay_by_city()
    ambulance_by_city()
    shield_on_off()
    noise_curve()
