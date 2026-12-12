import os
import json
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 12.5,
    "axes.titlesize": 14.5,
    "axes.labelsize": 13.0,
    "xtick.labelsize": 12.0,
    "ytick.labelsize": 12.0,
    "legend.fontsize": 11.5,
    "savefig.dpi": 300,
})

from matplotlib.patches import FancyBboxPatch

OUT = "paper_figures_v2"
os.makedirs(OUT, exist_ok=True)

NAVY  = "#0F2B46"
TEAL  = "#0E9F8E"
TEAL_BG = "#E6F7F5"
GREY  = "#8A94A6"
LIGHT = "#F8FAFC"
BORDER = "#CBD5E1"
AMBER = "#F2A93B"
AMBER_BG = "#FEF6E7"
RED   = "#D64545"
RED_BG = "#FDECEC"
SLATE = "#334155"
BLUE  = "#2563EB"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": BORDER,
    "axes.labelcolor": NAVY,
    "axes.titlecolor": NAVY,
    "xtick.color": SLATE,
    "ytick.color": NAVY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
})


def load_s5(name):
    with open(f"final_eval/s5/{name}", "r", encoding="utf-8") as f:
        base = json.load(f)["summary"]
    cap_path = f"final_eval/s5_capped/{name}"
    if os.path.exists(cap_path):
        with open(cap_path, "r", encoding="utf-8") as f:
            cap = json.load(f)["summary"]
        for k in ("fixed", "kairos_v4"):
            if k in cap:
                base[k] = cap[k]
    return base


def save(fig, stem):
    fig.savefig(os.path.join(OUT, f"{stem}.png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(OUT, f"{stem}.svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {OUT}/{stem}.png (+ .svg)")


# 1. Architecture
def fig1_architecture():
    fig, ax = plt.subplots(figsize=(11.5, 3.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 32)
    ax.axis("off")

    ax.text(0.5, 29.8, "KAIROS separates sensing, privacy, AI coordination, and deterministic safety into four layers",
            fontsize=11.3, fontweight="bold", color=NAVY)

    blocks = [
        ("1. SEE", "Existing CCTV", "Extracts vehicle counts,\nqueues & occupancy.\nNo road digging.", GREY),
        ("2. PROTECT", "Local Cabinet", "Raw video discarded\nin RAM by default.\n37.4 kbps raw payload.", NAVY),
        ("3. DECIDE", "Physics + Graph AI", "Traffic-theory prior\n+ 0.5x GATv2-GRU.\n3.56 ms CPU policy.", TEAL),
        ("4. GUARD", "Safety Shield", "Rule-based clearances,\nspillback & emergency\nvetoes + Watchdog.", AMBER),
    ]
    xs = [1.0, 26.0, 51.0, 76.0]
    for i, (verb, sub, desc, col) in enumerate(blocks):
        x = xs[i]
        card = FancyBboxPatch((x, 2.5), 21.5, 22.5, boxstyle="round,pad=0.3,rounding_size=1.2",
                              facecolor=LIGHT, edgecolor=col, lw=2.0)
        ax.add_patch(card)
        hdr = FancyBboxPatch((x, 19.2), 21.5, 5.8, boxstyle="round,pad=0.3,rounding_size=1.0",
                             facecolor=col, edgecolor=col, lw=1.0)
        ax.add_patch(hdr)
        ax.text(x + 10.75, 22.1, verb, ha="center", va="center", fontsize=11.5, fontweight="bold", color="white")
        ax.text(x + 10.75, 16.0, sub, ha="center", va="center", fontsize=10, fontweight="bold", color=NAVY)
        ax.text(x + 10.75, 8.8, desc, ha="center", va="center", fontsize=8.8, color=SLATE, linespacing=1.35)
        if i < 3:
            ax.annotate("", xy=(xs[i + 1] - 0.5, 13.5), xytext=(x + 22.0, 13.5),
                        arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=2.0, mutation_scale=15))
    save(fig, "fig1_architecture")


# 2. Brain Schematic + 3-Tier Traffic-Light Watchdog (Fixed text wrapping inside tier boxes)
def fig2_brain_watchdog():
    fig, ax = plt.subplots(figsize=(11.8, 4.1))
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 38)
    ax.axis("off")

    ax.text(0.5, 35.6, "Traffic-theory prior anchors the policy; a three-tier watchdog handles software and sensor faults",
            fontsize=11.2, fontweight="bold", color=NAVY)

    b1 = FancyBboxPatch((1.0, 21.5), 23.5, 9.5, boxstyle="round,pad=0.3,rounding_size=1.0", facecolor=LIGHT, edgecolor=NAVY, lw=1.6)
    b2 = FancyBboxPatch((1.0, 7.5), 23.5, 9.5, boxstyle="round,pad=0.3,rounding_size=1.0", facecolor=TEAL_BG, edgecolor=TEAL, lw=1.6)
    b3 = FancyBboxPatch((30.5, 14.5), 21.0, 9.5, boxstyle="round,pad=0.3,rounding_size=1.0", facecolor=NAVY, edgecolor=NAVY, lw=1.6)
    for b in (b1, b2, b3):
        ax.add_patch(b)

    ax.text(12.75, 27.6, "Physics Prior (Anchor)", ha="center", fontsize=9.6, fontweight="bold", color=NAVY)
    ax.text(12.75, 24.0, "Queue pressure + capacity\n+ wait urgency", ha="center", fontsize=8.2, color=SLATE)
    ax.text(12.75, 13.6, "0.5 x Graph Residual", ha="center", fontsize=9.6, fontweight="bold", color=TEAL)
    ax.text(12.75, 10.0, "GATv2 neighbor message\n+ GRU memory", ha="center", fontsize=8.2, color=SLATE)
    ax.text(41.0, 20.5, "Safety Shield", ha="center", fontsize=10.3, fontweight="bold", color="white")
    ax.text(41.0, 16.8, "Clearance, spillback,\nwrong-side & emergency", ha="center", fontsize=8.0, color="#E2E8F0")

    ax.annotate("", xy=(30.2, 20.2), xytext=(25.0, 26.0), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.8))
    ax.annotate("", xy=(30.2, 18.2), xytext=(25.0, 12.2), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.8))
    ax.text(27.0, 19.2, "+", fontsize=13, fontweight="bold", color=NAVY, ha="center")

    tiers = [
        ("TIER 1: HYBRID_AI", "Normal GATv2 + GRU (alpha = 0.5)\nwithin CPU latency budget.", TEAL, TEAL_BG, 24.5),
        ("TIER 2: FALLBACK_PRIOR", "On NaN/Inf, bad edges, or latency\noverrun. Resets GRU hidden state.", AMBER, AMBER_BG, 14.0),
        ("TIER 3: SAFE_HOLD (-1)", "On stale/future timestamp or invalid\nmask. Resets GRU hidden state.", RED, RED_BG, 3.5),
    ]
    for title, desc, col, bg, y in tiers:
        box = FancyBboxPatch((56.5, y), 46.0, 8.2, boxstyle="round,pad=0.3,rounding_size=1.0", facecolor=bg, edgecolor=col, lw=1.8)
        ax.add_patch(box)
        ax.scatter([59.5], [y + 4.1], s=135, color=col, zorder=5)
        ax.text(62.5, y + 6.0, title, fontsize=9.2, fontweight="bold", color=NAVY, va="center")
        ax.text(62.5, y + 2.5, desc, fontsize=7.9, color=SLATE, va="center", linespacing=1.25)

    ax.annotate("", xy=(56.0, 19.2), xytext=(52.0, 19.2), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.8))
    ax.text(26.5, 2.0, "Logit(i, p) = 2.0 * Prior(i, p) + 0.5 * 1.15 * tanh(f_theta(...))",
            ha="center", fontsize=8.1, style="italic", color=SLATE)
    save(fig, "fig2_brain_watchdog")


# 3. Consistency Dot-Plot (Fixed -15.3% vs header collision)
def fig3_consistency_dotplot():
    cities = [
        ("Delhi CP\u2020\n(Radial Ring)", "delhi_cp_s5.json"),
        ("Hyderabad Abids\n(Held-Out Core)", "hyderabad_abids_s5.json"),
        ("Chennai OMR\n(Held-Out Corridor)", "chennai_omr_s5.json"),
        ("Bengaluru MG Rd\u2020\n(Linear Arterial)", "bengaluru_mg_road_s5.json"),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    y_pos = np.arange(len(cities))[::-1]

    ax.axvline(0.0, color=GREY, lw=2.0, ls="--", zorder=2)
    ax.axvspan(-32, 0, color=TEAL_BG, alpha=0.45, zorder=0)
    ax.text(-1.2, 3.62, "Better than Fixed-Time  <--", ha="right", fontsize=8.5, fontweight="bold", color=TEAL)
    ax.text(1.2, 3.62, "-->  Worse than Fixed-Time", ha="left", fontsize=8.5, fontweight="bold", color=SLATE)

    styles = [
        ("kairos_v4", "KAIROS (alpha=0.5)", TEAL, "o", 150, 6),
        ("prior_only", "Prior-Only (alpha=0)", BLUE, "^", 95, 5),
        ("actuated", "Actuated (Loop)", AMBER, "D", 85, 4),
        ("maxpressure", "MaxPressure", GREY, "s", 75, 3),
    ]

    for yi, (lbl, fname) in zip(y_pos, cities):
        s = load_s5(fname)
        f_tl = s["fixed"]["timeloss_s"]["mean"]
        ax.axhline(yi, color="#E2E8F0", lw=1.0, zorder=1)
        for m, name, col, mk, sz, z in styles:
            val = (s[m]["timeloss_s"]["mean"] - f_tl) / f_tl * 100.0
            ax.scatter(val, yi, color=col, marker=mk, s=sz, edgecolor="white" if m != "kairos_v4" else NAVY, lw=1.2, zorder=z,
                       label=name if yi == 3 else None)
            if m == "kairos_v4":
                ax.text(val, yi + 0.19, f"{val:+.1f}%", ha="center", va="bottom", fontsize=8.9, fontweight="bold", color=TEAL)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([c[0] for c in cities], fontsize=9.5, fontweight="bold")
    ax.set_xlim(-30, 44)
    ax.set_ylim(-0.55, 3.92)
    ax.set_xlabel("Mean TimeLoss Change vs. Fixed-Time (%)  [Negative = Faster]", fontsize=9.5, fontweight="bold")
    ax.set_title("KAIROS cuts delay 11.3% to 22.9% vs. Fixed-Time (p < 0.02 across all 4 cities) and is the only controller consistently below zero",
                 fontsize=10.6, fontweight="bold", pad=12, loc="left")
    ax.grid(axis="x")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=8.4)
    save(fig, "fig3_consistency_dotplot")


# 4. Ambulance Dumbbell (Removed "(Hero)", moved legend cleanly below chart)
def fig4_ambulance_dumbbell():
    cities = [
        ("Hyderabad Abids*", "hyderabad_abids_s5.json"),
        ("Chennai OMR*", "chennai_omr_s5.json"),
        ("Delhi CP\u2020*", "delhi_cp_s5.json"),
        ("Bengaluru MG Rd\u2020*", "bengaluru_mg_road_s5.json"),
    ]
    fig, ax = plt.subplots(figsize=(10.2, 4.1))
    y_pos = np.arange(len(cities))[::-1]

    for yi, (lbl, fname) in zip(y_pos, cities):
        s = load_s5(fname)
        f_amb = s["fixed"]["amb_s"]["mean"]
        k_amb = s["kairos_v4"]["amb_s"]["mean"]
        pct = (k_amb - f_amb) / f_amb * 100.0

        ax.annotate("", xy=(k_amb + 10, yi), xytext=(f_amb - 10, yi),
                    arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=2.6, mutation_scale=14))
        ax.scatter(f_amb, yi, s=110, color=GREY, edgecolor="white", lw=1.0, zorder=5, label="Fixed-Time" if yi == 3 else None)
        ax.scatter(k_amb, yi, s=145, color=TEAL, edgecolor=NAVY, lw=1.3, zorder=6, label="KAIROS (Shield + AI)" if yi == 3 else None)
        ax.text(f_amb + 10, yi, f"{f_amb:.0f}s", va="center", ha="left", fontsize=8.8, color=SLATE, fontweight="bold")
        ax.text(k_amb - 10, yi, f"{k_amb:.0f}s", va="center", ha="right", fontsize=9.2, color=TEAL, fontweight="bold")
        ax.text((f_amb + k_amb) * 0.5, yi + 0.18, f"{pct:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([c[0] for c in cities], fontsize=9.5, fontweight="bold")
    ax.set_xlim(20, 650)
    ax.set_ylim(-0.55, 3.65)
    ax.set_xlabel("Mean Ambulance Transit Time (s)  [*Includes right-censored trips at 1,200 s]", fontsize=9.2, fontweight="bold")
    ax.set_title("Emergency-aware control cuts ambulance transit 15.3% to 81.0% across all four cities",
                 fontsize=10.6, fontweight="bold", pad=12, loc="left")
    ax.grid(axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=True, facecolor="white", edgecolor=BORDER, fontsize=8.6)
    save(fig, "fig4_ambulance_dumbbell")


# 5. Bengaluru Chaos: Shield OFF vs ON (Title strictly scoped to Bengaluru chaos)
def fig5_chaos_shield():
    bc = load_s5("bengaluru_mg_road_chaos_s5.json")
    bns = load_s5("bengaluru_mg_road_chaos_noshield_s5.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.3, 1.0]})

    cats = ["Mean TimeLoss (s)", "Ambulance Transit (s)"]
    off_v = [bns["kairos_v4"]["timeloss_s"]["mean"], bns["kairos_v4"]["amb_s"]["mean"]]
    on_v  = [bc["kairos_v4"]["timeloss_s"]["mean"],  bc["kairos_v4"]["amb_s"]["mean"]]
    x = np.arange(2)
    w = 0.32
    ax1.bar(x - w/2, off_v, w, color=AMBER, label="KAIROS (Shield OFF)")
    ax1.bar(x + w/2, on_v,  w, color=TEAL, edgecolor=NAVY, lw=1.2, label="KAIROS (Shield ON)")
    for i, (ov, nv) in enumerate(zip(off_v, on_v)):
        pct = (nv - ov) / ov * 100.0
        ax1.text(x[i] - w/2, ov + 12, f"{ov:.0f}s", ha="center", fontsize=8.8, color=SLATE, fontweight="bold")
        ax1.text(x[i] + w/2, nv + 12, f"{nv:.0f}s\n({pct:.1f}%)", ha="center", fontsize=8.8, color=TEAL, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.2, fontweight="bold")
    ax1.set_ylim(0, 760)
    ax1.set_ylabel("Seconds [Lower = Better]", fontweight="bold")
    ax1.set_title("Bengaluru Chaos: Delay & Emergency Gain", fontsize=10.2, fontweight="bold", loc="left")
    ax1.grid(axis="y")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=8.3)

    ws_vals = [bns["kairos_v4"]["ws_conflicts"]["mean"], bc["kairos_v4"]["ws_conflicts"]["mean"]]
    ax2.bar([0, 1], ws_vals, width=0.45, color=[AMBER, TEAL], edgecolor=NAVY, lw=1.1)
    ax2.text(0, ws_vals[0] + 1.0, f"{ws_vals[0]:.1f}\njunc-s", ha="center", fontsize=9.2, fontweight="bold", color=NAVY)
    ax2.text(1, 1.5, "0.0\njunc-s", ha="center", fontsize=10.0, fontweight="bold", color=TEAL,
             bbox=dict(boxstyle="round,pad=0.25", facecolor=TEAL_BG, edgecolor=TEAL))
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Shield OFF", "Shield ON"], fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 32)
    ax2.set_ylabel("Wrong-Side Exposure (junction-s)", fontweight="bold")
    ax2.set_title("Bengaluru Wrong-Side Exposure", fontsize=10.2, fontweight="bold", loc="left")
    ax2.grid(axis="y")

    fig.suptitle("Safety Shield cuts delay, ambulance transit, and wrong-side exposure in Bengaluru chaos (5 seeds; Delhi in Appendix B)",
                 fontsize=10.3, fontweight="bold", color=NAVY, y=1.02)
    plt.tight_layout()
    save(fig, "fig5_chaos_shield")


# 6. Compact Noise Curve (Legend moved cleanly below chart)
def fig6_noise_curve():
    c0  = load_s5("delhi_cp_s5.json")
    n15 = load_s5("delhi_cp_noise15_drop10_s5.json")
    n30 = load_s5("delhi_cp_noise30_drop20_s5.json")

    fig, ax = plt.subplots(figsize=(9.5, 3.5))
    xs = np.arange(3)
    k_m = np.array([c0["kairos_v4"]["timeloss_s"]["mean"], n15["kairos_v4"]["timeloss_s"]["mean"], n30["kairos_v4"]["timeloss_s"]["mean"]])
    k_s = np.array([c0["kairos_v4"]["timeloss_s"]["std"],  n15["kairos_v4"]["timeloss_s"]["std"],  n30["kairos_v4"]["timeloss_s"]["std"]])
    f_c = c0["fixed"]["timeloss_s"]["mean"]
    a_c = c0["actuated"]["timeloss_s"]["mean"]

    ax.axhline(a_c, color=AMBER, ls="-.", lw=1.8, label=f"Clean Actuated ({a_c:.1f}s)")
    ax.axhline(f_c, color=GREY,  ls=":",  lw=2.0, label=f"Fixed-Time (sensor-free, {f_c:.1f}s)")
    ax.fill_between(xs, k_m - k_s, k_m + k_s, color=TEAL, alpha=0.16)
    ax.plot(xs, k_m, marker="o", ms=8, lw=2.6, color=TEAL, markeredgecolor=NAVY, label="KAIROS (+/- 1 SD)")
    for xi, kv in zip(xs, k_m):
        ax.text(xi, kv - 18, f"{kv:.1f}s", ha="center", va="top", fontsize=9.0, fontweight="bold", color=TEAL)

    ax.set_xticks(xs)
    ax.set_xticklabels(["Clean (0% / 0%)", "Moderate (15% Noise / 10% Drop)", "Severe (30% Noise / 20% Drop)"], fontsize=9.0, fontweight="bold")
    ax.set_ylim(250, 525)
    ax.set_ylabel("Delhi CP Mean TimeLoss (s)", fontweight="bold")
    ax.set_title("Even at 30% synthetic noise and 20% lane drops, KAIROS beats Fixed-Time by 8.7%",
                 fontsize=10.5, fontweight="bold", loc="left", pad=10)
    ax.grid(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=True, facecolor="white", edgecolor=BORDER, fontsize=8.3)
    save(fig, "fig6_noise_curve")


# 7. Cost Range Bars (Fixed Matplotlib $ math-mode bug using "USD ")
def fig7_cost_tco():
    fig, ax = plt.subplots(figsize=(10.2, 3.6))
    labels = [
        "Conventional Loop\nAdaptive System",
        "KAIROS + New\nPole Cameras",
        "KAIROS Retrofit\n(Existing CCTV)",
    ]
    mins = [23.5, 2.65, 1.40]
    maxs = [54.5, 5.20, 3.10]
    cols = [RED, BLUE, TEAL]
    ys = np.arange(3)[::-1]

    for yi, lo, hi, col in zip(ys, mins, maxs, cols):
        ax.barh(yi, hi, height=0.42, color=col, alpha=0.18, edgecolor=col, lw=1.0)
        ax.barh(yi, hi - lo, left=lo, height=0.42, color=col, alpha=0.92, edgecolor=NAVY, lw=1.0)
        lbl = f"USD {lo:.1f}k - {hi:.1f}k+" if hi > 40 else f"USD {lo:.2f}k - {hi:.2f}k"
        ax.text(hi + 1.2, yi, lbl, va="center", ha="left", fontsize=9.1, fontweight="bold", color=col)

    ax.text(27.0, 0.22,
            "1 conventional loop junction's upfront budget (USD 15k+)\nretrofits 11+ junctions using existing CCTV (USD 1.35k max).",
            fontsize=8.6, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.45", facecolor=TEAL_BG, edgecolor=TEAL, lw=1.2))

    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, 72)
    ax.set_xlabel("Estimated 5-Year TCO per Junction (USD Thousands, Team Planning Estimates)", fontsize=9.2, fontweight="bold")
    ax.set_title("Estimated 5-year TCO is ~94.0-94.3% lower for CCTV retrofit and ~88.7-90.5% lower with new cameras",
                 fontsize=10.2, fontweight="bold", loc="left", pad=10)
    ax.grid(axis="x")
    save(fig, "fig7_cost_tco")


# 8. Rollout Timeline
def fig8_rollout_timeline():
    fig, ax = plt.subplots(figsize=(11.2, 3.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 28)
    ax.axis("off")

    ax.text(0.5, 25.5, "Gated three-phase rollout earns municipal trust before live signal actuation",
            fontsize=11.0, fontweight="bold", color=NAVY)

    phases = [
        ("PHASE 1: SHADOW MODE", "Weeks 1 - 4 (Current Prototype)", "actuate_relays = False.\nLogs JSONL decisions silently.\nGate: >=99.5% uptime, p99 <50 ms,\ncounts within 15-20%.", AMBER, AMBER_BG, 1.5),
        ("PHASE 2: HIL & ASSIST", "Months 2 - 3 (Cabinet Trials)", "Test-bench NC bypass relay\nverification. Live assist only\nfor emergency & spillback\nvetoes.", BLUE, LIGHT, 35.5),
        ("PHASE 3: FULL ADAPTIVE", "Month 4+ (Corridor Rollout)", "Coordinated GATv2 + GRU\nunder 3-tier Watchdog with\ninstant manual police\noverride.", TEAL, TEAL_BG, 69.5),
    ]
    for title, time_s, body, col, bg, x in phases:
        box = FancyBboxPatch((x, 2.0), 29.0, 20.0, boxstyle="round,pad=0.3,rounding_size=1.2", facecolor=bg, edgecolor=col, lw=1.8)
        ax.add_patch(box)
        ax.text(x + 14.5, 19.3, title, ha="center", fontsize=9.6, fontweight="bold", color=NAVY)
        ax.text(x + 14.5, 16.3, time_s, ha="center", fontsize=8.3, fontweight="bold", color=col)
        ax.text(x + 14.5, 8.8, body, ha="center", va="center", fontsize=8.2, color=SLATE, linespacing=1.35)

    ax.annotate("", xy=(35.0, 12.0), xytext=(31.0, 12.0), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=2.0, mutation_scale=15))
    ax.annotate("", xy=(69.0, 12.0), xytext=(65.0, 12.0), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=2.0, mutation_scale=15))
    save(fig, "fig8_rollout_timeline")


if __name__ == "__main__":
    fig1_architecture()
    fig2_brain_watchdog()
    fig3_consistency_dotplot()
    fig4_ambulance_dumbbell()
    fig5_chaos_shield()
    fig6_noise_curve()
    fig7_cost_tco()
    fig8_rollout_timeline()
    print("[DONE] All 8 fixed v2 figures generated!")
