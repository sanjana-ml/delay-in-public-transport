"""
3_generate_aesthetic_dashboard.py
----------------------------------
Reads transport_data_processed.csv and generates offline_dashboard.html.
Uses only pandas, matplotlib, base64, and io.
Zero external dependencies — renders fully offline.
"""

import base64
import io
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator

# ── Input / output ────────────────────────────────────────────────────────────
INPUT_FILE  = "transport_data_processed.csv"
OUTPUT_FILE = "offline_dashboard.html"

# ── Cause label normalization (match exactly what 2_process_logic.py writes) ─
CAUSE_DWELL       = "Excessive Stop Dwell Time"
CAUSE_TURNAROUND  = "Vehicle Turnaround Delay"
CAUSE_CONGESTION  = "Route Congestion Pattern"
CAUSE_TIMETABLE   = "Unrealistic Timetable"
CAUSE_ON_TIME     = "On Time"

DELAY_CAUSES = [CAUSE_DWELL, CAUSE_TURNAROUND, CAUSE_CONGESTION, CAUSE_TIMETABLE]

# ── Neon accent colors — one per cause, consistent everywhere ─────────────────
CAUSE_COLORS = {
    CAUSE_DWELL:      "#ff6b6b",   # coral red
    CAUSE_TURNAROUND: "#ffd93d",   # vivid amber
    CAUSE_CONGESTION: "#6bcbff",   # electric blue
    CAUSE_TIMETABLE:  "#a78bfa",   # violet
    CAUSE_ON_TIME:    "#4ade80",   # mint green
}

# Short display labels for badges
CAUSE_SHORT = {
    CAUSE_DWELL:      "Dwell",
    CAUSE_TURNAROUND: "Turnaround",
    CAUSE_CONGESTION: "Congestion",
    CAUSE_TIMETABLE:  "Timetable",
    CAUSE_ON_TIME:    "On Time",
}

BG_PAGE    = "#0f1117"
BG_CARD    = "#1a1d27"
BG_TH      = "#252836"
TEXT_MAIN  = "#e6e6e6"
TEXT_MUTED = "#8b8fa3"
BORDER_COL = "#2e3146"


# ══════════════════════════════════════════════════════════════════════════════
# Data preparation
# ══════════════════════════════════════════════════════════════════════════════

def load_data():
    df = pd.read_csv(INPUT_FILE)
    df["Actual_Arrival"]    = pd.to_datetime(df["Actual_Arrival"],    errors="coerce")
    df["Scheduled_Arrival"] = pd.to_datetime(df["Scheduled_Arrival"], errors="coerce")
    df["Delay_Minutes"] = (
        (df["Actual_Arrival"] - df["Scheduled_Arrival"])
        .dt.total_seconds().div(60).clip(lower=0).fillna(0)
    )
    return df


def compute_summary(df):
    total_delay = df["Delay_Minutes"].sum()
    delayed = df[df["Attributed_Cause"] != CAUSE_ON_TIME]
    most_common = delayed["Attributed_Cause"].value_counts()
    top_cause  = most_common.index[0]   if len(most_common) else "N/A"
    top_count  = int(most_common.iloc[0]) if len(most_common) else 0
    total_rows = len(df)
    on_time_pct = round(len(df[df["Attributed_Cause"] == CAUSE_ON_TIME]) / total_rows * 100, 1)
    return {
        "total_delay":  round(total_delay, 1),
        "top_cause":    top_cause,
        "top_count":    top_count,
        "total_rows":   total_rows,
        "on_time_pct":  on_time_pct,
    }


def pivot_by(df, group_col):
    all_causes = DELAY_CAUSES + [CAUSE_ON_TIME]
    pivot = df.groupby([group_col, "Attributed_Cause"]).size().unstack(fill_value=0)
    for c in all_causes:
        if c not in pivot.columns:
            pivot[c] = 0
    pivot = pivot[all_causes]
    pivot["Total"] = pivot.sum(axis=1)
    return pivot.reset_index()


# ══════════════════════════════════════════════════════════════════════════════
# Chart generation
# ══════════════════════════════════════════════════════════════════════════════

CHART_BG   = "#0f1117"
CHART_GRID = "#1e2133"
FONT_COLOR = "#c8cad8"

def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return b64


def chart_cause_counts(df):
    """Bar chart: count of each delay cause."""
    causes = DELAY_CAUSES + [CAUSE_ON_TIME]
    counts = [len(df[df["Attributed_Cause"] == c]) for c in causes]
    colors = [CAUSE_COLORS[c] for c in causes]
    labels = [CAUSE_SHORT[c] for c in causes]

    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor(CHART_BG)
    ax.set_facecolor(CHART_BG)

    bars = ax.bar(labels, counts, color=colors, width=0.55,
                  edgecolor="none", zorder=3)

    # Value labels on top of each bar
    for bar, val in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                str(val), ha="center", va="bottom",
                color=FONT_COLOR, fontsize=9, fontweight="bold")

    ax.set_title("Delay Cause Distribution", color=TEXT_MAIN,
                 fontsize=12, fontweight="bold", pad=14)
    ax.set_ylabel("Count", color=TEXT_MUTED, fontsize=9)
    ax.tick_params(colors=FONT_COLOR, labelsize=8.5)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(CHART_GRID)
    ax.spines["bottom"].set_color(CHART_GRID)
    ax.yaxis.grid(True, color=CHART_GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    fig.tight_layout()
    return fig_to_b64(fig)


def chart_route_stacked(df):
    """Stacked bar chart: delay causes by route."""
    pivot = pivot_by(df, "Route_ID")
    routes = pivot["Route_ID"].tolist()
    x = range(len(routes))

    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor(CHART_BG)
    ax.set_facecolor(CHART_BG)

    bottom = [0] * len(routes)
    for cause in DELAY_CAUSES + [CAUSE_ON_TIME]:
        vals = pivot[cause].tolist()
        ax.bar(x, vals, bottom=bottom, label=CAUSE_SHORT[cause],
               color=CAUSE_COLORS[cause], width=0.5, edgecolor="none", zorder=3)
        bottom = [b + v for b, v in zip(bottom, vals)]

    ax.set_xticks(list(x))
    ax.set_xticklabels(routes, color=FONT_COLOR, fontsize=8.5)
    ax.set_title("Delay Attribution by Route", color=TEXT_MAIN,
                 fontsize=12, fontweight="bold", pad=14)
    ax.set_ylabel("Trips", color=TEXT_MUTED, fontsize=9)
    ax.tick_params(colors=FONT_COLOR, labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(CHART_GRID)
    ax.spines["bottom"].set_color(CHART_GRID)
    ax.yaxis.grid(True, color=CHART_GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    legend = ax.legend(loc="upper right", framealpha=0.15,
                       labelcolor=FONT_COLOR, fontsize=8,
                       facecolor=BG_CARD, edgecolor=BORDER_COL)
    fig.tight_layout()
    return fig_to_b64(fig)


# ══════════════════════════════════════════════════════════════════════════════
# HTML building blocks
# ══════════════════════════════════════════════════════════════════════════════

def badge(cause):
    color = CAUSE_COLORS.get(cause, TEXT_MUTED)
    short = CAUSE_SHORT.get(cause, cause)
    return (
        '<span style="background:' + color + '22;color:' + color + ';'
        'border:1px solid ' + color + '55;border-radius:5px;'
        'padding:2px 8px;font-size:11px;font-weight:600;white-space:nowrap;">'
        + short + '</span>'
    )


def cause_cell(cause):
    color = CAUSE_COLORS.get(cause, TEXT_MUTED)
    return (
        '<td style="color:' + color + ';font-weight:600;font-size:12px;'
        'white-space:nowrap;">' + badge(cause) + '</td>'
    )


def count_cell(val, cause=None):
    if cause and val > 0:
        color = CAUSE_COLORS.get(cause, TEXT_MAIN)
        return '<td style="text-align:center;color:' + color + ';font-weight:700;">' + str(val) + '</td>'
    return '<td style="text-align:center;color:' + TEXT_MUTED + ';">' + str(val) + '</td>'


def build_summary_cards(summary):
    def card(icon, label, value, color, sub=""):
        return (
            '<div style="flex:1;min-width:200px;background:' + BG_CARD + ';'
            'border-radius:12px;padding:24px 28px;'
            'box-shadow:0 4px 20px rgba(0,0,0,0.4);'
            'border-left:3px solid ' + color + ';">'
            '<div style="font-size:26px;margin-bottom:6px;">' + icon + '</div>'
            '<div style="font-size:28px;font-weight:700;color:' + color + ';margin-bottom:4px;">'
            + str(value) + '</div>'
            '<div style="font-size:13px;font-weight:600;color:' + TEXT_MAIN + ';margin-bottom:2px;">'
            + label + '</div>'
            '<div style="font-size:11px;color:' + TEXT_MUTED + ';">' + sub + '</div>'
            '</div>'
        )

    cause_color = CAUSE_COLORS.get(summary["top_cause"], TEXT_MAIN)
    cause_short = CAUSE_SHORT.get(summary["top_cause"], summary["top_cause"])

    cards = (
        card("⏱️", "Total Delay Minutes",
             "{:,.0f}".format(summary["total_delay"]),
             "#6bcbff", str(summary["total_rows"]) + " records analysed") +
        card("🚨", "Most Common Delay Cause",
             str(summary["top_count"]) + "×",
             cause_color, cause_short) +
        card("✅", "On-Time Rate",
             str(summary["on_time_pct"]) + "%",
             "#4ade80", "of all stop visits")
    )
    return (
        '<div style="display:flex;flex-wrap:wrap;gap:20px;margin-bottom:36px;">'
        + cards + '</div>'
    )


def build_cause_legend():
    items = ""
    for cause in DELAY_CAUSES + [CAUSE_ON_TIME]:
        color = CAUSE_COLORS[cause]
        items += (
            '<div style="display:flex;align-items:center;gap:8px;">'
            '<div style="width:12px;height:12px;border-radius:3px;'
            'background:' + color + ';flex-shrink:0;"></div>'
            '<span style="font-size:12px;color:' + TEXT_MAIN + ';">' + cause + '</span>'
            '</div>'
        )
    return (
        '<div style="display:flex;flex-wrap:wrap;gap:16px 28px;'
        'background:' + BG_CARD + ';border-radius:10px;padding:16px 20px;'
        'margin-bottom:28px;box-shadow:0 4px 20px rgba(0,0,0,0.4);">'
        + items + '</div>'
    )


def build_route_table(df):
    pivot = pivot_by(df, "Route_ID")
    causes_show = DELAY_CAUSES + [CAUSE_ON_TIME]

    th_style = ('style="padding:10px 14px;text-align:center;font-size:11px;'
                'font-weight:700;letter-spacing:0.05em;text-transform:uppercase;'
                'color:' + TEXT_MUTED + ';background:' + BG_TH + ';"')
    th_left   = ('style="padding:10px 14px;text-align:left;font-size:11px;'
                'font-weight:700;letter-spacing:0.05em;text-transform:uppercase;'
                'color:' + TEXT_MUTED + ';background:' + BG_TH + ';"')

    headers = '<tr><th ' + th_left + '>Route</th>'
    for c in causes_show:
        col = CAUSE_COLORS.get(c, TEXT_MUTED)
        headers += '<th style="padding:10px 14px;text-align:center;font-size:11px;font-weight:700;letter-spacing:0.05em;text-transform:uppercase;color:' + col + ';background:' + BG_TH + ';">' + CAUSE_SHORT[c] + '</th>'
    headers += '<th ' + th_style + '>Total</th></tr>'

    rows_html = ""
    for _, row in pivot.iterrows():
        td_route = ('<td style="padding:10px 14px;font-weight:600;'
                    'color:' + TEXT_MAIN + ';font-size:13px;">'
                    + str(row["Route_ID"]) + '</td>')
        cells = td_route
        for c in causes_show:
            val = int(row[c])
            cells += count_cell(val, c)
        cells += ('<td style="text-align:center;font-weight:700;'
                  'color:' + TEXT_MAIN + ';">' + str(int(row["Total"])) + '</td>')
        rows_html += (
            '<tr style="border-bottom:1px solid ' + BORDER_COL + ';'
            'transition:background 0.15s;" '
            'onmouseover="this.style.background=\'rgba(255,255,255,0.03)\'" '
            'onmouseout="this.style.background=\'transparent\'">'
            + cells + '</tr>'
        )

    return (
        '<div style="background:' + BG_CARD + ';border-radius:12px;'
        'box-shadow:0 4px 20px rgba(0,0,0,0.4);overflow:hidden;margin-bottom:36px;">'
        '<div style="padding:20px 24px 0;font-size:15px;font-weight:700;'
        'color:' + TEXT_MAIN + ';">Route-Wise Delay Attribution</div>'
        '<div style="overflow-x:auto;padding:12px 0 0;">'
        '<table style="width:100%;border-collapse:collapse;">'
        + headers + rows_html +
        '</table></div></div>'
    )


def build_stop_table(df):
    pivot = pivot_by(df, "Stop_ID")
    causes_show = DELAY_CAUSES + [CAUSE_ON_TIME]

    th_style = ('style="padding:10px 14px;text-align:center;font-size:11px;'
                'font-weight:700;letter-spacing:0.05em;text-transform:uppercase;'
                'color:' + TEXT_MUTED + ';background:' + BG_TH + ';"')
    th_left   = ('style="padding:10px 14px;text-align:left;font-size:11px;'
                'font-weight:700;letter-spacing:0.05em;text-transform:uppercase;'
                'color:' + TEXT_MUTED + ';background:' + BG_TH + ';"')

    headers = '<tr><th ' + th_left + '>Stop</th>'
    for c in causes_show:
        col = CAUSE_COLORS.get(c, TEXT_MUTED)
        headers += '<th style="padding:10px 14px;text-align:center;font-size:11px;font-weight:700;letter-spacing:0.05em;text-transform:uppercase;color:' + col + ';background:' + BG_TH + ';">' + CAUSE_SHORT[c] + '</th>'
    headers += '<th ' + th_style + '>Total</th></tr>'

    rows_html = ""
    for _, row in pivot.iterrows():
        td_stop = ('<td style="padding:10px 14px;font-weight:600;'
                   'color:' + TEXT_MAIN + ';font-size:13px;">'
                   + str(row["Stop_ID"]) + '</td>')
        cells = td_stop
        for c in causes_show:
            val = int(row[c])
            cells += count_cell(val, c)
        cells += ('<td style="text-align:center;font-weight:700;'
                  'color:' + TEXT_MAIN + ';">' + str(int(row["Total"])) + '</td>')
        rows_html += (
            '<tr style="border-bottom:1px solid ' + BORDER_COL + ';'
            'transition:background 0.15s;" '
            'onmouseover="this.style.background=\'rgba(255,255,255,0.03)\'" '
            'onmouseout="this.style.background=\'transparent\'">'
            + cells + '</tr>'
        )

    return (
        '<div style="background:' + BG_CARD + ';border-radius:12px;'
        'box-shadow:0 4px 20px rgba(0,0,0,0.4);overflow:hidden;margin-bottom:36px;">'
        '<div style="padding:20px 24px 0;font-size:15px;font-weight:700;'
        'color:' + TEXT_MAIN + ';">Stop-Wise Delay Attribution</div>'
        '<div style="overflow-x:auto;padding:12px 0 0;">'
        '<table style="width:100%;border-collapse:collapse;">'
        + headers + rows_html +
        '</table></div></div>'
    )


def build_charts_section(b64_cause, b64_route):
    def chart_card(b64, title):
        return (
            '<div style="flex:1;min-width:340px;background:' + BG_CARD + ';'
            'border-radius:12px;padding:20px;'
            'box-shadow:0 4px 20px rgba(0,0,0,0.4);">'
            '<div style="font-size:14px;font-weight:700;color:' + TEXT_MAIN + ';'
            'margin-bottom:14px;">' + title + '</div>'
            '<img src="data:image/png;base64,' + b64 + '" '
            'style="width:100%;border-radius:8px;" />'
            '</div>'
        )
    return (
        '<div style="display:flex;flex-wrap:wrap;gap:20px;margin-bottom:36px;">'
        + chart_card(b64_cause, "Cause Distribution")
        + chart_card(b64_route, "Attribution by Route")
        + '</div>'
    )


# ══════════════════════════════════════════════════════════════════════════════
# Full HTML assembly
# ══════════════════════════════════════════════════════════════════════════════

def build_html(df, summary, b64_cause, b64_route):
    from datetime import datetime
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    body = (
        build_summary_cards(summary) +
        build_cause_legend() +
        build_charts_section(b64_cause, b64_route) +
        build_route_table(df) +
        build_stop_table(df)
    )

    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Transport Delay Attribution Dashboard</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: """ + BG_PAGE + """;
    color: """ + TEXT_MAIN + """;
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    min-height: 100vh;
    padding: 0;
  }
  ::-webkit-scrollbar { width: 6px; height: 6px; }
  ::-webkit-scrollbar-track { background: """ + BG_PAGE + """; }
  ::-webkit-scrollbar-thumb { background: #2e3146; border-radius: 3px; }
  table { font-size: 13px; }
  td { padding: 10px 14px; vertical-align: middle; }
</style>
</head>
<body>

<!-- Top nav bar -->
<div style="background:""" + BG_CARD + """;border-bottom:1px solid """ + BORDER_COL + """;
  padding:14px 40px;display:flex;align-items:center;justify-content:space-between;
  position:sticky;top:0;z-index:100;backdrop-filter:blur(8px);">
  <div style="display:flex;align-items:center;gap:12px;">
    <div style="width:8px;height:8px;border-radius:50%;background:#4ade80;
      box-shadow:0 0 8px #4ade80;"></div>
    <span style="font-size:14px;font-weight:700;letter-spacing:0.04em;
      color:""" + TEXT_MAIN + """;">TRANSIT ANALYTICS</span>
  </div>
  <span style="font-size:11px;color:""" + TEXT_MUTED + """;">Generated """ + generated_at + """</span>
</div>

<!-- Main content -->
<div style="max-width:1200px;margin:0 auto;padding:36px 40px 60px;">

  <!-- Header -->
  <div style="margin-bottom:36px;">
    <h1 style="font-size:28px;font-weight:800;color:""" + TEXT_MAIN + """;
      letter-spacing:-0.02em;line-height:1.2;margin-bottom:8px;">
      Public Transport Delay<br/>
      <span style="background:linear-gradient(90deg,#6bcbff,#a78bfa);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
        Attribution Dashboard
      </span>
    </h1>
    <p style="color:""" + TEXT_MUTED + """;font-size:13px;">
      Rule-based classification of delay causes across routes and stops
    </p>
  </div>

  """ + body + """

</div>
</body>
</html>"""


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("[INFO] Reading " + INPUT_FILE + " ...")
    df = load_data()
    summary = compute_summary(df)

    print("[INFO] Generating charts ...")
    b64_cause = chart_cause_counts(df)
    b64_route = chart_route_stacked(df)

    print("[INFO] Building HTML ...")
    html = build_html(df, summary, b64_cause, b64_route)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(html)

    print("Dashboard successfully written to: " + OUTPUT_FILE)
    print("  Records     : " + str(summary["total_rows"]))
    print("  Total delay : " + str(summary["total_delay"]) + " min")
    print("  Top cause   : " + summary["top_cause"] + " (" + str(summary["top_count"]) + "x)")


if __name__ == "__main__":
    main()