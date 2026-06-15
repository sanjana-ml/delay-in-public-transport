"""
2_process_logic.py
------------------
Deterministic, rule-based delay classification engine for transit data.
Uses only pandas. No machine learning. No iterrows().
Every rule block explains the transit logic behind it.

Rule priority (first match wins):
  1. Vehicle Turnaround Delay
  2. Excessive Stop Dwell Time
  3. Unrealistic Timetable
  4. Route Congestion Pattern
  5. On Time
  6. Data Quality Issue   (applied first as a gate, but listed last in spec)
"""

import sys
import pandas as pd

# ── File paths ────────────────────────────────────────────────────────────────
INPUT_FILE  = "transport_data.csv"
OUTPUT_FILE = "transport_data_processed.csv"

# ── Label constants ───────────────────────────────────────────────────────────
LBL_TURNAROUND  = "Vehicle Turnaround Delay"
LBL_DWELL       = "Excessive Stop Dwell Time"
LBL_TIMETABLE   = "Unrealistic Timetable"
LBL_CONGESTION  = "Route Congestion Pattern"
LBL_ON_TIME     = "On Time"
LBL_DATA_QUAL   = "Data Quality Issue"

# ── Thresholds (all in one place for easy tuning) ────────────────────────────
TURNAROUND_DEP_DELAY_MIN  = 5.0    # minutes late departing stop 1 → turnaround
EXCESS_DWELL_MIN          = 3.0    # minutes extra dwell vs scheduled → excessive dwell
MAX_URBAN_SPEED_KMH       = 65.0   # km/h — physically impossible for a city bus
CONGESTION_ARR_DELAY_MIN  = 10.0   # minutes late arriving (in-transit) → congestion

# ── Required columns ──────────────────────────────────────────────────────────
REQUIRED_COLUMNS = [
    "Route_ID", "Trip_ID", "Stop_ID", "Stop_Sequence",
    "Distance_to_Next_Stop_km",
    "Scheduled_Arrival", "Actual_Arrival",
    "Scheduled_Departure", "Actual_Departure",
]

DATETIME_COLUMNS = [
    "Scheduled_Arrival", "Actual_Arrival",
    "Scheduled_Departure", "Actual_Departure",
]


# ══════════════════════════════════════════════════════════════════════════════
# Step 1 — Load and validate
# ══════════════════════════════════════════════════════════════════════════════

def load_and_validate(path):
    """Load the CSV, enforce schema, parse datetimes."""

    try:
        df = pd.read_csv(path, encoding="utf-8")
    except FileNotFoundError:
        print("ERROR: '{}' not found.".format(path))
        print("       Run 1_generate_data.py first to create the input file.")
        sys.exit(1)
    except Exception as exc:
        print("ERROR: Could not read '{}': {}".format(path, exc))
        sys.exit(1)

    print("[INFO] Loaded '{}' — {:,} rows, {} columns.".format(
        path, len(df), len(df.columns)))

    # -- Schema validation: list every missing column before exiting
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        print("\nERROR: Schema validation failed. Missing columns:")
        for col in missing:
            print("         - {}".format(col))
        print("\n       Check that the file was produced by 1_generate_data.py.")
        sys.exit(1)

    # -- Parse all datetime columns; invalid strings become NaT
    for col in DATETIME_COLUMNS:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    print("[INFO] Schema validation passed. Datetime columns parsed.")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Step 2 — Derive intermediate metrics (vectorised, no iterrows)
# ══════════════════════════════════════════════════════════════════════════════

def derive_metrics(df):
    """
    Pre-compute all duration and delay metrics needed by the rules.
    Everything is derived in seconds then converted, to avoid unit confusion.
    """

    # -- Arrival delay: how many minutes late did the bus arrive?
    #    Transit rationale: positive = bus is late; we keep the raw signed value
    #    so rules can apply their own thresholds cleanly.
    df["_arr_delay_min"] = (
        (df["Actual_Arrival"] - df["Scheduled_Arrival"])
        .dt.total_seconds() / 60.0
    )

    # -- Departure delay: how many minutes late did the bus depart this stop?
    #    Used for Rule 1 (turnaround) — only meaningful at Stop_Sequence == 1.
    df["_dep_delay_min"] = (
        (df["Actual_Departure"] - df["Scheduled_Departure"])
        .dt.total_seconds() / 60.0
    )

    # -- Actual dwell time at this stop in seconds.
    #    Negative values indicate a data integrity problem (caught by DQ gate).
    df["_actual_dwell_sec"] = (
        (df["Actual_Departure"] - df["Actual_Arrival"])
        .dt.total_seconds()
    )

    # -- Scheduled dwell time at this stop in seconds.
    df["_sched_dwell_sec"] = (
        (df["Scheduled_Departure"] - df["Scheduled_Arrival"])
        .dt.total_seconds()
    )

    # -- Excess dwell in minutes: actual minus scheduled.
    #    Transit rationale: a positive value means the bus burned unplanned time
    #    at the stop — wheelchair ramp, fare dispute, passenger crowding, etc.
    df["_excess_dwell_min"] = (
        (df["_actual_dwell_sec"] - df["_sched_dwell_sec"]) / 60.0
    )

    # -- Next stop's Scheduled_Arrival, grouped within each Trip_ID.
    #    groupby + shift(-1) ensures the last stop of trip N does not "borrow"
    #    the first stop of trip N+1 as its lookahead row.
    df["_next_sched_arr"] = (
        df.groupby("Trip_ID")["Scheduled_Arrival"]
        .shift(-1)
    )

    # -- Scheduled travel time for the next segment, in fractional hours.
    #    (next stop scheduled arrival) minus (this stop scheduled departure).
    df["_sched_travel_hr"] = (
        (df["_next_sched_arr"] - df["Scheduled_Departure"])
        .dt.total_seconds() / 3600.0
    )

    # -- Implied speed for the upcoming segment in km/h.
    #    Only computed where a valid next stop exists and the segment is non-zero.
    #    Transit rationale: urban buses average 15-30 km/h; anything above 65 km/h
    #    is a timetabling error, not achievable in practice.
    valid_segment = (
        (df["Distance_to_Next_Stop_km"] > 0) &     # skip last stop (distance = 0)
        (df["_sched_travel_hr"] > 0) &              # skip zero/negative time gaps
        (df["_next_sched_arr"].notna())             # skip trips with no next stop
    )
    df["_implied_speed_kmh"] = float("nan")
    df.loc[valid_segment, "_implied_speed_kmh"] = (
        df.loc[valid_segment, "Distance_to_Next_Stop_km"] /
        df.loc[valid_segment, "_sched_travel_hr"]
    )

    print("[INFO] Intermediate metrics derived.")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Step 3 — Build boolean masks for each rule (all independent)
# ══════════════════════════════════════════════════════════════════════════════

def build_masks(df):
    """
    Return a dict of boolean Series, one per classification label.
    Masks are evaluated independently; priority is enforced in apply_rules().
    """
    masks = {}

    # ── Data Quality gate ─────────────────────────────────────────────────────
    # Any NaT in a critical datetime field OR a negative distance means the row's
    # timestamps cannot be trusted — classification would produce misleading results.
    nat_in_datetime = (
        df["Scheduled_Arrival"].isna()   |
        df["Actual_Arrival"].isna()      |
        df["Scheduled_Departure"].isna() |
        df["Actual_Departure"].isna()
    )
    negative_distance = df["Distance_to_Next_Stop_km"] < 0
    masks[LBL_DATA_QUAL] = nat_in_datetime | negative_distance

    # ── Rule 1: Vehicle Turnaround Delay ─────────────────────────────────────
    # The bus departs its origin stop 5+ minutes late. This means the vehicle
    # was not available or ready when the timetable required it — a depot or
    # crew changeover issue, completely independent of network traffic.
    # Condition scoped strictly to Stop_Sequence == 1 (trip origin only).
    masks[LBL_TURNAROUND] = (
        (df["Stop_Sequence"] == 1) &
        (df["_dep_delay_min"] >= TURNAROUND_DEP_DELAY_MIN)
    )

    # ── Rule 2: Excessive Stop Dwell Time ────────────────────────────────────
    # The bus spent 3+ minutes more at the stop than scheduled.
    # Causes include high boarding volumes, wheelchair ramp deployment,
    # mechanical issues, or a driver taking an unscheduled break.
    # This directly consumes schedule slack and cascades delay downstream.
    masks[LBL_DWELL] = (
        df["_excess_dwell_min"] >= EXCESS_DWELL_MIN
    )

    # ── Rule 3: Unrealistic Timetable ────────────────────────────────────────
    # The schedule implies a segment speed above 65 km/h — impossible for an
    # urban bus navigating stops, junctions, and pedestrian crossings.
    # This is a planning/scheduling failure: actual delays here are structurally
    # guaranteed and should be escalated to the timetabling team, not operations.
    masks[LBL_TIMETABLE] = (
        df["_implied_speed_kmh"].notna() &
        (df["_implied_speed_kmh"] > MAX_URBAN_SPEED_KMH)
    )

    # ── Rule 4: Route Congestion Pattern ─────────────────────────────────────
    # Bus arrived 10+ minutes late, but dwell was normal (< 3 min excess) and
    # it is not the first stop (ruling out turnaround).
    # The delay was accumulated purely in motion between stops — the strongest
    # signal for external congestion: traffic jams, road incidents, signal delays.
    masks[LBL_CONGESTION] = (
        (df["Stop_Sequence"] != 1) &
        (df["_excess_dwell_min"] < EXCESS_DWELL_MIN) &
        (df["_arr_delay_min"] >= CONGESTION_ARR_DELAY_MIN)
    )

    # ── Rule 5: On Time ───────────────────────────────────────────────────────
    # No operational anomaly detected. The bus is operating within acceptable
    # tolerances — no turnaround, no excess dwell, no schedule impossibility,
    # and no significant in-transit delay.
    masks[LBL_ON_TIME] = ~(
        masks[LBL_DATA_QUAL]  |
        masks[LBL_TURNAROUND] |
        masks[LBL_DWELL]      |
        masks[LBL_TIMETABLE]  |
        masks[LBL_CONGESTION]
    )

    return masks


# ══════════════════════════════════════════════════════════════════════════════
# Step 4 — Apply rules in strict priority order (first match wins)
# ══════════════════════════════════════════════════════════════════════════════

def apply_rules(df, masks):
    """
    Assign Attributed_Cause using sequential loc[] masking.
    We apply from LOWEST to HIGHEST priority so the highest-priority rule
    is always the last writer — guaranteeing first-match-wins semantics.
    """
    df["Attributed_Cause"] = LBL_ON_TIME     # default for every row (priority 5)

    rule_order_low_to_high = [
        LBL_ON_TIME,       # priority 5 — set as default above
        LBL_CONGESTION,    # priority 4
        LBL_TIMETABLE,     # priority 3
        LBL_DWELL,         # priority 2
        LBL_TURNAROUND,    # priority 1  (highest operational priority)
        LBL_DATA_QUAL,     # DQ gate — always overwrites any operational label
    ]

    for label in rule_order_low_to_high:
        mask = masks[label]
        if mask.any():
            df.loc[mask, "Attributed_Cause"] = label

    print("[INFO] Rules applied. Attributed_Cause column populated.")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Step 5 — Print summary + top-5 worst stops
# ══════════════════════════════════════════════════════════════════════════════

def print_summary(df):
    total = len(df)

    ordered_labels = [
        LBL_TURNAROUND,
        LBL_DWELL,
        LBL_TIMETABLE,
        LBL_CONGESTION,
        LBL_ON_TIME,
        LBL_DATA_QUAL,
    ]

    counts = df["Attributed_Cause"].value_counts()

    print("\n=== Delay Attribution Summary " + "=" * 18)
    print("Total records: {:>20,}".format(total))
    print("-" * 48)
    for label in ordered_labels:
        n   = counts.get(label, 0)
        pct = n / total * 100 if total > 0 else 0.0
        print("  {:<30s} {:>4,}  ({:>5.1f}%)".format(label + ":", n, pct))
    print("=" * 48)

    # -- Top 5 worst stops (most non-On-Time events)
    non_ok = df[df["Attributed_Cause"] != LBL_ON_TIME]
    if non_ok.empty:
        print("\n[INFO] No delayed or flagged records found.")
        return

    worst = (
        non_ok.groupby("Stop_ID")
        .size()
        .sort_values(ascending=False)
        .head(5)
        .reset_index(name="Flagged_Count")
    )

    print("\nTop 5 stops by non-On-Time classifications:")
    print("  {:<12}  {}".format("Stop_ID", "Flagged Trips"))
    print("  " + "-" * 30)
    for _, row in worst.iterrows():
        print("  {:<12}  {:>4,}".format(row["Stop_ID"], row["Flagged_Count"]))
    print()


# ══════════════════════════════════════════════════════════════════════════════
# Step 6 — Save output
# ══════════════════════════════════════════════════════════════════════════════

def save_output(df, path):
    """Drop internal helper columns and write the clean CSV."""
    helper_cols = [c for c in df.columns if c.startswith("_")]
    df_out = df.drop(columns=helper_cols)

    # Re-format datetimes back to readable strings before saving
    for col in DATETIME_COLUMNS:
        if col in df_out.columns:
            df_out[col] = df_out[col].dt.strftime("%Y-%m-%d %H:%M:%S")

    df_out.to_csv(path, index=False, encoding="utf-8")
    print("[INFO] Saved '{}' — {:,} rows.".format(path, len(df_out)))


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n[START] 2_process_logic.py — Transit Delay Classification Engine\n")

    df = load_and_validate(INPUT_FILE)
    df = derive_metrics(df)
    masks = build_masks(df)
    df = apply_rules(df, masks)
    print_summary(df)
    save_output(df, OUTPUT_FILE)

    print("[DONE]  Classification complete.\n")


if __name__ == "__main__":
    main()