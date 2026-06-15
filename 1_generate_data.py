"""
1_generate_data.py
------------------
Generates exactly 500 rows of realistic synthetic transit data.
No fixed seed — every run produces different data.
Uses only pandas, random, and datetime.
"""

import random
import pandas as pd
from datetime import datetime, timedelta

random.seed()   # no argument = seeded from system time, different every run

OPERATING_DAY = "2024-03-15"
DAY_END_HOUR  = 22
TARGET_ROWS   = 500
DATETIME_FMT  = "%Y-%m-%d %H:%M:%S"

ROUTES = {
    "R-101": {"first_dep": "06:05"},
    "R-102": {"first_dep": "06:15"},
    "R-103": {"first_dep": "06:00"},
    "R-104": {"first_dep": "06:30"},
    "R-105": {"first_dep": "06:10"},
}


# ══════════════════════════════════════════════════════════════════════════════
# Delay profile — randomised fresh every run
# ══════════════════════════════════════════════════════════════════════════════

def generate_profile():
    return {
        "turnaround_prob":    round(random.uniform(0.05, 0.40), 2),
        "congestion_prob":    round(random.uniform(0.05, 0.50), 2),
        "dwell_spike_prob":   round(random.uniform(0.05, 0.35), 2),
        "unrealistic_ratio":  round(random.uniform(0.02, 0.15), 2),
        "base_noise_minutes": round(random.uniform(0.0,  3.0),  1),
    }


def print_profile(p):
    print("\n=== Run Profile (randomized) ===")
    print("Turnaround delay chance:  " + str(int(p["turnaround_prob"]   * 100)) + "%")
    print("Congestion delay chance:  " + str(int(p["congestion_prob"]   * 100)) + "%")
    print("Dwell spike chance:       " + str(int(p["dwell_spike_prob"]  * 100)) + "%")
    print("Unrealistic schedule:     " + str(int(p["unrealistic_ratio"] * 100)) + "%")
    print("Base noise:               +-" + str(p["base_noise_minutes"]) + " min")
    print("================================\n")


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def parse_dt(date_str, time_str):
    return datetime.strptime(date_str + " " + time_str + ":00", DATETIME_FMT)

def fmt_dt(dt):
    return dt.strftime(DATETIME_FMT)

def clamp_to_day_end(dt):
    day_end = datetime.strptime(
        OPERATING_DAY + " {:02d}:00:00".format(DAY_END_HOUR), DATETIME_FMT)
    return min(dt, day_end)

def scheduled_dwell_seconds(stop_seq, num_stops):
    if stop_seq == 1 or stop_seq == num_stops:
        return random.randint(120, 300)
    return random.randint(30, 90)

def scheduled_travel_minutes(distance_km, is_unrealistic):
    if is_unrealistic:
        return distance_km * random.uniform(0.5, 0.9)   # impossibly fast schedule
    return distance_km * random.uniform(2.0, 4.0)       # realistic urban speed


# ══════════════════════════════════════════════════════════════════════════════
# Trip builder
# ══════════════════════════════════════════════════════════════════════════════

def build_trip(route_id, trip_num, num_stops, first_sched_arrival,
               unrealistic_segs, profile):
    rows = []
    sched_arr       = first_sched_arrival
    actual_dep_prev = sched_arr
    running_delay   = 0.0
    has_turnaround  = (random.random() < profile["turnaround_prob"])

    for seq in range(1, num_stops + 1):
        stop_id = "S-{:02d}".format(seq)
        trip_id = "{}-T-{:03d}".format(route_id, trip_num)

        if seq == num_stops:
            distance = 0.0
            is_unrealistic = False
        else:
            is_unrealistic = (seq in unrealistic_segs)
            distance = (round(random.uniform(5.0, 8.0), 1) if is_unrealistic
                        else round(random.uniform(1.0, 8.0), 1))

        dwell_sec = scheduled_dwell_seconds(seq, num_stops)
        sched_dep = sched_arr + timedelta(seconds=dwell_sec)
        noise     = random.uniform(-profile["base_noise_minutes"],
                                   +profile["base_noise_minutes"])

        if seq == 1 and has_turnaround:
            # Turnaround: vehicle parked on time, departs late
            actual_arr    = sched_arr
            extra         = random.uniform(5.0, 20.0)
            actual_dep    = sched_dep + timedelta(minutes=extra)
            running_delay = extra

        elif seq != 1 and random.random() < profile["congestion_prob"]:
            # Congestion: arrival delayed 5–25 min, carries forward
            delay_arr  = running_delay + random.uniform(5.0, 25.0) + noise
            actual_arr = max(sched_arr + timedelta(minutes=max(0.0, delay_arr)),
                             actual_dep_prev)
            if random.random() < profile["dwell_spike_prob"]:
                actual_dep    = actual_arr + timedelta(seconds=dwell_sec,
                                    minutes=random.uniform(3.0, 10.0))
                running_delay = (actual_dep - sched_dep).total_seconds() / 60.0
            else:
                actual_dep    = actual_arr + timedelta(seconds=dwell_sec)
                running_delay = (actual_arr - sched_arr).total_seconds() / 60.0

        elif random.random() < profile["dwell_spike_prob"]:
            # Dwell spike: arrives ~on time, lingers too long
            actual_arr    = max(sched_arr + timedelta(minutes=running_delay + noise),
                                actual_dep_prev)
            actual_dep    = actual_arr + timedelta(seconds=dwell_sec,
                                minutes=random.uniform(3.0, 10.0))
            running_delay = (actual_dep - sched_dep).total_seconds() / 60.0

        else:
            # Normal: carry delay, allow 0–2 min recovery
            running_delay = max(0.0, running_delay - random.uniform(0.0, 2.0))
            actual_arr    = max(sched_arr + timedelta(minutes=running_delay + noise),
                                actual_dep_prev)
            actual_dep    = actual_arr + timedelta(seconds=dwell_sec)

        if actual_dep < actual_arr:
            actual_dep = actual_arr + timedelta(seconds=30)

        actual_arr = clamp_to_day_end(actual_arr)
        actual_dep = clamp_to_day_end(actual_dep)

        rows.append({
            "Route_ID":                 route_id,
            "Trip_ID":                  trip_id,
            "Stop_ID":                  stop_id,
            "Stop_Sequence":            seq,
            "Distance_to_Next_Stop_km": distance,
            "Scheduled_Arrival":        fmt_dt(sched_arr),
            "Actual_Arrival":           fmt_dt(actual_arr),
            "Scheduled_Departure":      fmt_dt(sched_dep),
            "Actual_Departure":         fmt_dt(actual_dep),
        })

        actual_dep_prev = actual_dep
        if seq < num_stops:
            sched_arr = sched_dep + timedelta(
                minutes=scheduled_travel_minutes(distance, is_unrealistic))

    return rows


# ══════════════════════════════════════════════════════════════════════════════
# Dataset builder — guarantees exactly 500 rows
# ══════════════════════════════════════════════════════════════════════════════

def generate_dataset(profile):
    """
    Strategy: distribute TARGET_ROWS evenly across 5 routes (~100 each).
    For each route, pick a stop count then compute how many trips are needed
    to reach that route's row quota. Pad with extra trips if needed.
    """
    all_rows  = []
    per_route = TARGET_ROWS // len(ROUTES)   # 100 rows per route
    remainder = TARGET_ROWS % len(ROUTES)    # any leftover goes to the first route

    route_list = list(ROUTES.items())

    for i, (route_id, cfg) in enumerate(route_list):
        route_quota = per_route + (1 if i < remainder else 0)
        num_stops   = random.randint(8, 12)    # randomised per route per run

        # How many trips needed to reach quota (ceiling division)
        num_trips   = -(-route_quota // num_stops)   # ceiling without math.ceil

        non_last_seqs   = list(range(1, num_stops))
        n_unreal        = max(1, int(len(non_last_seqs) * profile["unrealistic_ratio"]))
        unrealistic_segs = set(random.sample(non_last_seqs, n_unreal))

        trip_start = parse_dt(OPERATING_DAY, cfg["first_dep"])
        route_rows = []

        for trip_num in range(1, num_trips + 1):
            trip_rows = build_trip(
                route_id, trip_num, num_stops,
                trip_start, unrealistic_segs, profile
            )
            route_rows.extend(trip_rows)
            if len(route_rows) >= route_quota:
                break
            trip_start = trip_start + timedelta(minutes=random.randint(10, 20))

        all_rows.extend(route_rows[:route_quota])   # exact quota per route

    # Final trim/pad safety net
    return all_rows[:TARGET_ROWS]


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    profile = generate_profile()
    print_profile(profile)

    print("Generating transit dataset ...")
    rows = generate_dataset(profile)

    column_order = [
        "Route_ID", "Trip_ID", "Stop_ID", "Stop_Sequence",
        "Distance_to_Next_Stop_km",
        "Scheduled_Arrival", "Actual_Arrival",
        "Scheduled_Departure", "Actual_Departure",
    ]

    df = pd.DataFrame(rows)[column_order]
    df.to_csv("transport_data.csv", index=False, encoding="utf-8")

    df["_sa"] = pd.to_datetime(df["Scheduled_Arrival"])
    df["_aa"] = pd.to_datetime(df["Actual_Arrival"])
    df["_ad"] = pd.to_datetime(df["Actual_Departure"])

    arr_delay_min  = (df["_aa"] - df["_sa"]).dt.total_seconds() / 60.0
    dwell_actual_s = (df["_ad"] - df["_aa"]).dt.total_seconds()

    print("=" * 50)
    print("  GENERATION SUMMARY")
    print("=" * 50)
    print("Total rows          : " + str(len(df)))
    print("\nRows by Route_ID:")
    print(df["Route_ID"].value_counts().sort_index().to_string())
    print("\nRows with arrival delay > 5 min  : " + str(int((arr_delay_min > 5).sum())))
    print("Rows with actual dwell > 180 sec : " + str(int((dwell_actual_s > 180).sum())))
    print("=" * 50)
    print("File saved: transport_data.csv\n")


if __name__ == "__main__":
    main()