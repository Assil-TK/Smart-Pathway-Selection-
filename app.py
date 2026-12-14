"""
Smart Pathway Selection – Streamlit app (Person 3)

Run:   py -3.13 -m streamlit run app.py

Data:  data/routes.csv, data/route_legs.csv (collected by the team), data/route_points.csv (map paths),
       data/greenery_ratings.csv (team greenery ratings)
Model: fuzzy_model.score_routes
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # avoids "OpenBLAS memory allocation" crash
import math
import re
from datetime import datetime, time as dtime, timedelta
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

HERE = Path(__file__).parent
DATA = HERE / "data"
TEST_FILE = HERE / "evaluation" / "user_tests.csv"

from fuzzy_model import score_routes

MODEL_NAME = "Fuzzy logic model"

# icon names = Google Material Symbols (https://fonts.google.com/icons)
MODES = {
    "bus": ("directions_bus", "Bus", [59, 130, 246]),
    "train": ("train", "Train", [220, 38, 38]),
    "bike": ("directions_bike", "Bike", [16, 185, 129]),
    "walk": ("directions_walk", "Walk", [217, 119, 6]),
    "wait": ("schedule", "Wait", [107, 114, 128]),
}
MAIN_MODES = ["bus", "train", "bike", "walk"]
CRITERIA = {
    "time": ("schedule", "Travel time", "Getting there quickly (door to door, including waiting)."),
    "price": ("payments", "Cost", "Paying as little as possible."),
    "greenery": ("park", "Greenery", "Parks, trees and nature along the way."),
    "comfort": ("airline_seat_recline_normal", "Comfort", "Little walking and waiting, no transfers, low effort."),
}
IMPORTANCE = ["Not important", "Slightly", "Moderately", "Important", "Very important"]


def icon(name, size=20, color=None):
    style = f"font-size:{size}px;" + (f"color:{color};" if color else "")
    return f"<span class='ms' style='{style}'>{name}</span>"


def mi(name):  # icon inside Streamlit widgets / markdown
    return f":material/{name}:"


def rgb(c, a=None):
    return f"rgba({c[0]},{c[1]},{c[2]},{a})" if a is not None else f"rgb({c[0]},{c[1]},{c[2]})"


# ───────────────────────── data ─────────────────────────
@st.cache_data
def load_data(stamp=None):  # stamp = file change times -> reload when a CSV changes
    routes = pd.read_csv(DATA / "routes.csv")
    legs = pd.read_csv(DATA / "route_legs.csv").fillna({"line": "", "description": ""})
    # route_points.csv is optional: without it the map draws straight lines between the stops in route_legs.csv
    pts_file = DATA / "route_points.csv"
    points = pd.read_csv(pts_file) if pts_file.exists() else pd.DataFrame(columns=["route_id", "leg", "order", "lat", "lon"])
    return routes, legs, points


# ───────────────────────── departure time ─────────────────────────
# One simple list instead of hour/minute boxes: every 15 minutes, 10:00 by default
# (our timetable data is for a weekday at 10:00).
DEPARTURE_OPTIONS = [f"{h:02d}:{m:02d}" for h in range(5, 24) for m in (0, 15, 30, 45)]
DEFAULT_DEPARTURE = "10:00"


def departure_time(choice):
    h, m = map(int, choice.split(":"))
    return dtime(h, m)


# ───────────────────────── "your words" ─────────────────────────
KEYWORDS = {
    "time": ["fast", "quick", "quickly", "hurry", "rush", "asap", "soon", "late", "short"],
    "price": ["cheap", "budget", "money", "cost", "price", "save", "afford", "free", "inexpensive"],
    "greenery": ["green", "nature", "park", "trees", "scenic", "view", "outdoor"],
    "comfort": ["comfortable", "comfort", "relaxed", "easy", "no walking", "tired", "transfer", "pleasant"],
}
STRONG = ["very", "really", "most", "absolutely", "super", "extremely", "must"]
SOFT = ["relatively", "a bit", "somewhat", "fairly", "a little", "rather"]
NOT_IMPORTANT_TIME = ["don't mind", "do not mind", "dont mind", "no hurry", "not in a hurry", "longer", "slower"]


def words_to_prefs(text, current):
    """Simple keyword matching: turn a sentence into importances 1-5.
    Every sentence starts fresh: what you mention counts, the rest becomes "moderately" (3).
    Hedges change the strength: "very"/"really" -> 5, "a bit"/"relatively" -> 3,
    superlatives ("fastest", "cheapest", "most comfortable") -> 5, otherwise 4."""
    t = " " + text.lower().replace("’", "'") + " "
    found = {}
    for crit, words in KEYWORDS.items():
        for w in words:
            i = t.find(w)
            if i == -1:
                continue
            before = " ".join(t[:i].split()[-2:])            # only the 2 words just before
            token = re.match(r"[a-z']*", t[i:]).group(0)       # the whole word, e.g. "fastest"
            if token.endswith("est") or "most" in before or any(s in before.split() for s in STRONG):
                found[crit] = 5
            elif any(s in before for s in SOFT):
                found[crit] = 3
            else:
                found[crit] = 4
            break
    if any(p in t for p in NOT_IMPORTANT_TIME):
        found["time"] = 1
    if not found:
        return dict(current)  # nothing recognised: keep the sliders as they are
    return {c: found.get(c, 3) for c in KEYWORDS}


# ───────────────────────── map ─────────────────────────
def _meters(a, b):
    """distance in m between (lat, lon) points"""
    dlat = math.radians(b[0] - a[0])
    dlon = math.radians(b[1] - a[1]) * math.cos(math.radians(a[0]))
    return 6371000 * math.hypot(dlat, dlon)


def _dots(path, every=22):
    """points every `every` meters along a path -> dotted line"""
    out = [path[0]]
    carry = 0.0
    for a, b in zip(path, path[1:]):
        d = _meters(a, b)
        pos = every - carry
        while pos <= d:
            f = pos / d
            out.append((a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])))
            pos += every
        carry = (carry + d) % every
    out.append(path[-1])
    return out


def leg_path(rid, leg):
    """Path of one leg: detailed points if collected, else a straight line from start to end."""
    p = points_df[(points_df["route_id"] == rid) & (points_df["leg"] == leg["leg"])].sort_values("order")
    if len(p) >= 2:
        return list(zip(p["lat"], p["lon"]))
    a, b = (leg["from_lat"], leg["from_lon"]), (leg["to_lat"], leg["to_lon"])
    return [a, b] if a != b and not pd.isna(a[0]) and not pd.isna(b[0]) else []


def route_map(route_ids, highlight=None, height=360):
    """Walking = dots, rides = solid lines, colour = the route's main mode.
    Pins: start, destination and the stops where you get on/off.
    The highlighted route is drawn strong, the others faded."""
    coords = [pt for rid in route_ids for _, leg in legs_df[legs_df["route_id"] == rid].iterrows()
              for pt in leg_path(rid, leg)]
    all_pts = pd.DataFrame(coords, columns=["lat", "lon"])
    view = pdk.data_utils.compute_view(all_pts[["lon", "lat"]].astype(float).values.tolist(), view_proportion=1)
    view.zoom = min(view.zoom, 16) - 1.3
    # dot spacing: about 9 screen pixels at the start zoom
    m_per_px = 156543 * math.cos(math.radians(all_pts["lat"].mean())) / 2 ** view.zoom
    spacing = max(6, 11 * m_per_px)

    lines, dots, pins = [], [], []
    for rid in route_ids:
        route = routes_df[routes_df["route_id"] == rid].iloc[0]
        color = MODES[route["mode"]][2]
        on = highlight is None or rid == highlight
        alpha = 255 if on else 60
        name = f"{MODES[route['mode']][1]}: {route['route_name']}"
        for _, leg in legs_df[legs_df["route_id"] == rid].iterrows():
            path = leg_path(rid, leg)
            if len(path) < 2:
                continue
            if leg["mode"] == "walk":
                for lat, lon in _dots(path, spacing):
                    dots.append({"lon": lon, "lat": lat, "color": color + [alpha], "name": name,
                                 "r": 3.8 if rid == highlight else 3, "top": rid == highlight})
            else:
                lines.append({"path": [[lon, lat] for lat, lon in path], "color": color + [alpha], "name": name,
                              "width": 7 if rid == highlight else 4, "top": rid == highlight})
            if on and leg["mode"] in ("bus", "train"):
                for stop, lat, lon in ((leg["from_stop"], leg["from_lat"], leg["from_lon"]),
                                       (leg["to_stop"], leg["to_lat"], leg["to_lon"])):
                    pins.append({"lon": lon, "lat": lat, "name": f"Stop: {stop}", "short": "",
                                 "fill": [255, 255, 255], "line": color, "r": 6})
    lines.sort(key=lambda x: x["top"])
    dots.sort(key=lambda x: x["top"])

    first = routes_df[routes_df["route_id"].isin(route_ids)].iloc[0]
    start_leg = legs_df[legs_df["route_id"] == first["route_id"]].iloc[0]
    end_leg = legs_df[legs_df["route_id"] == first["route_id"]].iloc[-1]
    pins += [
        {"lon": start_leg["from_lon"], "lat": start_leg["from_lat"], "name": f"Start: {first['origin']}",
         "short": first["origin"], "fill": [17, 24, 39], "line": [255, 255, 255], "r": 9},
        {"lon": end_leg["to_lon"], "lat": end_leg["to_lat"], "name": f"Destination: {first['destination']}",
         "short": first["destination"], "fill": [15, 118, 110], "line": [255, 255, 255], "r": 9},
    ]
    pins_df = pd.DataFrame(pins).drop_duplicates(subset=["name"])

    st.pydeck_chart(pdk.Deck(
        map_style=None,
        initial_view_state=view,
        layers=[
            pdk.Layer("PathLayer", data=lines, get_path="path", get_color="color", get_width="width",
                      width_units="'pixels'", cap_rounded=True, joint_rounded=True, pickable=True),
            pdk.Layer("ScatterplotLayer", data=dots, get_position="[lon, lat]", get_fill_color="color",
                      get_radius="r", radius_units="'pixels'", pickable=True),
            pdk.Layer("ScatterplotLayer", data=pins_df, get_position="[lon, lat]", get_fill_color="fill",
                      get_line_color="line", line_width_min_pixels=2.5, stroked=True,
                      get_radius="r", radius_units="'pixels'", pickable=True),
            pdk.Layer("TextLayer", data=pins_df[pins_df["short"] != ""], get_position="[lon, lat]",
                      get_text="short", get_size=13, get_color=[17, 24, 39], get_pixel_offset=[0, -20],
                      font_family="'Source Sans Pro', sans-serif", font_weight=700, background=True,
                      get_background_color=[255, 255, 255, 230], background_padding=[5, 2],
                      character_set="auto"),
        ],
        tooltip={"html": "<b>{name}</b>"},
    ), height=height)

    shown = [m for m in MAIN_MODES if m in set(routes_df[routes_df["route_id"].isin(route_ids)]["mode"])]
    legend = "".join(
        f"<span class='lg'><span class='lgline' style='background:{rgb(MODES[m][2])}'></span>{MODES[m][1]}</span>"
        for m in shown)
    legend += ("<span class='lg'><span class='lgdots'><i></i><i></i><i></i></span>walking part</span>"
               "<span class='lg'><span class='lgpin'></span>stop</span>")
    st.markdown(f"<div class='legend'>{legend}</div>", unsafe_allow_html=True)


# ───────────────────────── helpers ─────────────────────────
def mode_badge(mode, size=20):
    ic, name, color = MODES[mode]
    return f"{icon(ic, size, rgb(color))} <b>{name}</b>"


def itinerary(rid, start):
    """[(clock, icon, text, minutes)] + arrival time, from the legs."""
    rows, clock = [], start
    for _, leg in legs_df[legs_df["route_id"] == rid].sort_values("leg").iterrows():
        rows.append((clock.strftime("%H:%M"), leg["mode"], leg["description"], int(leg["minutes"])))
        clock += timedelta(minutes=int(leg["minutes"]))
    return rows, clock


def blocks(satisfaction, n=5):
    filled = round(satisfaction * n)
    return "<span class='blk on'></span>" * filled + "<span class='blk'></span>" * (n - filled)


def go(step):
    st.session_state.step = step
    st.rerun()


# ───────────────────────── page setup ─────────────────────────
st.set_page_config(page_title="Smart Pathway", page_icon=":material/alt_route:", layout="centered")
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,400,0..1,0');
      .ms {font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal; line-height: 1;
           display: inline-block; vertical-align: -0.2em; -webkit-font-smoothing: antialiased;
           font-feature-settings: 'liga';}
      .block-container {max-width: 760px; padding-top: 2rem;}
      .eyebrow {font-size: .75rem; letter-spacing: .08em; text-transform: uppercase; color: #6B7280;}
      .hero {font-size: 2.1rem; font-weight: 700; line-height: 1.15; margin: .2rem 0 .4rem;}
      .muted {color: #6B7280;}
      .card {background: #fff; border: 1px solid #E5E7EB; border-radius: 14px; padding: 14px 18px; margin-bottom: 10px;}
      .card.best {border: 2px solid #10B981; background: #F0FDF7;}
      .row {display: flex; justify-content: space-between; align-items: baseline; gap: 12px;}
      .score {font-size: 1.9rem; font-weight: 700; color: #111827;}
      .score small {font-size: .8rem; color: #6B7280; font-weight: 400;}
      .stats {display: flex; gap: 26px; margin-top: 8px; flex-wrap: wrap;}
      .stat b {display: block; font-size: 1.05rem;}
      .stat span {font-size: .75rem; color: #6B7280;}
      .badge {display: inline-block; font-size: .72rem; padding: 2px 9px; border-radius: 999px;
              background: #D1FAE5; color: #065F46; font-weight: 600;}
      .note {font-size: .8rem; color: #047857; margin-top: 6px;}
      .chain {font-size: .8rem; color: #4B5563; margin-top: 6px;}
      .tradeoff {background: #FEF6E7; border: 1px solid #F5D9A8; border-radius: 12px; padding: 12px 16px; color: #7C5A12;}
      .blk {display: inline-block; width: 22px; height: 8px; border-radius: 4px; background: #E5E7EB; margin-right: 3px;}
      .blk.on {background: #0F766E;}
      .fit {display: flex; justify-content: space-between; align-items: center; padding: 8px 0; border-bottom: 1px solid #F3F4F6;}
      .stepline {display: flex; gap: 12px; align-items: center; padding: 9px 0; border-bottom: 1px solid #F3F4F6;}
      .stepline .t {width: 48px; color: #6B7280; font-variant-numeric: tabular-nums;}
      .legend {font-size: .8rem; color: #4B5563; margin: -4px 0 8px;}
      .lg {display: inline-flex; align-items: center; gap: 6px; margin-right: 16px;}
      .lgline {width: 20px; height: 5px; border-radius: 3px; display: inline-block;}
      .lgdots i {display: inline-block; width: 4px; height: 4px; border-radius: 50%; background: #6B7280; margin-right: 3px;}
      .lgpin {width: 10px; height: 10px; border-radius: 50%; border: 2.5px solid #6B7280; background: #fff;}
    </style>
    """,
    unsafe_allow_html=True,
)

if not (DATA / "routes.csv").exists():
    st.error("data/routes.csv not found.")
    st.stop()

DATA_FILES = ["routes.csv", "route_legs.csv", "route_points.csv"]
routes_df, legs_df, points_df = load_data(tuple((DATA / f).stat().st_mtime for f in DATA_FILES if (DATA / f).exists()))

# ── greenery: team ratings (0-10) replace the value in routes.csv once someone has rated a route ──
RATINGS_FILE = DATA / "greenery_ratings.csv"


def load_ratings():
    if not RATINGS_FILE.exists():
        return pd.DataFrame(columns=["timestamp", "rater", "route_id", "rating"])
    r = pd.read_csv(RATINGS_FILE)
    return r.sort_values("timestamp").drop_duplicates(["rater", "route_id"], keep="last")  # latest rating per person


ratings_df = load_ratings()
routes_df = routes_df.copy()
routes_df["greenery"] = routes_df["greenery"].astype(float)  # averages can be decimals (e.g. 6.5)
if len(ratings_df):
    avg = ratings_df.groupby("route_id")["rating"].mean()
    rated = routes_df["route_id"].isin(avg.index)
    routes_df.loc[rated, "greenery"] = routes_df.loc[rated, "route_id"].map(avg).round(1)

ss = st.session_state
ss.setdefault("step", 1)
ss.setdefault("prefs", {"time": 3, "price": 3, "greenery": 3, "comfort": 3})
ss.setdefault("departure", dtime(10, 0))
ss.setdefault("words", "")
ss.setdefault("selected", None)
ss.setdefault("origin", routes_df["origin"].iloc[0])
ss.setdefault("destination", routes_df["destination"].iloc[0])
ss.setdefault("modes", None)
ss.setdefault("test_mode", False)
ss.setdefault("own_choice", None)
ss.setdefault("test_saved", False)

# link straight to a mode, e.g. for the live demo: ?mode=test or ?mode=rate
if not ss.get("mode_from_link_done"):
    ss.mode_from_link_done = True
    link_mode = st.query_params.get("mode", "")
    if link_mode == "test":
        ss.test_mode = True
    elif link_mode == "rate":
        ss.rate_mode = True

# header
left, right = st.columns([3, 1])
left.markdown(f"### {icon('alt_route', 28, '#3B82F6')} Smart Pathway", unsafe_allow_html=True)
right.markdown("<div style='text-align:right;padding-top:.9rem' class='eyebrow'>Fribourg</div>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("**About this prototype**")
    st.caption("Seminar Urban Computing AT26 · Uni Fribourg")
    st.caption(f"Scoring: {MODEL_NAME}")
    st.caption("Data collected by the team: times, stops and intervals from the SBB app (weekday 10:00), "
               "walking and cycling times from Google Maps, fare Frimobil 1 zone (CHF 3.00), greenery rated "
               "0-10 by the team from the map, comfort by a simple team rule.")
    st.divider()
    ss.test_mode = st.toggle("User test mode", value=ss.get("test_mode", False),
                             help="For the evaluation: testers first pick the route they would take themselves, "
                                  "then rate the recommendation. Answers are saved to evaluation/user_tests.csv.")
    if ss.test_mode:
        n_tests = len(pd.read_csv(TEST_FILE)) if TEST_FILE.exists() else 0
        st.caption(f"{n_tests} test session(s) saved.")
        if n_tests:
            st.download_button("Download test answers (CSV)", TEST_FILE.read_bytes(), "user_tests.csv", "text/csv",
                               icon=mi("download"))
    st.toggle("Team: rate greenery", key="rate_mode",
              help="Each team member rates how green every route is (0-10) from the map. "
                   "The app then uses the average of all ratings.")
    n_raters = ratings_df["rater"].nunique() if len(ratings_df) else 0
    st.caption(f"Greenery = average of {n_raters} team rating(s)." if n_raters
               else "Greenery: no team ratings yet (values from routes.csv).")


def save_test(row):
    TEST_FILE.parent.mkdir(exist_ok=True)
    df = pd.DataFrame([row])
    df.to_csv(TEST_FILE, mode="a", header=not TEST_FILE.exists(), index=False)


def trip_routes():
    return routes_df[(routes_df["origin"] == ss.origin) & (routes_df["destination"] == ss.destination)]


def compute():
    """Score the routes of the chosen trip that use the modes the user allowed."""
    df = trip_routes()
    df = df[df["mode"].isin(ss.modes or MAIN_MODES)]
    results = score_routes(df.to_dict("records"), ss.prefs)
    return df.set_index("route_id"), results


# ───────────────────────── greenery rating (team) ─────────────────────────
GREEN_SCALE = [
    ("0–2", "Only streets and buildings, no trees"),
    ("3–4", "A few trees or small green patches"),
    ("5–6", "About half the way along trees, grass or a park"),
    ("7–8", "Mostly green: parks, tree-lined paths"),
    ("9–10", "Almost all through park, forest or along the river"),
]
GMAPS_MODE = {"walk": "walking", "bike": "bicycling", "bus": "transit", "train": "transit"}


def greenery_page():
    st.markdown("<div class='hero'>How green is each route?</div>", unsafe_allow_html=True)
    st.markdown("<p class='muted'>Team task: look at each route on the map (satellite view or Street View in "
                "Google Maps) and rate how green it is. The app uses the average of everyone’s ratings.</p>",
                unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("**Rating scale**")
        st.markdown("".join(f"<div style='display:flex;gap:16px;padding:4px 0'><b style='width:48px'>{a}</b>"
                            f"<span>{b}</span></div>" for a, b in GREEN_SCALE),
                    unsafe_allow_html=True)
    rater = st.text_input(f"{mi('person')} Your name", key="rater").strip()
    dests = sorted(routes_df["destination"].unique())
    dest = st.selectbox(f"{mi('location_on')} Destination", dests, key="rate_dest")
    trip = routes_df[routes_df["destination"] == dest]
    route_map(list(trip["route_id"]), height=280)

    mine = ratings_df[ratings_df["rater"] == rater].set_index("route_id")["rating"] if rater else pd.Series(dtype=float)
    new = {}
    for _, r in trip.iterrows():
        legs = legs_df[legs_df["route_id"] == r["route_id"]].sort_values("leg")
        a, b = legs.iloc[0], legs.iloc[-1]
        link = (f"https://www.google.com/maps/dir/?api=1&origin={a['from_lat']},{a['from_lon']}"
                f"&destination={b['to_lat']},{b['to_lon']}&travelmode={GMAPS_MODE[r['mode']]}")
        others = ratings_df[ratings_df["route_id"] == r["route_id"]]
        with st.container(border=True):
            st.markdown(f"{icon(MODES[r['mode']][0], 20)} **{MODES[r['mode']][1]}** – {r['route_name']} · "
                        f"{r['time_min']:.0f} min &nbsp; [Open in Google Maps]({link})", unsafe_allow_html=True)
            start = int(round(mine.get(r["route_id"], r["greenery"])))
            new[r["route_id"]] = st.slider("Greenery (0 = no green, 10 = all green)", 0, 10, start,
                                           key=f"g_{rater}_{r['route_id']}", disabled=not rater)
            st.caption(f"Current value: {r['greenery']:g}/10 · {len(others)} rating(s) so far"
                       if len(others) else "Not rated yet")
    if not rater:
        st.info("Enter your name first, so every team member’s ratings are kept apart.", icon=mi("info"))
    elif st.button("Save my ratings", icon=mi("save"), type="primary", use_container_width=True):
        rows = pd.DataFrame([{"timestamp": datetime.now().isoformat(timespec="seconds"), "rater": rater,
                              "route_id": rid, "rating": v} for rid, v in new.items()])
        rows.to_csv(RATINGS_FILE, mode="a", header=not RATINGS_FILE.exists(), index=False)
        ss.saved_msg = f"Saved {len(rows)} ratings for {dest}. Pick the next destination above."
        st.rerun()
    if ss.get("saved_msg"):
        st.success(ss.pop("saved_msg"), icon=mi("check_circle"))

    if len(ratings_df):
        with st.expander("All ratings so far", icon=mi("table")):
            table = ratings_df.pivot_table(index="route_id", columns="rater", values="rating")
            table["average"] = table.mean(axis=1).round(1)
            st.dataframe(table, use_container_width=True)
            st.download_button("Download all ratings (CSV)", RATINGS_FILE.read_bytes(), "greenery_ratings.csv",
                               "text/csv", icon=mi("download"))


if ss.get("rate_mode"):
    greenery_page()
    st.stop()

# ───────────────────────── 1. journey ─────────────────────────
if ss.step == 1:
    st.markdown("<div class='hero'>A better way,<br>your way.</div>", unsafe_allow_html=True)
    st.markdown("<p class='muted'>Routes through Fribourg, shaped around what matters to you.</p>",
                unsafe_allow_html=True)

    with st.container(border=True):
        origins = sorted(routes_df["origin"].unique())
        ss.origin = st.selectbox(f"{mi('trip_origin')} From", origins, index=origins.index(ss.origin))
        dests = sorted(routes_df[routes_df["origin"] == ss.origin]["destination"].unique())
        new_dest = st.selectbox(f"{mi('location_on')} To", dests,
                                index=dests.index(ss.destination) if ss.destination in dests else 0)
        if new_dest != ss.destination:
            ss.destination, ss.modes = new_dest, None
            st.rerun()
        ss.leave = st.selectbox(f"{mi('schedule')} Leave", DEPARTURE_OPTIONS,
                                index=DEPARTURE_OPTIONS.index(ss.get("leave", DEFAULT_DEPARTURE)))
        ss.departure = departure_time(ss.leave)

    trip = trip_routes()
    available = [m for m in MAIN_MODES if m in set(trip["mode"])]
    missing = [MODES[m][1].lower() for m in MAIN_MODES if m not in available]

    st.markdown("**All the ways to get there**")
    route_map(list(trip["route_id"]), height=330)

    picked = st.pills("Ways to travel", available, selection_mode="multi",
                      default=[m for m in (ss.modes or available) if m in available],
                      format_func=lambda m: f"{mi(MODES[m][0])} {MODES[m][1]}", key=f"modes_{ss.destination}")
    if missing:
        st.caption(f"No {' or '.join(missing)} option on this trip.")
    if st.button("Set my preferences", icon=mi("arrow_forward"), type="primary", use_container_width=True,
                 disabled=not picked):
        ss.modes = picked
        go(2)
    if not picked:
        st.caption("Pick at least one way to travel.")

# ───────────────────────── 2. priorities ─────────────────────────
elif ss.step == 2:
    st.markdown("<div class='hero'>What matters to you?</div>", unsafe_allow_html=True)
    st.markdown("<p class='muted'>Tell us in your own words, then fine-tune below.</p>", unsafe_allow_html=True)

    with st.container(border=True):
        ss.words = st.text_area("Your words", ss.words, height=80,
                                placeholder="I want a relatively cheap, green and comfortable route, "
                                            "and I don't mind traveling a bit longer.")
        if st.button("Turn my words into priorities", icon=mi("auto_awesome")):
            if ss.words.strip():
                ss.prefs = words_to_prefs(ss.words, ss.prefs)
                for c in CRITERIA:
                    ss[f"imp_{c}"] = IMPORTANCE[ss.prefs[c] - 1]
                st.rerun()
            else:
                st.info("Write a sentence first, e.g. “I want a cheap and green route, I don't mind a bit longer.”",
                        icon=mi("edit"))

    st.markdown("**Your words, made adjustable**")
    for c, (ic, name, helptext) in CRITERIA.items():
        with st.container(border=True):
            if f"imp_{c}" not in ss:
                ss[f"imp_{c}"] = IMPORTANCE[ss.prefs[c] - 1]
            label = st.select_slider(f"{mi(ic)} {name}", IMPORTANCE, key=f"imp_{c}", help=helptext)
            ss.prefs[c] = IMPORTANCE.index(label) + 1

    b1, b2 = st.columns(2)
    if b1.button("Back", icon=mi("arrow_back"), use_container_width=True):
        go(1)
    if b2.button("Compare my routes", icon=mi("arrow_forward"), type="primary", use_container_width=True):
        ss.selected = None
        go(3)

# ───────────────────────── 3. compare ─────────────────────────
elif ss.step == 3:
    routes, results = compute()
    fastest = routes["time_min"].idxmin()
    if ss.test_mode and ss.get("own_choice") is None:
        st.markdown("<div class='hero'>Before we show you our pick…</div>", unsafe_allow_html=True)
        st.markdown("<p class='muted'>User test: which option would <b>you</b> take, with the priorities you just "
                    "set? Pick it before seeing our recommendation.</p>", unsafe_allow_html=True)
        options = list(routes.index)
        choice = st.radio(
            "My choice", options, index=None,
            format_func=lambda rid: f"{MODES[routes.loc[rid, 'mode']][1]} – {routes.loc[rid, 'route_name']} · "
                                    f"{routes.loc[rid, 'time_min']:.0f} min · CHF {routes.loc[rid, 'price_chf']:.2f} · "
                                    f"greenery {routes.loc[rid, 'greenery']:g}/10 · comfort {routes.loc[rid, 'comfort']:g}/10")
        route_map(options, height=280)
        if st.button("Show me the recommendation", icon=mi("arrow_forward"), type="primary",
                     use_container_width=True, disabled=choice is None):
            ss.own_choice = choice
            st.rerun()
        st.stop()
    st.markdown("<div class='hero'>Best fit. Not just fastest.</div>", unsafe_allow_html=True)
    st.markdown(f"<p class='muted'>{ss.origin} → {ss.destination} · today, "
                f"{ss.departure.strftime('%H:%M')} · sorted by your priorities</p>", unsafe_allow_html=True)

    with st.expander("See all routes on the map (recommended one highlighted)", icon=mi("map"), expanded=True):
        route_map(list(routes.index), highlight=results[0]["route_id"] if results else None, height=300)

    for rank, res in enumerate(results, start=1):
        r = routes.loc[res["route_id"]]
        best = rank == 1
        note = "Recommended for you" if best else ""
        if res["route_id"] == fastest:
            note += (" · " if note else "") + "Fastest door to door"
        chain = " → ".join(
            f"{icon(MODES[l['mode']][0], 16)} {l['minutes']}′"
            for _, l in legs_df[legs_df["route_id"] == res["route_id"]].sort_values("leg").iterrows())
        st.markdown(
            f"""
            <div class='card {"best" if best else ""}'>
              <div class='row'>
                <div><span class='eyebrow'>0{rank}</span> &nbsp;{mode_badge(r['mode'])}<br>
                     <span class='muted' style='font-size:.85rem'>{r['route_name']}</span></div>
                <div style='text-align:right'><span class='score'>{res['score']}<small>/100</small></span><br>
                     <span class='badge'>{res['label']}</span></div>
              </div>
              <div class='stats'>
                <div class='stat'><b>{r['time_min']:.0f} min</b><span>Door to door</span></div>
                <div class='stat'><b>CHF {r['price_chf']:.2f}</b><span>Fare</span></div>
                <div class='stat'><b>{r['greenery']:g}/10</b><span>Greenery</span></div>
                <div class='stat'><b>{res['per_criterion']['comfort']['term']}</b><span>Comfort</span></div>
              </div>
              <div class='chain'>{chain}</div>
              {f"<div class='note'>{icon('check_circle', 16)} {note}</div>" if note else ""}
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button(f"Why this route? ({MODES[r['mode']][1]})", key=f"why_{res['route_id']}",
                     type="primary" if best else "secondary", use_container_width=True):
            ss.selected = res["route_id"]
            go(4)

    if st.button("Change my priorities", icon=mi("arrow_back"), use_container_width=True):
        go(2)

# ───────────────────────── 4. why ─────────────────────────
elif ss.step == 4:
    routes, results = compute()
    res = next((x for x in results if x["route_id"] == ss.selected), results[0])
    r = routes.loc[res["route_id"]]
    extra = r["time_min"] - routes["time_min"].min()
    if extra == 0:
        title = "The fastest, and a good fit."
    elif res is results[0]:
        title = "A little longer.<br>A better balance."
    else:
        title = "Here is how it fits you."
    st.markdown(f"<div class='hero'>{title}</div>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class='card best'>
          <div class='row'>
            <div>{mode_badge(r['mode'])} · {r['route_name']}<br>
              <span class='muted' style='font-size:.85rem'>{r['time_min']:.0f} min · CHF {r['price_chf']:.2f} ·
              {int(r['walk_min'])} min walking · {int(r['transfers'])} transfers</span></div>
            <div class='score'>{res['score']}<small>/100</small></div>
          </div>
          <p style='margin:.6rem 0 0'>{res['explanation']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    rows = ""
    for c, (ic, name, _) in CRITERIA.items():
        pc = res["per_criterion"][c]
        degrees = ""
        if pc.get("memberships"):  # fuzzy model: show the membership degree in each term
            degrees = " · " + ", ".join(f"{t} {m:.1f}" for t, m in pc["memberships"].items() if m > 0)
        rows += (f"<div class='fit'><div>{icon(ic, 18)} <b>{name}: {pc['term']}</b><br>"
                 f"<span class='muted' style='font-size:.8rem'>You said: {IMPORTANCE[ss.prefs[c] - 1].lower()}"
                 f"{degrees}</span></div><div>{blocks(pc['satisfaction'])}</div></div>")
    st.markdown(f"<div class='card'><b>How it fits your priorities</b>{rows}"
                f"<p class='muted' style='font-size:.75rem;margin:.5rem 0 0'>More filled = better on this "
                f"criterion.</p></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='tradeoff'>{icon('balance', 18)} <b>Trade-off:</b> {res['tradeoff']}</div>",
                unsafe_allow_html=True)
    st.write("")

    if res.get("rules"):  # fuzzy model: show how the score was reached
        with st.expander("How the fuzzy model decided", icon=mi("psychology")):
            st.caption("Each rule fires with strength = membership degree × your importance weight ((importance − 1) / 4: 1→0 … 5→1.0). "
                       "Per output term the strongest rule counts (max); the output sets are cut at that height "
                       "and combined, and the centre of the area (centroid) is the score.")
            out_colors = {"Very Good": "#0F766E", "Good": "#10B981", "Fair": "#F59E0B", "Poor": "#DC2626"}
            rule_rows = "".join(
                f"<div class='fit'><span style='font-size:.85rem'>{rule['text']}</span>"
                f"<span style='display:flex;align-items:center;gap:8px'>"
                f"<span style='width:{int(rule['strength'] * 90)}px;height:8px;border-radius:4px;"
                f"background:{out_colors[rule['output']]}'></span>"
                f"<span class='muted' style='font-size:.8rem;width:30px'>{rule['strength']:.2f}</span></span></div>"
                for rule in res["rules"])
            acts = " · ".join(f"<b>{q}</b> {a:.2f}" for q, a in res["activation"].items())
            st.markdown(f"<div class='card'>{rule_rows}<p style='margin:.6rem 0 0;font-size:.85rem'>"
                        f"Output activation: {acts} → centroid = <b>{res['score']}/100</b> ({res['label']})</p></div>",
                        unsafe_allow_html=True)

    if ss.test_mode and ss.get("own_choice") is not None and not ss.get("test_saved"):
        with st.form("user_test"):
            st.markdown(f"**User test – your rating** · you chose: "
                        f"{MODES[routes.loc[ss.own_choice, 'mode']][1]}, we recommended: "
                        f"{MODES[routes.loc[results[0]['route_id'], 'mode']][1]}")
            scale = [1, 2, 3, 4, 5]
            q1 = st.select_slider("I understand why this route was recommended (1 = not at all, 5 = fully)", scale, 3)
            q2 = st.select_slider("The app was easy to use", scale, 3)
            q3 = st.select_slider("The recommendation fits what matters to me", scale, 3)
            q4 = st.select_slider("I would use such an app", scale, 3)
            comment = st.text_input("Comment (optional)")
            if st.form_submit_button("Save my answers", icon=mi("save"), type="primary"):
                save_test({
                    "timestamp": datetime.now().isoformat(timespec="seconds"), "destination": ss.destination,
                    "modes": "+".join(ss.modes or MAIN_MODES), **{f"imp_{c}": ss.prefs[c] for c in CRITERIA},
                    "own_choice": ss.own_choice, "recommended": results[0]["route_id"],
                    "match": ss.own_choice == results[0]["route_id"],
                    "understand": q1, "ease": q2, "fit": q3, "would_use": q4, "comment": comment,
                    "model": MODEL_NAME.split(" (")[0],
                })
                ss.test_saved = True
                st.rerun()
    elif ss.test_mode and ss.get("test_saved"):
        st.success("Thank you, your answers were saved.", icon=mi("check_circle"))

    b1, b2 = st.columns(2)
    if b1.button("All routes", icon=mi("arrow_back"), use_container_width=True):
        go(3)
    if b2.button(f"Select {MODES[r['mode']][1].lower()} & view map", icon=mi("map"), type="primary",
                 use_container_width=True):
        ss.selected = res["route_id"]
        go(5)

# ───────────────────────── 5. route ─────────────────────────
elif ss.step == 5:
    routes, results = compute()
    res = next((x for x in results if x["route_id"] == ss.selected), results[0])
    r = routes.loc[res["route_id"]]
    start = datetime.combine(datetime.today(), ss.departure)
    steps, arrival = itinerary(res["route_id"], start)

    st.markdown("<div class='hero'>Your route, at a glance.</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='row'><b style='font-size:1.3rem'>{r['time_min']:.0f} min · CHF {r['price_chf']:.2f}"
                f"</b><span class='badge'>{res['score']}/100 match</span></div>"
                f"<p class='muted'>{start:%H:%M} → {arrival:%H:%M} · {int(r['walk_min'])} min walking · "
                f"{int(r['transfers'])} transfers</p>", unsafe_allow_html=True)

    route_map(list(routes.index), highlight=res["route_id"])

    lines = "".join(
        f"<div class='stepline'><span class='t'>{clock}</span>{icon(MODES[m][0], 20, rgb(MODES[m][2]))}"
        f"<span>{text} <span class='muted'>· {mins} min</span></span></div>"
        for clock, m, text, mins in steps
    )
    lines += (f"<div class='stepline'><span class='t'>{arrival:%H:%M}</span>{icon('location_on', 20, '#0F766E')}"
              f"<span><b>Arrive at {ss.destination}</b></span></div>")
    st.markdown(f"<div class='card'><b>{ss.origin} → {ss.destination}</b>{lines}</div>", unsafe_allow_html=True)
    st.caption("Waiting time = average wait (half the time between two departures).")

    b1, b2 = st.columns(2)
    if b1.button("Back", icon=mi("arrow_back"), use_container_width=True):
        go(4)
    if b2.button("Plan a new journey", icon=mi("refresh"), type="primary", use_container_width=True):
        ss.step, ss.selected = 1, None
        ss.own_choice, ss.test_saved = None, False
        st.rerun()
