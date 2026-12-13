"""
Fuzzy logic model for Smart Pathway Selection (Person 2 – Assil & Mercan).

The membership functions, the 12 IF-THEN rules, the importance weights, the
min-clipping (Mamdani) and the centroid defuzzification are taken unchanged
from the team notebook "Assil_Mercan_fuzzy_model.ipynb" (latest version: weight = (importance - 1) / 4,
neutral score 50 when no rule fires).
Added: 5 trade-off rules with two conditions joined by AND (minimum t-norm), see AND_RULES.

What was added for the app (Contract 2):
    score_routes(routes, prefs) -> list of results, best first, each with
    score, label, per_criterion (term + satisfaction), explanation, tradeoff
    and the list of rules that fired (for the "why this route" screen).

    routes : rows of routes.csv for ONE trip (time_min, price_chf, greenery, comfort, ...)
    prefs  : {"time": 1-5, "price": 1-5, "greenery": 1-5, "comfort": 1-5}
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # avoids "OpenBLAS memory allocation" crash
import numpy as np
import skfuzzy as fuzz

# ───────────── 1. universes + membership functions (from the notebook) ─────────────
x_time = np.linspace(0, 40, 401)        # minutes, door to door
x_price = np.linspace(0, 6, 601)        # CHF
x_score = np.linspace(0, 10, 101)       # greenery and comfort, 0-10
x_quality = np.linspace(0, 100, 1001)   # output: route quality

MF = {
    "time": (x_time, {
        "Short": fuzz.trapmf(x_time, [0, 0, 8, 13]),
        "Medium": fuzz.trimf(x_time, [10, 15, 20]),
        "Long": fuzz.trapmf(x_time, [18, 20, 40, 40]),
    }),
    "price": (x_price, {
        "Cheap": fuzz.trapmf(x_price, [0, 0, 1, 2.4]),
        "Moderate": fuzz.trapmf(x_price, [2, 2.4, 2.6, 3]),
        "Expensive": fuzz.trapmf(x_price, [2.6, 3, 6, 6]),
    }),
    "greenery": (x_score, {
        "Low": fuzz.trapmf(x_score, [0, 0, 3, 4]),
        "Medium": fuzz.trapmf(x_score, [3, 4, 5, 6]),
        "High": fuzz.trapmf(x_score, [5, 6, 10, 10]),
    }),
    "comfort": (x_score, {
        "Low": fuzz.trapmf(x_score, [0, 0, 4, 5]),
        "Medium": fuzz.trimf(x_score, [4, 5, 8]),
        "High": fuzz.trapmf(x_score, [5, 8, 10, 10]),
    }),
}

QUALITY = {
    "Poor": fuzz.trapmf(x_quality, [0, 0, 30, 50]),
    "Fair": fuzz.trimf(x_quality, [30, 50, 65]),
    "Good": fuzz.trimf(x_quality, [50, 65, 80]),
    "Very Good": fuzz.trapmf(x_quality, [65, 80, 100, 100]),
}

# ───────────── 2. the 12 rules (from the notebook) ─────────────
# IF <criterion> is <term> THEN route quality is <output>
RULES = [
    ("time", "Short", "Very Good"), ("time", "Medium", "Good"), ("time", "Long", "Poor"),
    ("price", "Cheap", "Very Good"), ("price", "Moderate", "Fair"), ("price", "Expensive", "Poor"),
    ("greenery", "High", "Very Good"), ("greenery", "Medium", "Good"), ("greenery", "Low", "Poor"),
    ("comfort", "High", "Very Good"), ("comfort", "Medium", "Fair"), ("comfort", "Low", "Poor"),
]

# ───────────── 2b. trade-off rules with two conditions (AND = minimum t-norm) ─────────────
# Added on top of the notebook. Each rule joins one good and one bad side of a route and
# gives a middle output, e.g. "slow but free is still fair", "fast is worth paying for".
# Why trade-offs: an AND rule with the SAME output as its single rules (e.g. Short AND Cheap
# -> Very Good) can never be stronger than them, so under max aggregation it changes nothing
# (our evaluation showed this). A trade-off rule has a different output, so it really counts.
# Strength = min(membership A, membership B) x weight of the criterion that makes it acceptable
# (the last element), so the rule counts as much as that advantage matters to the user.
AND_RULES = [
    (("time", "Long"), ("price", "Cheap"), "Fair", "price"),          # slow but free
    (("time", "Short"), ("price", "Expensive"), "Good", "time"),      # fast, worth paying for
    (("time", "Long"), ("comfort", "High"), "Fair", "comfort"),       # slow but comfortable
    (("price", "Expensive"), ("comfort", "High"), "Good", "comfort"), # you pay, but it is comfortable
    (("time", "Short"), ("comfort", "Low"), "Fair", "time"),          # fast but uncomfortable
]

COLUMNS = {"time": "time_min", "price": "price_chf", "greenery": "greenery", "comfort": "comfort"}
CRITERIA = list(COLUMNS)

# words for explanations (computing with words: back from numbers to language)
PHRASES = {
    ("time", "Short"): "it is fast", ("time", "Medium"): "its travel time is acceptable",
    ("time", "Long"): "it takes long",
    ("price", "Cheap"): "it is cheap", ("price", "Moderate"): "its price is moderate",
    ("price", "Expensive"): "it is expensive",
    ("greenery", "High"): "it is green", ("greenery", "Medium"): "it is fairly green",
    ("greenery", "Low"): "it has little greenery",
    ("comfort", "High"): "it is comfortable", ("comfort", "Medium"): "its comfort is average",
    ("comfort", "Low"): "it is not very comfortable",
}
IMPORTANCE_WORDS = {1: "not important", 2: "slightly important", 3: "moderately important",
                    4: "important", 5: "very important"}
# how good each term is for the user (only used for the bars in the app, not for the score)
GOODNESS = {"Short": 1, "Cheap": 1, "High": 1, "Medium": 0.5, "Moderate": 0.5,
            "Long": 0, "Expensive": 0, "Low": 0}


def weight(importance):
    """Importance 1-5 -> weight 0.0-1.0, as in the notebook: (importance - 1) / 4.
    1 = not important = no effect, 5 = full effect."""
    return (int(importance) - 1) / 4


def fuzzify(criterion, value):
    """Membership degree of a crisp value in each linguistic term."""
    x, terms = MF[criterion]
    return {t: float(fuzz.interp_membership(x, mf, value)) for t, mf in terms.items()}


def evaluate(route, prefs):
    """Steps 1-5 of the notebook for one route. Returns score + everything needed to explain it."""
    # Step 1: fuzzify
    memberships = {c: fuzzify(c, float(route[COLUMNS[c]])) for c in CRITERIA}

    # Step 2: fire the rules, each weighted by the user's importance of its criterion
    fired = []
    for c, term, out in RULES:
        strength = memberships[c][term] * weight(prefs[c])
        fired.append({"criterion": c, "term": term, "output": out, "strength": strength,
                      "text": f"IF {c} is {term} THEN quality is {out}"})
    for (c1, t1), (c2, t2), out, wc in AND_RULES:
        strength = min(memberships[c1][t1], memberships[c2][t2]) * weight(prefs[wc])
        fired.append({"criterion": None, "term": None, "output": out, "strength": strength,
                      "text": f"IF {c1} is {t1} AND {c2} is {t2} THEN quality is {out}"})

    # aggregate per output term with max (same as the notebook)
    activation = {q: max([r["strength"] for r in fired if r["output"] == q], default=0.0) for q in QUALITY}

    # Step 3-4: clip each output set (min) and combine (max)
    combined = np.zeros_like(x_quality)
    for q, mf in QUALITY.items():
        combined = np.fmax(combined, np.fmin(activation[q], mf))

    # Step 5: centroid
    # Edge case from the notebook: no rule fires (e.g. every importance is 1) -> neutral score 50
    score = float(fuzz.defuzz(x_quality, combined, "centroid")) if combined.sum() > 0 else 50.0
    return score, memberships, fired, activation


def label(score):
    """Output term with the highest membership at the final score."""
    return max(QUALITY, key=lambda q: fuzz.interp_membership(x_quality, QUALITY[q], score))


def _explanation(fired, prefs):
    if all(int(prefs[c]) == 1 for c in CRITERIA):  # same message as the notebook
        return "No criterion is important to you, so all routes are equal."
    fired = [r for r in fired if r["criterion"]]  # explanations use the one-criterion rules
    good = sorted((r for r in fired if r["output"] in ("Very Good", "Good") and r["strength"] >= 0.2),
                  key=lambda r: r["strength"], reverse=True)
    # mention first what the user cares about (importance 3+), only then the rest
    seen, unique = set(), []
    for r in good:  # one rule per criterion (no "acceptable ... and fast")
        if r["criterion"] not in seen:
            seen.add(r["criterion"]); unique.append(r)
    good = ([r for r in unique if int(prefs[r["criterion"]]) >= 3] or unique)[:2]
    bad = sorted((r for r in fired if r["output"] == "Poor" and r["strength"] >= 0.2),
                 key=lambda r: r["strength"], reverse=True)[:1]
    text = ""
    if good:
        parts = [f"{PHRASES[(r['criterion'], r['term'])]} ({IMPORTANCE_WORDS[int(prefs[r['criterion']])]} to you)"
                 for r in good]
        text = "Fits you because " + " and ".join(parts) + "."
    else:
        text = "No strong advantage on what matters to you; this is a compromise."
    if bad:
        r = bad[0]
        text += f" Weak point: {PHRASES[(r['criterion'], r['term'])]}."
    return text


def _tradeoff(route, fastest):
    if route["route_id"] == fastest["route_id"]:
        return "This is also the fastest option."
    v = lambda r, c: float(r[COLUMNS[c]])
    pros = [f"{v(route, 'time') - v(fastest, 'time'):.0f} min faster"]
    cons = []
    dp = v(fastest, "price") - v(route, "price")
    if dp > 0:
        cons.append(f"CHF {dp:.2f} more expensive")
    elif dp < 0:
        pros.append(f"CHF {-dp:.2f} cheaper")
    if v(fastest, "greenery") < v(route, "greenery"):
        cons.append("less green")
    if v(fastest, "comfort") < v(route, "comfort"):
        cons.append("less comfortable")
    name = {"bus": "The bus", "train": "The train", "bike": "The bike", "walk": "Walking"}.get(
        fastest.get("mode"), "The fastest option")
    text = f"{name} is " + " and ".join(pros)
    if cons:
        text += ", but " + (", ".join(cons[:-1]) + " and " + cons[-1] if len(cons) > 1 else cons[0])
    return text + "."


def score_routes(routes, prefs):
    """Contract 2: score and rank the alternatives of one trip."""
    if not routes:
        return []
    fastest = min(routes, key=lambda r: float(r["time_min"]))
    results = []
    for route in routes:
        score, memberships, fired, activation = evaluate(route, prefs)
        per_criterion = {}
        for c in CRITERIA:
            mu = memberships[c]
            term = max(mu, key=mu.get)
            total = sum(mu.values()) or 1
            per_criterion[c] = {
                "term": term,
                "satisfaction": round(sum(GOODNESS[t] * m for t, m in mu.items()) / total, 2),
                "memberships": {t: round(m, 2) for t, m in mu.items()},
            }
        results.append({
            "route_id": route["route_id"],
            "score": round(score),
            "label": label(score),
            "per_criterion": per_criterion,
            "explanation": _explanation(fired, prefs),
            "tradeoff": _tradeoff(route, fastest),
            "rules": sorted(
                ({"text": r["text"],
                  "strength": round(r["strength"], 2), "output": r["output"]} for r in fired if r["strength"] > 0),
                key=lambda r: r["strength"], reverse=True),
            "activation": {q: round(a, 2) for q, a in activation.items()},
        })
    return sorted(results, key=lambda r: r["score"], reverse=True)


if __name__ == "__main__":
    # Same check as the last cell of the notebook
    import pandas as pd
    df = pd.read_csv("data/routes.csv")
    prefs = {"time": 5, "price": 2, "greenery": 1, "comfort": 2}
    for dest, group in df.groupby("destination"):
        print(dest)
        for i, r in enumerate(score_routes(group.to_dict("records"), prefs), start=1):
            name = df.set_index("route_id").loc[r["route_id"], "route_name"]
            print(f"   {i}. {name}  ->  {evaluate(df.set_index('route_id').loc[r['route_id']].to_dict() | {'route_id': r['route_id']}, prefs)[0]:.1f}"
                  f"  ({r['label']}) | {r['explanation']} | {r['tradeoff']}")
        print()
