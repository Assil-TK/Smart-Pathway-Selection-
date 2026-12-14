# Smart Pathway Selection

**From human preferences to route recommendations for urban mobility in Fribourg**

Seminar *Urban Computing* AT26 · University of Fribourg
Team: Zerina Tokić (data), Mercan Esen (fuzzy model and evaluation), Assil Tekaya (app)

🔗 **Try the app:** https://smart-pathway-fribourg.streamlit.app

---

## The idea

Most route planners suggest the **fastest** route. But people also care about other things:
the price, how comfortable the trip is, or how green the way is. And people describe what they
want in **words** ("I'm on a budget, but I don't want to walk too much"), not in numbers.

Smart Pathway Selection recommends a route from Fribourg station to 5 destinations by:

1. asking what matters to you, in a sentence or with sliders (**computing with words**),
2. scoring every way to travel with a **fuzzy logic** model,
3. explaining the recommendation **in words**, compared with the fastest route.

The app has 5 screens: *journey → priorities → compare → why this route → route at a glance*.

---

## Repository

```
├── app.py                  The Streamlit app (screens, map, explanations, test mode, greenery rating)
├── fuzzy_model.py          The fuzzy logic model (membership functions, rules, Mamdani, centroid)
├── data/
│   ├── routes.csv          One row per way to travel: time, price, greenery, comfort (what the model scores)
│   ├── route_legs.csv      The steps of each route (walk, wait, bus, train, bike) with stop coordinates
│   ├── route_points.csv    Detailed paths for the map
│   └── greenery_ratings.csv  Each team member's greenery ratings (0–10)
├── evaluation/
│   ├── evaluation.ipynb    The evaluation notebook (with results)
│   └── evaluation_profiles.csv  Results of the profile test
├── requirements.txt        Python packages
└── .streamlit/config.toml  App colours
```

---

## 1. Data

### Trips (all from Fribourg gare)

| Destination | Ways to travel |
|---|---|
| BCF Arena | Bus 1, Train S1 (to Poya), Bike, Walk |
| Université de Fribourg – Pérolles | Bus 1 / 3 / 9, Bike, Walk |
| Cathédrale Saint-Nicolas | Bus 1 / 2 / 6, Bike, Walk |
| HFR Hôpital cantonal | Bus 2 / 6 / 11, Bike, Walk |
| Forum Fribourg | Bus 1, Bike, Walk |

16 routes in total. Only options that really exist are included (for example, no train to Pérolles).

### How we collected it

We deliberately used only sources any student can access, so the data can be checked and extended easily.

| Value | How we got it |
|---|---|
| Bus / train time, stops, interval | SBB app / sbb.ch timetable, weekday at 10:00 |
| Waiting time | Half the time between two departures |
| Walking and cycling time | Google Maps routes (bike + 2 min to take and park it) |
| Price | Frimobil single ticket, 1 zone: CHF 3.00. Walking and cycling are free |
| Comfort (0–10) | Our rule: 10 − 0.25 × walking minutes − 0.15 × waiting minutes − 3 if by bike |
| Stop coordinates | Google Maps |
| **Greenery (0–10)** | **Rated by the team in the app** (see below) |

### Greenery: rated by the team in the app

Greenery can't be looked up anywhere, so we **rated it ourselves**. The app has a special mode for this
(sidebar → **Team: rate greenery**):

1. Each team member enters their name and picks a destination.
2. Every route is shown on the map, with a link to open it in Google Maps (satellite view / Street View).
3. Each route gets a rating from 0 to 10 with a slider, using the same scale for everyone:
   0–2 only streets · 3–4 a few trees · 5–6 about half green · 7–8 mostly green · 9–10 almost all park/forest/river.
4. The app uses the **average** of all ratings (if someone rates a route twice, only their latest rating counts).

All 3 team members rated the routes. The ratings are in `data/greenery_ratings.csv`, and their averages are in `data/routes.csv`.
Most routes got 1–4: the routes from the station are mostly streets, so greenery rarely decides the ranking.

---

## 2. The model

The model is in `fuzzy_model.py`. It follows the team notebook (Mercan) step by step.

### Fuzzy logic

**Step 1 – Linguistic variables and membership functions.** Each criterion is described with words,
and each word is a fuzzy set (trapezoid or triangle), so a value can be e.g. 60 % *Short* and 40 % *Medium*:

| Criterion | Terms | Range |
|---|---|---|
| Time | Short · Medium · Long | 0–40 min |
| Price | Cheap · Moderate · Expensive | CHF 0–6 |
| Greenery | Low · Medium · High | 0–10 |
| Comfort | Low · Medium · High | 0–10 |
| **Output: route quality** | Poor · Fair · Good · Very Good | 0–100 |

**Step 2 – Rules.** 12 IF–THEN rules, one per term, e.g. *IF time is Short THEN quality is Very Good*,
*IF price is Expensive THEN quality is Poor*.

Plus 5 **AND rules** that describe trade-offs (one good and one bad side gives a middle result).
AND is computed with the **minimum t-norm**:

| AND rule | Meaning |
|---|---|
| Time Long AND Price Cheap → Fair | slow, but free |
| Time Short AND Price Expensive → Good | fast, worth paying for |
| Time Long AND Comfort High → Fair | slow, but comfortable |
| Price Expensive AND Comfort High → Good | you pay, but it is comfortable |
| Time Short AND Comfort Low → Fair | fast, but uncomfortable |

**Step 3 – Personal weights.** Each rule fires with *membership degree × weight*, where the weight comes from
how important the criterion is to the user: weight = (importance − 1) / 4.
So 1 = *not important* → no effect, 5 = *very important* → full effect.

**Step 4 – Mamdani inference.** For each output term the strongest rule counts (max). Each output set is cut
at that height (min), and the cut sets are combined (max).

**Step 5 – Defuzzification.** The **centroid** (centre of the combined area) gives one score from 0 to 100.
The routes of a trip are ranked by this score. If no rule fires (everything *not important*), every route gets 50.

### Computing with words

Words are used **in both directions**:

**Words in → numbers.** The user can describe what matters in a sentence. The app finds keywords for each
criterion (*fast, hurry* → time; *cheap, budget* → price; *green, nature* → greenery; *comfortable, tired* → comfort)
and hedges that change the strength:

| In the sentence | Importance |
|---|---|
| *very*, *really*, *most*, or a superlative (*fastest*, *cheapest*) | 5 – very important |
| the word alone (*fast*, *cheap*) | 4 – important |
| *a bit*, *relatively*, *somewhat* | 3 – moderately important |
| not mentioned | 3 – moderately important |
| *I don't mind*, *no hurry* (for time) | 1 – not important |

The sliders move by themselves, and the user can still adjust them.
Example: *"I want the cheapest way, and a bit green"* → price 5, greenery 3, time 3, comfort 3.

**Numbers out → words.** The result is given back in language:
- a quality word (*Very Good, Good, Fair, Poor*) next to the score,
- an explanation from the rules that fired: *"Fits you because it is cheap (very important to you). Weak point: it takes long."*,
- a trade-off sentence compared with the fastest route: *"The bus is 8 min faster, but CHF 3.00 more expensive."*

Under **How the fuzzy model decided**, the app shows every rule that fired and its strength.

---

## 3. Evaluation

The evaluation is in `evaluation/evaluation.ipynb`. It checks the model itself and with real users.

| Test | Question | Result |
|---|---|---|
| Sanity checks | Does the model behave logically? (more comfort importance → comfortable bus goes up, more price importance → paid bus goes down, a route better in everything scores higher, all *not important* → no crash) | All pass |
| Profiles vs fastest route | 4 typical users (rushed, budget, comfort lover, nature lover) × 5 destinations, with and without a bike: is the best route always the fastest? | **19 of 40** recommendations differ from the fastest route (11 clearly, ≥ 5 points) |
| AND rules | Do they change the scores? | Yes, up to 17 points. Our first AND rules (*Short AND Cheap → Very Good*) changed nothing: under max aggregation an AND rule with the same output as its single rules is never stronger. So we replaced them with trade-off rules |
| Centroid limit | Can a route that is better on every criterion score lower? | Sometimes, by a little: a known effect of the centroid (1,048 cases with the 12 rules, 889 with the AND rules) |
| User test | Does the app pick the route people would choose themselves? Is it understandable, easy, a good fit, would they use it (1–5)? | 23 testers: **15 of 23** (65%) matched their own choice, and in 22 of 23 their choice was the app's 1st or 2nd suggestion. Understandable **4.9**, easy to use 4.8, fits me 4.7, would use 4.6 (out of 5). Of the 8 mismatches, 4 were close calls (within 5 points) and 3 times the app suggested walking because price mattered, while the tester took a faster option |

### User test mode

In the sidebar, switch on **User test mode**:

1. The tester picks a trip and sets their priorities.
2. **Before** seeing the result, they choose the route they would take themselves.
3. They see the recommendation and its explanation, and rate it from 1 to 5.
4. The answers are saved. **Download test answers** gives a CSV with all tests,
   which the notebook reads (put the file in `evaluation/` and run the notebook). Our tests are in `evaluation/user_tests_online.csv`.

---

## Run it locally

```
py -3.13 -m pip install -r requirements.txt      (first time only)
py -3.13 -m streamlit run app.py
```

Then open http://localhost:8501 (stop with Ctrl+C). On Mac/Linux, use `python3` instead of `py -3.13`.

To add a destination: add its rows to `data/routes.csv` and `data/route_legs.csv` (copy an existing route as an example).
