# Smart Pathway Selection – App

Streamlit prototype for the Seminar Urban Computing AT26 (Uni Fribourg).
5 screens: journey → priorities → compare → why this route → route at a glance.

## Run it

```
cd "C:\Users\tekay\OneDrive\Bureau\Urban"
py -3.13 -m pip install -r requirements.txt      (first time only)
py -3.13 -m streamlit run app.py
```
Then open http://localhost:8501 (stop with Ctrl+C).

## Files

| File | What |
|---|---|
| `app.py` | The app (screens, map, explanations, user-test mode) |
| `fuzzy_model.py` | Fuzzy model: notebook logic (12 rules) + 5 trade-off AND rules |
| `routes.csv` | One row per way to travel – what the fuzzy model scores |
| `route_legs.csv` | The parts of each route (walk / wait / bus / train / bike) with stop coordinates |
| `route_points.csv` | Optional: detailed paths for the map. Without it the map draws straight lines between stops |
| `greenery_ratings.csv` | Created by the app: each team member's greenery ratings (sidebar → *Team: rate greenery*). The app uses the average |
| `requirements.txt` | Python packages |
| `.streamlit/config.toml` | App colours |

## Trips (from Fribourg gare)

| Destination | Ways to travel |
|---|---|
| BCF Arena | Bus 1, Train S1 (to Poya), Bike, Walk |
| Université de Fribourg – Pérolles | Bus 1/3/9, Bike, Walk |
| Cathédrale Saint-Nicolas | Bus 1/2/6, Bike, Walk |
| HFR Hôpital cantonal | Bus 2/6/11, Bike, Walk |
| Forum Fribourg | Bus 1, Bike, Walk |

## Where the data comes from (collected by students)

| Column | Source |
|---|---|
| bus/train time, stops, interval | SBB app / sbb.ch, weekday 10:00 |
| wait_min | half the time between two departures |
| walk / bike time | Google Maps (bike + 2 min to take and park it) |
| price_chf | Frimobil single ticket 1 zone: CHF 3.00; walk and bike free |
| greenery 0–10 | each team member rates it in the app (sidebar → *Team: rate greenery*, Google Maps link per route); the app uses the average |
| comfort 0–10 | 10 − 0.25 × walking min − 0.15 × waiting min − 3 if bike |
| stop coordinates | right-click on the stop in Google Maps |

To add a destination: add its rows to `routes.csv` and `route_legs.csv` (copy an existing route as example).
