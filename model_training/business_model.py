# MAIN MODEL: where should you open your business?
#   python model_training/business_model.py
#
# 1. train a model that predicts how many vehicles a camera sees
#    from the hour, the day, the weather and the location (what's nearby)
# 2. use it to predict a normal weekday / weekend at all 100 camera spots
# 3. score each spot for a type of business:
#    busy traffic (more people passing) + good opening hours + useful places nearby
# note: the model only knows these 100 camera spots, it can't guess a brand new street
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = DATA / "model"
PLACES_FILE = ROOT / "data_collection" / "camera_poi_pairs.csv"
CATS = ["school", "university", "mall", "office", "hospital", "station", "market", "nightlife"]
TIME_STUFF = ["hour", "day_of_week_num", "is_weekend", "rainfall", "temperature"]
PLACE_STUFF = [f"nearby_{c}_count" for c in CATS] + [f"nearest_{c}_m" for c in CATS] + ["latitude", "longitude"]
FEATURES = TIME_STUFF + PLACE_STUFF

# which places help which business (bigger number = matters more), and how long it usually opens
BUSINESSES = {
    "Coffee shop": {"places": {"office": 3, "university": 3, "station": 2, "school": 1, "mall": 1}, "hours": 10, "range": (6, 21)},
    "Restaurant": {"places": {"office": 2, "mall": 2, "market": 2, "university": 1, "station": 1, "nightlife": 1}, "hours": 11, "range": (6, 21)},
    "Convenience store": {"places": {"station": 3, "school": 2, "hospital": 2, "office": 1, "market": 1, "university": 1}, "hours": 16, "range": (6, 21)},
    "Pharmacy": {"places": {"hospital": 3, "school": 1, "market": 1, "station": 1}, "hours": 12, "range": (6, 21)},
    "Street food stall": {"places": {"market": 3, "school": 2, "station": 2, "office": 1}, "hours": 6, "range": (6, 21)},
    "Stationery / print shop": {"places": {"school": 3, "university": 3, "office": 1}, "hours": 10, "range": (6, 21)},
    "Bar / pub": {"places": {"nightlife": 3, "mall": 1, "university": 1}, "hours": 6, "range": (16, 21)},
}


def get_data():
    df = pd.read_parquet(DATA / "traffic_dataset.parquet")
    ok = df[df["is_usable"]].copy()
    ok["camera_id"] = ok["camera_id"].astype(str)
    return ok


def make_model():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=300, random_state=0)


def test_model(ok):
    # 3 honest tests: random images, a whole unseen day, and unseen camera spots
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import GroupKFold, train_test_split
    X, y = ok[FEATURES].astype(float), ok["total_vehicles"].astype(float)
    stuff = []

    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, random_state=0)
    guess = make_model().fit(Xa, ya).predict(Xb)
    stuff.append({"test": "random 20% of images", "r2": r2_score(yb, guess), "mae": mean_absolute_error(yb, guess),
                  "mae_if_we_just_guess_average": mean_absolute_error(yb, np.full(len(yb), ya.mean()))})

    last = (ok["date"] == ok["date"].max()).to_numpy()
    guess = make_model().fit(X[~last], y[~last]).predict(X[last])
    stuff.append({"test": "whole unseen day (Mon 31 Aug)", "r2": r2_score(y[last], guess),
                  "mae": mean_absolute_error(y[last], guess),
                  "mae_if_we_just_guess_average": mean_absolute_error(y[last], np.full(last.sum(), y[~last].mean()))})

    temp = []
    for a, b in GroupKFold(5).split(X, y, ok["camera_id"]):
        g = make_model().fit(X.iloc[a], y.iloc[a]).predict(X.iloc[b])
        temp.append((r2_score(y.iloc[b], g), mean_absolute_error(y.iloc[b], g),
                     mean_absolute_error(y.iloc[b], np.full(len(b), y.iloc[a].mean()))))
    temp = np.array(temp).mean(axis=0)
    stuff.append({"test": "unseen camera spots (5-fold)", "r2": temp[0], "mae": temp[1],
                  "mae_if_we_just_guess_average": temp[2]})
    return pd.DataFrame(stuff).round(3)


def importance(model, ok):
    from sklearn.inspection import permutation_importance
    pog = ok.sample(4000, random_state=0)
    thing = permutation_importance(model, pog[FEATURES].astype(float), pog["total_vehicles"].astype(float),
                                   n_repeats=3, random_state=0)
    return (pd.DataFrame({"feature": FEATURES, "importance": thing.importances_mean})
            .sort_values("importance", ascending=False).round(4))


def predict_week(model, ok):
    # a normal weekday + weekend day, dry and rainy, at every camera spot, 06:00-21:00
    # holiday: no holiday in our week, so we use the sunday pattern as a stand-in
    spots = ok.groupby("camera_id")[PLACE_STUFF].first()
    temps = ok.groupby("hour")["temperature"].median()
    stuff = []
    for day_type, days in [("weekday", [0, 1, 2, 3, 4]), ("weekend", [5, 6]), ("holiday", [6])]:
        for wx, mm in [("dry", 0.0), ("rain", 3.0)]:
            for d in days:
                for h in range(6, 22):
                    temp = spots.copy()
                    temp["hour"], temp["day_of_week_num"], temp["is_weekend"] = h, d, d >= 5
                    temp["rainfall"], temp["temperature"] = mm, temps.get(h, temps.median())
                    temp["predicted"] = model.predict(temp[FEATURES].astype(float))
                    temp["day_type"], temp["weather"] = day_type, wx
                    stuff.append(temp.reset_index()[["camera_id", "day_type", "weather", "hour", "predicted"]])
    yeet = pd.concat(stuff)
    yeet = yeet.groupby(["camera_id", "day_type", "weather", "hour"], as_index=False)["predicted"].mean()
    yeet["predicted"] = yeet["predicted"].clip(lower=0).round(2)
    return yeet


def best_hours(profile, length, lo=6, hi=21):
    # slide a window of `length` hours and keep the busiest one
    hrs = [h for h in range(lo, hi + 1) if h in profile.index]
    length = max(1, min(length, len(hrs)))
    best = None
    for i in range(len(hrs) - length + 1):
        pick = hrs[i: i + length]
        tot = profile.loc[pick].sum()
        if best is None or tot > best[2]:
            best = (pick[0], pick[-1] + 1, tot)
    return best


def rank_spots(pred, cams, pairs, kind, open_len=None, day_type="weekday", weather="dry", traffic_weight=0.5,
               places=None):
    info = BUSINESSES[kind]
    weights = places or info["places"]
    lo, hi = info["range"]
    open_len = open_len or info["hours"]
    # day_type / weather can be 1 option or a list -> average of the picked ones
    days = [day_type] if isinstance(day_type, str) else list(day_type)
    wxs = [weather] if isinstance(weather, str) else list(weather)
    p = pred[pred["day_type"].isin(days) & pred["weather"].isin(wxs)]
    p = p.groupby(["camera_id", "hour"], as_index=False)["predicted"].mean()
    stuff = []
    for cam, temp in p.groupby("camera_id"):
        prof = temp.set_index("hour")["predicted"]
        start, end, tot = best_hours(prof, open_len, lo, hi)
        stuff.append({"camera_id": cam, "open_from": start, "open_to": end, "vehicles_per_hour": tot / (end - start)})
    thing = pd.DataFrame(stuff).merge(cams, on="camera_id", how="left")
    if "location" in thing:
        thing["location_en"] = thing["location_en"].fillna(thing["location"])   # a few cameras only have a thai name

    # place score: weighted count of useful places within 500 m (log so 50 offices != 50x better)
    pts = sum(w * np.log1p(thing[f"nearby_{c}_count"].fillna(0)) for c, w in weights.items())
    thing["place_points"] = pts
    thing["traffic_score"] = (thing["vehicles_per_hour"].rank(pct=True) * 100).round(1)
    thing["place_score"] = (thing["place_points"].rank(pct=True) * 100).round(1)
    thing["score"] = (traffic_weight * thing["traffic_score"] + (1 - traffic_weight) * thing["place_score"]).round(1)

    # closest useful places, to show why a spot is good
    good = pairs[pairs["category"].isin([c for c, w in weights.items() if w > 0])]
    good = good.sort_values("distance_m").groupby("camera_id").head(3)
    near = good.groupby("camera_id").apply(
        lambda g: "; ".join(f"{r.display_name} ({r.category}, {int(r.distance_m)} m)" for r in g.itertuples()),
        include_groups=False)
    thing["useful_places_nearby"] = thing["camera_id"].map(near).fillna("none within 500 m")
    return thing.sort_values("score", ascending=False).reset_index(drop=True)


def load_pairs():
    pairs = pd.read_csv(PLACES_FILE)
    pairs["camera_id"] = pairs["camera_id"].astype(str)
    return pairs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ok = get_data()
    print(f"training on {len(ok)} images from {ok['camera_id'].nunique()} cameras")

    scores = test_model(ok)
    scores.to_csv(OUT / "model_scores.csv", index=False)
    print(scores.to_string(index=False))

    model = make_model().fit(ok[FEATURES].astype(float), ok["total_vehicles"].astype(float))
    imp = importance(model, ok)
    imp.to_csv(OUT / "feature_importance.csv", index=False)

    pred = predict_week(model, ok)
    pred.to_csv(OUT / "predicted_traffic.csv", index=False)

    cams = pd.read_csv(DATA / "cameras.csv", dtype={"camera_id": str})
    pairs = load_pairs()
    tops, summary = [], {}
    for kind in BUSINESSES:
        r = rank_spots(pred, cams, pairs, kind)
        tops.append(r.head(10).assign(business=kind))
        top = r.iloc[0]
        summary[kind] = {"best_spot": f"{top['camera_id']} {top['location_en']}", "score": float(top["score"]),
                         "open": f"{int(top['open_from']):02d}:00-{int(top['open_to']):02d}:00"}
    cols = ["business", "camera_id", "location_en", "score", "traffic_score", "place_score",
            "open_from", "open_to", "vehicles_per_hour", "useful_places_nearby"]
    pd.concat(tops)[cols].to_csv(OUT / "business_top10.csv", index=False, encoding="utf-8-sig")

    results = {"tests": scores.to_dict("records"), "top_features": imp.head(6).to_dict("records"),
               "best_spot_per_business": summary}
    (OUT / "model_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
