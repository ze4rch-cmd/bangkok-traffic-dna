# all the website pages, 1 function = 1 page (menu is in app.py)
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from tools import (AMBER, CATEGORIES, CATEGORY_COLORS, COUNT_COLS, DIV_SCALE, GREY, MODEL, NAVY, PICS, RED, ROOT,
                             SEQ_SCALE, TEAL, VALIDATION, VEHICLE_COLORS, WEATHER_COLORS, WEATHER_ORDER,
                             WEEK_COLORS, camera_map, day_hour_heat, filtered_data, load_cameras, load_dataset,
                             load_findings, load_pairs, load_pois, load_prediction, load_table, map_layout, shares, show, style, week_label)


from model_training.business_model import BUSINESSES, rank_spots


def pct(x):
    return f"{x * 100:+.0f}%"


# ================================================================ Overview
def overview():
    st.title("Bangkok Traffic DNA")
    st.markdown("#### What shapes traffic at 100 Bangkok CCTV cameras — time, weather, day of week, "
                "holidays and what is nearby")
    st.caption("61,319 CCTV snapshots (25–31 Aug 2026, 06:00–21:00) → YOLO vehicle counts → merged with "
               "Open-Meteo weather, a scraped Thai holiday calendar and OpenStreetMap points of interest.")
    df, cams, ds = filtered_data(), load_cameras(), load_findings()["dataset"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Images collected", f"{ds['images_total']:,}")
    c2.metric("Usable images", f"{len(df):,}", help="After removing blank, frozen, test-pattern frames and filters")
    c3.metric("Cameras", f"{df['camera_id'].nunique()}")
    c4.metric("Vehicle detections", f"{int(df['total_vehicles'].sum()):,}",
              help="Sum over all images. The same car appears in many snapshots, so this is NOT unique vehicles.")
    c5.metric("Avg vehicles / image", f"{df['total_vehicles'].mean():.1f}")

    left, right = st.columns([1.35, 1])
    with left:
        st.markdown("##### Where the cameras are")
        pog = df.groupby("camera_id").agg(mean_vehicles=("total_vehicles", "mean")).reset_index()
        m = cams[["camera_id", "location_en", "latitude", "longitude", "dominant_area_type"]].merge(pog, on="camera_id")
        m["mean_vehicles"] = m["mean_vehicles"].round(1)
        show(camera_map(m, "mean_vehicles", "mean_vehicles", ["camera_id", "mean_vehicles", "dominant_area_type"], 470))
        st.caption("Colour and size = average visible vehicles per image (raw counts — cameras see different road "
                   "areas, so later pages use camera-normalised density).")
    with right:
        st.markdown("##### Vehicle mix")
        temp = df[COUNT_COLS].sum().rename(lambda s: s.replace("_count", ""))
        fig = px.pie(values=temp.values, names=temp.index, hole=0.55, color=temp.index, color_discrete_map=VEHICLE_COLORS)
        fig.update_traces(textinfo="label+percent", sort=False)
        show(style(fig, height=300, legend=False))
        st.caption("Motorcycles are likely under-counted: they are small in 352×288 images (see Data Quality page).")
        hourly = df.groupby(["hour", "is_weekend"])["relative_density"].mean().reset_index()
        hourly["week"] = week_label(hourly["is_weekend"])
        fig = px.line(hourly, x="hour", y="relative_density", color="week", markers=True, color_discrete_map=WEEK_COLORS,
                      labels={"relative_density": "Relative density", "hour": "Hour"})
        fig.add_hline(y=1, line_dash="dot", line_color=GREY)
        show(style(fig, height=250))

    st.markdown("##### Busiest observed periods")
    top = df.groupby(["date", "hour"])["relative_density"].mean().sort_values(ascending=False).head(8).reset_index()
    top["when"] = top.apply(lambda r: f"{pd.Timestamp(r['date']):%a %d %b} · {int(r['hour']):02d}:00", axis=1)
    fig = px.bar(top, x="relative_density", y="when", orientation="h", color_discrete_sequence=[TEAL],
                 labels={"relative_density": "Mean relative density (1.0 = normal for each camera)", "when": ""})
    fig.update_yaxes(autorange="reversed", type="category")
    show(style(fig, height=300, legend=False))

    with st.expander("How to read this dashboard"):
        st.markdown("""
- **CCTV snapshots measure how many vehicles are visible**, not speed, flow or travel time.
- **Relative density** = vehicles in an image ÷ that camera's own median daytime count. 1.0 is a normal
  moment *for that camera*; 1.5 means 50% more vehicles than usual.
- **Traffic index** = percentile (0–100) of an image within its own camera.
- All numbers come from one week (25–31 Aug 2026). Patterns describe this week, not Bangkok in general.
""")


# ================================================================ Business finder (main model)
def business_finder():
    st.title("Where should you open your business?")
    st.caption("Our main model. It predicts how busy each of the 100 camera spots is at every hour, then ranks "
               "the spots for your type of business: more passing traffic = more possible customers, the best "
               "opening hours, and useful places within 500 m (schools, offices, stations, hospitals...).")
    pred, cams, pairs = load_prediction(), load_cameras(), load_pairs()

    c1, c2, c3 = st.columns([1.3, 1, 1])
    kind = c1.selectbox("Type of business", list(BUSINESSES))
    days = c2.multiselect("Days", ["weekday", "weekend", "holiday"], default=["weekday"], format_func=str.capitalize,
                          help="Pick 1 or more, the model averages them")
    wx = c3.multiselect("Weather", ["dry", "rain"], default=["dry"], format_func=str.capitalize,
                        help="Pick 1 or both, the model averages them")
    days = days or ["weekday", "weekend", "holiday"]   # nothing picked = all of them
    wx = wx or ["dry", "rain"]
    if "holiday" in days:
        st.caption("Holiday: no holiday fell in our CCTV week, so the model uses the Sunday pattern as a stand-in.")
    info = BUSINESSES[kind]
    c1, c2 = st.columns(2)
    open_len = c1.slider("Hours open per day", 3, 16, info["hours"], key=f"len_{kind}")
    tw = c2.slider("What matters more?  traffic  ←→  nearby places", 0, 100, 50, key="tw",
                   help="0 = only nearby places count, 100 = only traffic counts") / 100
    with st.expander("Change how much each nearby place would help this business"):
        cols = st.columns(4)
        weights = {cat: cols[i % 4].slider(cat, 0, 3, info["places"].get(cat, 0), key=f"w_{kind}_{cat}",
                                           help="0 = doesn't help, 3 = helps a lot")
                   for i, cat in enumerate(CATEGORIES)}
    if not any(weights.values()):
        weights = info["places"]

    pog = rank_spots(pred, cams, pairs, kind, open_len, days, wx, tw, weights)
    pog["rank"] = range(1, len(pog) + 1)
    best = pog.iloc[0]
    st.markdown("##### Best spot")
    a, b, c, d = st.columns([1.9, 0.7, 1, 1.6])
    a.metric("Location", f"{best['camera_id']} · {str(best['location_en'])[:34]}")
    b.metric("Score (0-100)", f"{best['score']:.0f}")
    c.metric("Open", f"{int(best['open_from']):02d}:00–{int(best['open_to']):02d}:00")
    d.metric("Average vehicles passing / snapshot", f"{best['vehicles_per_hour']:.1f}",
             help="Predicted vehicles visible in a camera snapshot, averaged over the opening hours")
    st.success(f"**Why here:** busier than {best['traffic_score']:.0f}% of spots during those hours, and more useful "
               f"places nearby than {best['place_score']:.0f}% of spots. Closest: {best['useful_places_nearby']}.")

    left, right = st.columns([1.2, 1])
    with right:   # table first, so the map knows which row is picked
        st.markdown("##### Top 20 · click a row to see it on the map")
        top = pog.head(20).copy()
        top["hours"] = top.apply(lambda r: f"{int(r['open_from']):02d}–{int(r['open_to']):02d}", axis=1)
        pick = st.dataframe(
            top[["rank", "camera_id", "location_en", "score", "hours", "vehicles_per_hour"]].rename(
                columns={"location_en": "location", "vehicles_per_hour": "avg vehicles"}).round(1),
            hide_index=True, width="stretch", height=420, on_select="rerun", selection_mode="single-row",
            key=f"top_{kind}")
        rows = pick.selection.rows if pick is not None else []
        row = top.iloc[rows[0]] if rows else best
    with left:
        st.markdown(f"##### All 100 spots · highlighted: #{int(row['rank'])} {row['camera_id']}")
        fig = camera_map(pog, "score", "score", ["camera_id", "rank", "score", "open_from", "open_to"], 470)
        fig.add_trace(go.Scattermap(
            lat=[row["latitude"]], lon=[row["longitude"]], mode="markers+text",
            marker=dict(size=26, color=RED, opacity=0.9), text=[f"#{int(row['rank'])}"],
            textposition="top right", textfont=dict(size=16, color=RED), showlegend=False,
            hovertemplate=f"#{int(row['rank'])} · {row['camera_id']} · {str(row['location_en'])[:40]}<extra></extra>"))
        show(fig)

    st.markdown(f"##### Look closer: #{int(row['rank'])} · {row['camera_id']} · {str(row['location_en'])[:50]}")
    c1, c2 = st.columns([1.3, 1])
    with c1:
        temp = (pred[(pred["camera_id"] == row["camera_id"]) & pred["weather"].isin(wx)]
                .groupby(["day_type", "hour"], as_index=False)["predicted"].mean())
        fig = px.line(temp, x="hour", y="predicted", color="day_type", markers=True,
                      color_discrete_map={"weekday": TEAL, "weekend": AMBER, "holiday": "#9C6ADE"},
                      labels={"predicted": "Predicted vehicles per snapshot", "hour": "Hour"},
                      title="Predicted traffic through the day")
        fig.add_vrect(x0=row["open_from"] - 0.5, x1=row["open_to"] - 0.5, fillcolor=TEAL, opacity=0.1, line_width=0,
                      annotation_text="suggested opening hours", annotation_position="top left")
        show(style(fig, height=340))
    with c2:
        near = pd.DataFrame({"place": CATEGORIES, "within 500 m": [int(row[f"nearby_{c}_count"]) for c in CATEGORIES]})
        near["helps this business"] = near["place"].map(lambda c: "yes" if weights.get(c, 0) > 0 else "no")
        fig = px.bar(near, x="within 500 m", y="place", orientation="h", color="helps this business",
                     color_discrete_map={"yes": TEAL, "no": "#C9D3DA"}, title="What's nearby")
        show(style(fig, height=340))
    st.caption(f"Useful places closest to this spot: {row['useful_places_nearby']}")

    with st.expander("How good is the prediction model?"):
        sc = pd.read_csv(MODEL / "model_scores.csv")
        st.dataframe(sc.rename(columns={"r2": "R²", "mae": "average error (vehicles)",
                                        "mae_if_we_just_guess_average": "error if we just guessed the average"}),
                     hide_index=True, width="stretch")
        imp = pd.read_csv(MODEL / "feature_importance.csv").head(8)
        fig = px.bar(imp, x="importance", y="feature", orientation="h", color_discrete_sequence=[TEAL],
                     title="What the model uses most")
        fig.update_yaxes(autorange="reversed")
        show(style(fig, height=300, legend=False))
        st.markdown("""
- The model is a gradient-boosting regressor (scikit-learn) trained on 60,232 usable snapshots: hour, day,
  rain, temperature and what is near each camera.
- It predicts a **whole unseen day** well (Monday 31 Aug held out: R² ≈ 0.56), so the hourly patterns are reliable
  for these 100 spots.
- It **cannot** predict a brand-new street (unseen cameras: R² ≈ 0), so it only ranks the 100 camera spots.
- Cars passing are not the same as people walking in: treat the score as a first filter before visiting the spot.
""")


# ================================================================ 1. Traffic conditions
def traffic_conditions():
    st.title("1 · Traffic conditions")
    st.caption("When and where Bangkok roads look busiest — measured as visible vehicles in CCTV snapshots.")
    df = filtered_data()
    metric = st.radio("Measure", ["relative_density", "total_vehicles"], horizontal=True,
                      format_func={"relative_density": "Relative density (camera-normalised)",
                                   "total_vehicles": "Raw vehicles per image"}.get)
    c1, c2 = st.columns([1.2, 1])
    with c1:
        hourly = df.groupby("hour")[metric].mean().reset_index()
        fig = px.area(hourly, x="hour", y=metric, labels={metric: metric.replace("_", " "), "hour": "Hour of day"},
                      color_discrete_sequence=[TEAL], title="Average through the day")
        show(style(fig, legend=False))
    with c2:
        fig = px.imshow(day_hour_heat(df, metric), aspect="auto", color_continuous_scale=SEQ_SCALE,
                        title="Day × hour heatmap", labels=dict(color=metric.replace("_", " "), x="Hour", y=""))
        show(style(fig, legend=False))

    st.markdown("##### Rush hours (weekdays)")
    stuff = df[~df["is_weekend"]].groupby("hour")["relative_density"].mean()
    if len(stuff):
        a, b, c = st.columns(3)
        if len(stuff.loc[6:11]):
            am = stuff.loc[6:11].idxmax()
            a.metric("Morning peak", f"{am:02d}:00", f"{(stuff[am] - 1) * 100:+.0f}% vs normal")
        if len(stuff.loc[12:21]):
            pm = stuff.loc[12:21].idxmax()
            b.metric("Afternoon / evening peak", f"{pm:02d}:00", f"{(stuff[pm] - 1) * 100:+.0f}% vs normal")
        c.metric("Quietest daytime hour", f"{stuff.loc[6:18].idxmin():02d}:00", f"{(stuff.loc[6:18].min() - 1) * 100:+.0f}% vs normal")
        st.caption("“vs normal” compares with each camera's own median daytime count. Morning 07:15–08:45 has many "
                   "blank frames (system outage), so the morning peak is measured on fewer images.")

    st.markdown("##### Busiest and quietest cameras")
    pog = (df.groupby(["camera_id", "camera_name"])
               .agg(median_vehicles=("total_vehicles", "median"), mean_vehicles=("total_vehicles", "mean"),
                    images=("image_id", "size"))
               .reset_index().sort_values("median_vehicles", ascending=False))
    pog["label"] = pog["camera_id"] + " · " + pog["camera_name"].str.slice(0, 40)
    k = st.slider("Show top / bottom", 5, 20, 10)
    c1, c2 = st.columns(2)
    for col, idk, title in [(c1, pog.head(k), "Most visible vehicles (median per image)"),
                             (c2, pog.tail(k).iloc[::-1], "Fewest visible vehicles")]:
        fig = px.bar(idk, x="median_vehicles", y="label", orientation="h", color_discrete_sequence=[TEAL],
                     hover_data=["mean_vehicles", "images"], title=title,
                     labels={"median_vehicles": "Median vehicles", "label": ""})
        fig.update_yaxes(autorange="reversed")
        with col:
            show(style(fig, height=60 + 28 * k, legend=False))
    st.caption("Raw counts depend on how much road each camera sees. Use them to rank *views*, "
               "and relative density to compare *patterns*.")

    st.markdown("##### Vehicle composition by hour")
    fig = px.bar(shares(df, "hour"), x="hour", y="share", color="vehicle", color_discrete_map=VEHICLE_COLORS,
                 labels={"share": "Share of detections", "hour": "Hour"})
    show(style(fig, height=320))

    st.markdown("##### Camera drill-down")
    cam_id = st.selectbox("Camera", pog["label"].tolist()).split(" · ")[0]
    fig = px.scatter(df[df["camera_id"] == cam_id], x="timestamp", y="total_vehicles", color="weather_condition",
                     opacity=0.75, labels={"total_vehicles": "Vehicles", "timestamp": ""},
                     title="Every usable snapshot of this camera")
    show(style(fig, height=300))
    example = PICS / f"{cam_id}.jpg"
    if example.exists():
        st.image(str(example), caption="Example YOLO detections for this camera", width=520)


# ================================================================ 2. Weather
def matched(frame, value):
    # rainy minus dry inside the same camera x hour x weekday/weekend cell
    f = frame[frame["is_raining"].notna()]
    cell = f.groupby(["camera_id", "hour", "is_weekend", "is_raining"])[value].mean().unstack("is_raining")
    cell = cell.dropna().rename(columns={1.0: "rainy", 0.0: "dry"})
    if "rainy" not in cell or "dry" not in cell:
        return pd.DataFrame(columns=["camera_id", "rainy", "dry", "diff"])
    cell["diff"] = cell["rainy"] - cell["dry"]
    return cell.reset_index()


def weather():
    st.title("2 · Weather impact")
    st.caption("Hourly Open-Meteo weather matched to every snapshot. Rain = ≥0.5 mm in the hour of the photo; "
               "dry = <0.1 mm; 0.1–0.5 mm is 'drizzle' and left out of rain-vs-dry tests.")
    df = filtered_data()
    day = df[df["light_condition"] != "night"]

    st.markdown("##### Fair comparison: rainy vs dry at the same camera and the same hour")
    thing, moto, conf = matched(day, "relative_density"), matched(day, "motorcycle_ratio"), matched(day, "mean_confidence")
    if len(thing) < 10:
        st.warning("Too few camera-hours with both rainy and dry images under these filters.")
    else:
        boots = np.random.default_rng(0).choice(thing["diff"].to_numpy(), size=(2000, len(thing))).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        c1, c2, c3 = st.columns(3)
        c1.metric("Change in visible traffic when raining", f"{thing['diff'].mean() * 100:+.1f} pts",
                  help="Difference in relative density (percentage points of a camera's normal level)")
        c1.caption(f"95% CI {lo * 100:+.1f} to {hi * 100:+.1f} pts · {len(thing)} matched camera-hours")
        c2.metric("Change in motorcycle share", f"{moto['diff'].mean() * 100:+.1f} pts" if len(moto) else "–")
        c3.metric("Change in YOLO confidence", f"{conf['diff'].mean():+.3f}" if len(conf) else "–",
                  help="Lower confidence in rain would hint that the detector struggles, not that traffic changed")
        verdict = ("no clear difference" if lo < 0 < hi else
                   "more vehicles visible when raining" if lo > 0 else "fewer vehicles visible when raining")
        st.info(f"**Reading:** with time of day and location held fixed, this week shows **{verdict}**. "
                "Rain may also hide vehicles from the camera (spray, glare, wet lens).")
        fig = px.histogram(thing, x="diff", nbins=40, color_discrete_sequence=[TEAL], title="Distribution of matched differences",
                           labels={"diff": "Rainy − dry relative density (per camera-hour)"})
        fig.add_vline(x=0, line_color=GREY, line_dash="dot")
        fig.add_vline(x=thing["diff"].mean(), line_color=AMBER)
        show(style(fig, height=300, legend=False))

    c1, c2 = st.columns(2)
    with c1:
        by = (day.groupby("weather_condition").agg(relative_density=("relative_density", "mean"), images=("image_id", "size"))
              .reindex(WEATHER_ORDER).dropna().reset_index())
        fig = px.bar(by, x="weather_condition", y="relative_density", color="weather_condition", text="images",
                     color_discrete_map=WEATHER_COLORS, title="Average relative density by weather (unmatched)",
                     labels={"relative_density": "Relative density", "weather_condition": ""})
        fig.update_traces(texttemplate="n=%{text}", textposition="outside")
        fig.add_hline(y=1, line_dash="dot", line_color=GREY)
        show(style(fig, legend=False))
    with c2:
        temp = shares(day[day["weather_condition"].isin(WEATHER_ORDER)], "weather_condition")
        fig = px.bar(temp, x="weather_condition", y="share", color="vehicle", title="Vehicle mix by weather",
                     color_discrete_map=VEHICLE_COLORS, category_orders={"weather_condition": WEATHER_ORDER},
                     labels={"weather_condition": "", "share": "Share of detections"})
        show(style(fig))

    c1, c2 = st.columns(2)
    with c1:
        h = day[day["is_raining"].notna()].copy()
        h["weather"] = h["is_raining"].map({1.0: "Rain", 0.0: "Dry"})
        bruh = h.groupby(["hour", "weather"])["relative_density"].mean().reset_index()
        fig = px.line(bruh, x="hour", y="relative_density", color="weather", markers=True, title="Hourly profile: rain vs dry",
                      color_discrete_map={"Rain": "#2B6E9E", "Dry": "#E8B04B"}, labels={"relative_density": "Relative density"})
        show(style(fig))
    with c2:
        smol = day.dropna(subset=["rainfall"]).sample(min(4000, len(day)), random_state=0)
        fig = px.scatter(smol, x="rainfall", y="relative_density", opacity=0.25, trendline="lowess",
                         color_discrete_sequence=[TEAL], title="Rainfall vs visible traffic (sample of 4,000 images)",
                         labels={"rainfall": "Rain in that hour (mm)", "relative_density": "Relative density"})
        show(style(fig, legend=False))

    st.markdown("##### Rain works differently at different times of day (full week, matched)")
    per = load_table("rain_effect_by_period.csv")
    order = ["early_morning", "morning_rush", "midday", "evening_rush"]
    per["time_period"] = pd.Categorical(per["time_period"], order, ordered=True)
    per = per.sort_values("time_period")
    fig = px.scatter(per, x="time_period", y="mean", error_y=per["ci_high"] - per["mean"],
                     error_y_minus=per["mean"] - per["ci_low"], hover_data=["count"], color_discrete_sequence=[TEAL],
                     labels={"mean": "Rainy − dry relative density", "time_period": ""})
    fig.update_traces(marker=dict(size=14))
    fig.add_hline(y=0, line_dash="dot", line_color=GREY)
    show(style(fig, height=320, legend=False))
    st.caption("Dots = mean matched difference, bars = 95% bootstrap CI. Morning rush (07–10h): more vehicles visible "
               "in rain; evening rush (16–19h): fewer. Possible reasons (switching to cars in the morning, delaying the "
               "trip home, or the detector struggling at wet dusk) cannot be separated with snapshot data.")

    st.markdown("##### Which locations change most in rain?")
    if len(thing):
        cam = thing.groupby("camera_id")["diff"].agg(["mean", "count"]).reset_index()
        cam = cam[cam["count"] >= 3].merge(df.drop_duplicates("camera_id")[["camera_id", "camera_name", "dominant_area_type"]],
                                           on="camera_id").sort_values("mean")
        lol = pd.concat([cam.head(8), cam.tail(8)])
        lol["label"] = lol["camera_id"] + " · " + lol["camera_name"].str.slice(0, 38)
        fig = px.bar(lol, x="mean", y="label", orientation="h", color="mean", color_continuous_midpoint=0,
                     color_continuous_scale=["#2B6E9E", "#EEE", "#D1495B"], hover_data=["count", "dominant_area_type"],
                     labels={"mean": "Rainy − dry relative density", "label": ""})
        show(style(fig, height=520, legend=False))
        st.caption("Per-camera effects rest on few matched hours (count ≥ 3) — treat single cameras as anecdotes.")

    f = load_findings()["2_weather"]
    with st.expander("Full-week statistics (all cameras, no filters)"):
        st.json({k: f[k] for k in ["relative_density", "motorcycle_ratio", "mean_confidence", "hour_share_by_condition"]})


# ================================================================ 3. Day of week
def day_of_week():
    st.title("3 · Day of week")
    st.warning("The dataset covers exactly one week (Tue 25 – Mon 31 Aug 2026), so each weekday appears **once**. "
               "A day can look busy because of that day's weather or events, not because of the weekday itself. "
               "Thursday 27 Aug also lost most of its morning images to a camera-system outage.")
    df = filtered_data()
    day = df[df["hour"].between(7, 18)]
    by = (day.groupby("day_of_week", observed=True)
          .agg(relative_density=("relative_density", "mean"), images=("image_id", "size"),
               rain_share=("is_raining", "mean")).reset_index())
    by["date"] = by["day_of_week"].map(df.drop_duplicates("day_of_week").set_index("day_of_week")["date"].astype(str).to_dict())
    by["kind"] = week_label(by["day_of_week"].isin(["Saturday", "Sunday"]))

    c1, c2 = st.columns([1.2, 1])
    with c1:
        fig = px.bar(by, x="day_of_week", y="relative_density", color="kind", color_discrete_map=WEEK_COLORS,
                     hover_data=["date", "images", "rain_share"], title="Average relative density, 07:00–18:59",
                     labels={"relative_density": "Relative density", "day_of_week": ""})
        fig.add_hline(y=1, line_dash="dot", line_color=GREY)
        show(style(fig))
    with c2:
        bruh = df.assign(kind=week_label(df["is_weekend"])).groupby(["hour", "kind"])["relative_density"].mean().reset_index()
        fig = px.line(bruh, x="hour", y="relative_density", color="kind", markers=True, color_discrete_map=WEEK_COLORS,
                      title="Weekday vs weekend through the day", labels={"relative_density": "Relative density"})
        fig.add_hline(y=1, line_dash="dot", line_color=GREY)
        show(style(fig))

    fig = px.imshow(day_hour_heat(df, "relative_density"), aspect="auto", color_continuous_scale=SEQ_SCALE,
                    title="Day × hour — where the peaks move", labels=dict(color="Relative density", x="Hour", y=""))
    show(style(fig, height=330))

    c1, c2 = st.columns(2)
    with c1:
        okk = df.groupby(["day_of_week", "hour"], observed=True)["relative_density"].mean().reset_index()
        am = okk[okk["hour"] <= 11].loc[lambda d: d.groupby("day_of_week", observed=True)["relative_density"].idxmax()]
        pm = okk[okk["hour"] >= 12].loc[lambda d: d.groupby("day_of_week", observed=True)["relative_density"].idxmax()]
        table = am[["day_of_week", "hour"]].rename(columns={"hour": "morning peak"}).merge(
            pm[["day_of_week", "hour"]].rename(columns={"hour": "afternoon/evening peak"}), on="day_of_week")
        st.markdown("##### Does the rush hour move?")
        st.dataframe(table, hide_index=True, width="stretch")
    with c2:
        fig = px.bar(shares(day, "day_of_week"), x="day_of_week", y="share", color="vehicle",
                     color_discrete_map=VEHICLE_COLORS, title="Vehicle mix by day", labels={"day_of_week": "", "share": "Share"})
        show(style(fig))

    st.markdown("##### Friday vs Monday")
    yeet = (df[df["day_of_week"].astype(str).isin(["Monday", "Friday"])]
          .groupby(["hour", "day_of_week"], observed=True)["relative_density"].mean().reset_index())
    if yeet["day_of_week"].nunique() == 2:
        fig = px.line(yeet, x="hour", y="relative_density", color="day_of_week", markers=True,
                      color_discrete_map={"Monday": TEAL, "Friday": RED}, labels={"relative_density": "Relative density"})
        show(style(fig, height=300))
        st.caption("Monday 31 Aug was also the last day of the month (a common payday) — read single days carefully.")


# ================================================================ 4. Holidays
def holidays():
    st.title("4 · Holidays and special days")
    f = load_findings()["4_holidays"]
    cal = load_table("holiday_calendar.csv")
    cal["date"] = pd.to_datetime(cal["date"])
    st.error(f"**No holiday falls inside the CCTV window ({f['window'][0]} → {f['window'][1]}).** "
             f"Images on a holiday: **{f['images_on_holidays']}**. A holiday-vs-normal comparison is therefore not "
             "possible with this dataset, and this page reports that instead of inventing one.")

    before, after = f["nearest_before"][0], f["nearest_after"][0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Holidays scraped for 2026", f"{len(cal)}", help="officeholidays.com, Requests + BeautifulSoup")
    c2.metric("Nearest public holiday before", before["date"], before["holiday_name"], delta_color="off")
    c3.metric("Nearest public holiday after", after["date"], after["holiday_name"], delta_color="off")

    st.markdown("##### 2026 holiday calendar vs the CCTV observation week")
    colors = {"public": RED, "government_only": AMBER, "regional": GREY, "observance": "#9CC7D9"}
    fig = go.Figure()
    for kind, idk in cal.groupby("holiday_type"):
        fig.add_trace(go.Scatter(x=idk["date"], y=[kind.replace("_", " ")] * len(idk), mode="markers",
                                 marker=dict(size=13, color=colors.get(kind, NAVY), line=dict(color="white", width=1)),
                                 name=kind.replace("_", " "), text=idk["holiday_name"],
                                 hovertemplate="%{text}<br>%{x|%a %d %b}<extra></extra>"))
    fig.add_vrect(x0="2026-08-25", x1="2026-09-01", fillcolor=TEAL, opacity=0.18, line_width=0,
                  annotation_text="CCTV week", annotation_position="top left")
    show(style(fig, height=300))
    st.dataframe(cal[["date", "holiday_name", "holiday_type", "source_type", "comment"]].assign(
        date=lambda d: d["date"].dt.strftime("%a %d %b %Y")), hide_index=True, width="stretch", height=300)

    days_after = (pd.Timestamp(f["window"][0]) - pd.Timestamp(before["date"])).days
    days_before = (pd.Timestamp(after["date"]) - pd.Timestamp(f["window"][1])).days
    st.markdown("##### What the week does contain")
    st.markdown(f"""
- The week starts **{days_after} days after** the Queen Mother's Birthday / Mother's Day (12 Aug) and ends
  **{days_before} days before** the next public holiday — a "normal" week, far from any long weekend.
- **Monday 31 Aug** is the last day of the month, a common payday in Thailand. With a single Monday it cannot
  be separated from ordinary Monday traffic.
- **Thursday 27 Aug** morning: most cameras sent blank frames during the morning rush (see Data Quality).
- Schools and universities were in term, so school-area results reflect normal school days.
""")
    st.info("**How to answer the holiday question properly:** collect CCTV snapshots across a holiday such as "
            "13 Oct 2026 or the 5 Dec long weekend, plus a normal week before and after. The holiday scraper and the "
            "pipeline already handle that — only the images are missing.")


# ================================================================ 5. Surroundings (OSM)
def surroundings():
    st.title("5 · Surrounding infrastructure")
    st.caption("Points of interest from OpenStreetMap within 500 m of each camera. A camera can be near several "
               "kinds of place at once. OSM coverage is good in central Bangkok but not complete — especially offices.")
    df, cams, pois = filtered_data(), load_cameras(), load_pois()

    st.markdown("##### Cameras and nearby places")
    show_cats = st.multiselect("Show places", CATEGORIES, default=["school", "mall", "station", "hospital"])
    fig = go.Figure()
    for cat in show_cats:
        p = pois[pois["category"] == cat]
        fig.add_trace(go.Scattermap(lat=p["latitude"], lon=p["longitude"], mode="markers", name=cat,
                                    marker=dict(size=7, color=CATEGORY_COLORS[cat], opacity=0.75),
                                    text=p["display_name"], hovertemplate="%{text}<extra>" + cat + "</extra>"))
    camz = cams[cams["camera_id"].isin(df["camera_id"].unique())]
    fig.add_trace(go.Scattermap(lat=camz["latitude"], lon=camz["longitude"], mode="markers", name="CCTV camera",
                                marker=dict(size=13, color=NAVY),
                                text=camz["camera_id"] + " · " + camz["location_en"].fillna("") + "<br>type: "
                                + camz["dominant_area_type"].fillna(""), hovertemplate="%{text}<extra></extra>"))
    show(map_layout(fig, 560, zoom=11.3))

    c1, c2 = st.columns(2)
    with c1:
        counts = pd.DataFrame({"category": CATEGORIES, "cameras near": [int(cams[f"near_{c}"].sum()) for c in CATEGORIES]})
        fig = px.bar(counts, x="category", y="cameras near", color="category", color_discrete_map=CATEGORY_COLORS,
                     text="cameras near", title="How many of the 100 cameras have each place type within 500 m")
        show(style(fig, legend=False))
    with c2:
        dom = cams["dominant_area_type"].value_counts().rename_axis("dominant_area_type").reset_index(name="cameras")
        fig = px.bar(dom, x="dominant_area_type", y="cameras", color="dominant_area_type",
                     color_discrete_map={**CATEGORY_COLORS, "mixed": GREY}, title="Dominant area type per camera",
                     labels={"dominant_area_type": ""})
        show(style(fig, legend=False))
        st.caption("Dominant type = the place category with the most POIs relative to an average camera (≥1.5×); else 'mixed'.")

    st.markdown("##### Hourly traffic shape near each kind of place")
    pick = st.multiselect("Compare", CATEGORIES, default=["school", "mall", "office", "nightlife"], key="prof")
    week = st.radio("Days", ["Weekday", "Weekend"], horizontal=True)
    sub = df[df["is_weekend"] == (week == "Weekend")]
    groups = [(cat, sub[sub[f"near_{cat}"]]) for cat in pick] + [("all cameras", sub)]
    bruh = pd.concat([g.groupby("hour")["relative_density"].mean().reset_index().assign(group=name) for name, g in groups])
    fig = px.line(bruh, x="hour", y="relative_density", color="group", color_discrete_map=CATEGORY_COLORS, markers=True,
                  labels={"relative_density": "Relative density"})
    fig.add_hline(y=1, line_dash="dot", line_color=GREY)
    show(style(fig, height=380))

    st.markdown("##### Near vs not near: camera-level comparison (full week)")
    temp = load_table("infrastructure_comparison.csv")
    names = {"weekend_ratio": "Weekend ÷ weekday traffic", "morning_peak_ratio": "Morning peak ÷ midday",
             "evening_peak_ratio": "Evening peak ÷ midday", "late_evening_ratio": "19–21h ÷ midday",
             "motorcycle_share": "Motorcycle share", "heavy_share": "Bus + truck share"}
    metric = st.selectbox("Measure", list(names), format_func=names.get)
    idk = temp[temp["metric"] == metric]
    tempt = idk.melt(id_vars=["category", "mann_whitney_p", "cameras_near"], value_vars=["median_near", "median_not_near"],
                     var_name="group", value_name="median")
    tempt["group"] = tempt["group"].map({"median_near": "near", "median_not_near": "not near"})
    fig = px.bar(tempt, x="category", y="median", color="group", barmode="group",
                 color_discrete_map={"near": TEAL, "not near": "#C9D3DA"}, hover_data=["mann_whitney_p", "cameras_near"],
                 labels={"median": names[metric] + " (median camera)", "category": ""})
    show(style(fig, height=360))
    good = idk[idk["mann_whitney_p"] < 0.05]
    if len(good):
        st.success("Differences with p < 0.05 (Mann-Whitney U): " + "; ".join(
            f"**{r.category}** near {r.median_near:.2f} vs not near {r.median_not_near:.2f} "
            f"(p={r.mann_whitney_p:.3f}, {r.cameras_near} cameras)" for r in good.itertuples()))
    else:
        st.info("No category shows a statistically clear difference on this measure (all p ≥ 0.05).")
    st.caption(f"{int(temp['mann_whitney_p'].notna().sum())} tests are run, so about 1 in 20 could reach p<0.05 by "
               "chance. Treat single results as leads, not proof. Categories overlap (malls, offices, stations).")


# ================================================================ 6. Combined & insights
def insight_cards(F):
    # every sentence is built from findings.json
    g, w, d, h, inf = F["1_general"], F["2_weather"], F["3_day_of_week"], F["4_holidays"], F["5_infrastructure"]
    rd, mr = w["relative_density"], w["motorcycle_ratio"]
    lo, hi = rd["ci95"]
    rain = (f"With camera, hour and weekday/weekend held fixed, rainy hours showed **{pct(rd['mean_diff'])}** visible "
            f"traffic vs dry hours (95% CI {pct(lo)} to {pct(hi)}, {rd['matched_cells']} matched camera-hours, "
            f"Wilcoxon p = {rd['wilcoxon_p']}). "
            + ("The interval includes zero: **no reliable rain effect this week.**" if lo < 0 < hi else
               "The interval excludes zero, so the difference is unlikely to be chance.")
            + f" Motorcycle share changed by **{mr['mean_diff'] * 100:+.1f} points** (p = {mr['wilcoxon_p']}); "
              "YOLO under-counts motorcycles, so this is weak evidence either way.")
    per = {r["time_period"]: r for r in w["by_period"]}
    parts = []
    for key, label in [("morning_rush", "morning rush 07–10h"), ("midday", "midday"), ("evening_rush", "evening rush 16–19h")]:
        if key in per:
            r = per[key]
            clear = r["ci_low"] > 0 or r["ci_high"] < 0
            parts.append(f"{label}: **{pct(r['mean'])}** (95% CI {pct(r['ci_low'])} to {pct(r['ci_high'])}, "
                         f"{r['count']} camera-hours{'' if clear else ', not clear'})")
    period = ("The overall near-zero rain effect hides opposite effects: " + "; ".join(parts)
              + ". Rain seems to make morning commutes heavier but evening roads emptier (or harder for the detector "
                "at dusk) — a hypothesis for the next study, not a proven cause.")
    good = inf["significant_differences_p_lt_0.05"]
    infra = "; ".join(f"cameras near **{s['category']}** differ in *{s['metric'].replace('_', ' ')}* "
                      f"({s['median_near']:.2f} vs {s['median_not_near']:.2f}, p={s['mann_whitney_p']:.3f})"
                      for s in good[:4]) or "no place type showed a statistically clear difference"
    stronger = "evening" if g["weekday_afternoon_peak_density"] > g["weekday_morning_peak_density"] else "morning"
    return [
        ("Rush hours", f"On weekdays visible traffic peaks around **{g['weekday_morning_peak_hour']:02d}:00** "
                       f"({pct(g['weekday_morning_peak_density'] - 1)} vs normal) and **{g['weekday_afternoon_peak_hour']:02d}:00** "
                       f"({pct(g['weekday_afternoon_peak_density'] - 1)}). The {stronger} peak is the stronger one, and "
                       "both peak hours are the same at every YOLO threshold tested."),
        ("Weekend", f"The median camera saw **{d['median_camera_weekend_ratio']:.2f}×** its weekday traffic at the weekend "
                    f"(07–18h); {d['cameras_busier_on_weekend']} of {d['cameras_compared']} cameras were busier at the "
                    f"weekend (Wilcoxon p = {d['weekend_vs_weekday_wilcoxon_p']}). Busiest day: **{d['busiest_day']}**, "
                    f"quietest: **{d['quietest_day']}** — one week only."),
        ("Rain", rain),
        ("Rain × time of day", period),
        ("Holidays", f"No holiday fell in the observation week ({h['holidays_in_window']} holidays in window), "
                     "so the holiday effect cannot be measured from this dataset."),
        ("Surroundings", f"{len(good)} of {inf['tests_run']} near-vs-not-near tests reach p < 0.05 "
                         f"(about {inf['tests_run'] * 0.05:.0f} would by chance): {infra}. Treat these as leads."),
        ("Camera personalities", "K-means on the weekday hourly shape finds " + ", ".join(
            f"**{k}** ({v})" for k, v in F["clusters"].get("clusters", {}).items())
         + " cameras — the city does not share one rush hour; each road has its own rhythm."),
    ]


def combined():
    st.title("6 · Combined analysis & insights")
    df, cams = filtered_data(), load_cameras()

    st.markdown("##### Two-factor explorer")
    data = df.merge(cams[["camera_id", "cluster_name"]], on="camera_id", how="left")
    data["weather"] = data["is_raining"].map({1.0: "rain", 0.0: "dry"}).fillna("drizzle")
    data["week"] = data["is_weekend"].map({True: "weekend", False: "weekday"})
    factors = {"hour": "Hour", "time_period": "Time period", "day_of_week": "Day of week", "week": "Weekday/weekend",
               "weather": "Rain / dry", "weather_condition": "Weather class", "dominant_area_type": "Area type",
               "light_condition": "Light", "cluster_name": "Camera personality (k-means)"}
    for cat in CATEGORIES:
        data[f"near {cat}"] = data[f"near_{cat}"].map({True: f"near {cat}", False: f"not near {cat}"})
        factors[f"near {cat}"] = f"Near {cat}"
    c1, c2, c3 = st.columns(3)
    a = c1.selectbox("Rows", list(factors), index=list(factors).index("dominant_area_type"), format_func=factors.get)
    b = c2.selectbox("Columns", list(factors), index=list(factors).index("week"), format_func=factors.get)
    value = c3.selectbox("Value", ["relative_density", "motorcycle_ratio", "total_vehicles", "traffic_index"],
                         format_func=lambda v: v.replace("_", " "))
    if a == b:
        st.info("Pick two different factors.")
    else:
        pivot_thing = data.pivot_table(index=a, columns=b, values=value, aggfunc="mean", observed=True)
        n = data.pivot_table(index=a, columns=b, values="image_id", aggfunc="count", observed=True)
        pivot_thing = pivot_thing.where(n >= 30)   # hide cells with fewer than 30 images
        centred = value == "relative_density"
        fig = px.imshow(pivot_thing.round(3), text_auto=True, aspect="auto", color_continuous_scale=DIV_SCALE if centred else SEQ_SCALE,
                        color_continuous_midpoint=1 if centred else None, labels=dict(color=value.replace("_", " ")))
        show(style(fig, height=120 + 34 * len(pivot_thing)))
        st.caption("Cells with fewer than 30 images are blank. Relative density: blue = quieter than the camera's "
                   "normal, red = busier.")

    c1, c2 = st.columns(2)
    with c1:
        rain_stuff = load_table("rain_effect_by_category.csv")
        fig = px.scatter(rain_stuff, x="rain_effect", y="category", error_x=rain_stuff["ci_high"] - rain_stuff["rain_effect"],
                         error_x_minus=rain_stuff["rain_effect"] - rain_stuff["ci_low"], color_discrete_sequence=[TEAL],
                         hover_data=["matched_cells"], title="Rain effect by area type (matched, 95% CI)",
                         labels={"rain_effect": "Rainy − dry relative density", "category": ""})
        fig.add_vline(x=0, line_dash="dot", line_color=GREY)
        show(style(fig, height=360, legend=False))
    with c2:
        tempt = load_table("cluster_centres.csv").melt("cluster_name", var_name="hour", value_name="shape")
        tempt["hour"] = tempt["hour"].astype(int)
        sizes = cams["cluster_name"].value_counts().to_dict()
        tempt["cluster"] = tempt["cluster_name"] + tempt["cluster_name"].map(lambda c: f" ({sizes.get(c, 0)} cams)")
        fig = px.line(tempt, x="hour", y="shape", color="cluster", markers=True,
                      title="Camera personalities: k-means on weekday hourly shape",
                      labels={"shape": "Traffic relative to camera's day average"})
        show(style(fig, height=360))

    st.markdown("---")
    st.markdown("## What the data says")
    for title, text in insight_cards(load_findings()):
        with st.container(border=True):
            st.markdown(f"**{title}** — {text}")

    st.markdown("## Practical applications")
    st.markdown("""
- **Signal timing & traffic police deployment:** the evening peak is the stronger daily peak, so evening
  staffing and signal plans matter most — and per-camera peak hours (Traffic Conditions page) show *where*.
- **Camera-network health monitoring:** the pipeline flags blank, frozen and test-pattern feeds automatically.
  It found a network-wide blank-frame outage between 07:15 and 08:45 and five cameras that freeze repeatedly.
- **Choosing where to measure:** the k-means "personalities" group cameras with similar daily rhythms, so a
  smaller set of representative cameras could monitor the city.
- **Rain-aware rush-hour plans:** rainy mornings look heavier and rainy evenings lighter, so rain alerts for
  traffic control should depend on the time of day — and be checked against travel-time data.
- **Commercial vs office areas:** cameras near malls and nightlife have almost no morning peak, so morning
  enforcement and signal priority can focus on other areas.
""")
    st.markdown("## Limitations")
    st.markdown("""
- **One week, one season** (late-August rainy season). Day-of-week results rest on a single example of each day.
- **Snapshots, not flow:** counts measure visible accumulation, not speed or travel time.
- **Detector limits:** small images (352×288) → motorcycles and distant vehicles are missed; night and rain lower
  accuracy (see Data Quality page).
- **Weather resolution:** ~9 km grid, hourly; the 100 cameras fall into 9 weather cells.
- **OpenStreetMap completeness:** offices and schools are under-mapped in places; categories overlap.
- **Correlation, not causation:** none of these comparisons is an experiment.
""")


# ================================================================ 7. Data quality & method
ARCHITECTURE = """
digraph G {
  rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#D5DDE3"];
  edge [color="#8A99A6"];
  subgraph cluster_src { label="Data sources"; fontname="Helvetica"; color="#D5DDE3";
    zip [label="CCTV images (zip)\\n61,319 · 100 cameras", fillcolor="#E6F2F3"];
    meta [label="cctv_info.csv\\ncamera coordinates", fillcolor="#E6F2F3"];
    om [label="Open-Meteo API\\nhourly weather", fillcolor="#FDF0DC"];
    hol [label="officeholidays.com\\nscraped (BeautifulSoup)", fillcolor="#FDF0DC"];
    osm [label="OpenStreetMap\\nOverpass API", fillcolor="#FDF0DC"]; }
  subgraph cluster_de { label="1 · data_collection/"; fontname="Helvetica"; color="#D5DDE3";
    imp [label="import_data.py\\nweather · holidays · OSM", fillcolor="white"];
    prep [label="collect_images.py\\nextract · quality · YOLO11s", fillcolor="white"];
    build [label="clean_data.py\\nclean · merge · features", fillcolor="white"]; }
  subgraph cluster_ds { label="2 · model_training/"; fontname="Helvetica"; color="#D5DDE3";
    ana [label="analysis.py\\nmatched comparisons,\\ntests, k-means", fillcolor="white"];
    biz [label="business_model.py\\ntraffic prediction +\\nlocation scores", fillcolor="white"]; }
  dash [label="3 · streamlit_app/\\n9 pages · filters", fillcolor="#0E7C86", fontcolor="white"];
  ins [label="Where to open\\na business", fillcolor="#14212B", fontcolor="white"];
  zip -> prep -> build; meta -> build; om -> imp; hol -> imp; osm -> imp; imp -> build;
  build -> ana -> dash; build -> biz -> dash -> ins;
}
"""


def data_quality():
    st.title("7 · Methodology & data quality")
    df = load_dataset()
    st.markdown("##### System architecture")
    st.graphviz_chart(ARCHITECTURE)

    st.markdown("##### External data sources")
    st.dataframe(pd.DataFrame([
        ["Open-Meteo Historical Weather API", "REST API (JSON)", "Hourly temperature, humidity, precipitation, cloud, "
         "wind, weather code for all 100 camera coordinates, 25–31 Aug 2026", "get_weather()"],
        ["officeholidays.com — Thailand 2026", "Web scraping (Requests + BeautifulSoup)",
         "29 holidays with type: national / government / regional / observance", "get_holidays()"],
        ["OpenStreetMap via Overpass API", "Query API (CSV)", "3,574 schools, universities, malls, offices, hospitals, "
         "stations, markets, nightlife inside the camera area", "get_osm()"],
    ], columns=["Source", "Method", "What we collected", "Code (data_collection/import_data.py)"]), hide_index=True, width="stretch")
    st.caption("The Bank of Thailand holiday calendar was tried first; its data endpoint returned a maintenance page on 4 Dec 2026.")

    st.markdown("##### Image quality")
    flag_colors = {"ok": TEAL, "frozen": AMBER, "blank": RED, "no_signal": GREY}
    c1, c2 = st.columns([1, 1.4])
    with c1:
        flags = df["image_quality_flag"].value_counts().rename_axis("flag").reset_index(name="images")
        fig = px.bar(flags, x="flag", y="images", color="flag", text="images", color_discrete_map=flag_colors,
                     title="Images by quality flag")
        show(style(fig, legend=False))
        st.markdown("""
- **blank** — pure white frame (brightness 255, no texture)
- **frozen** — almost identical to the camera's previous image (mean pixel difference < 0.5/255)
- **no_signal** — 246×205 colour-bar test pattern
- Unusable images keep **NA** vehicle counts — never 0 — so they can't pose as empty roads.
""")
    with c2:
        bad = df[df["image_quality_flag"] != "ok"].copy()
        bad["slot"] = bad["timestamp"].dt.floor("15min").dt.strftime("%H:%M")
        t = bad.groupby(["slot", "image_quality_flag"]).size().reset_index(name="images")
        fig = px.bar(t, x="slot", y="images", color="image_quality_flag", color_discrete_map=flag_colors,
                     title="When problems happen (15-minute slots, all days)", labels={"slot": ""})
        show(style(fig))
        st.caption("Blank frames cluster in 07:15–08:45 across all cameras on several days — a system-wide outage.")

    c1, c2 = st.columns(2)
    with c1:
        per_day = df.groupby(["date", "is_usable"]).size().reset_index(name="images")
        per_day["status"] = per_day["is_usable"].map({True: "usable", False: "unusable"})
        fig = px.bar(per_day, x="date", y="images", color="status", title="Images per day",
                     color_discrete_map={"usable": TEAL, "unusable": RED})
        show(style(fig))
    with c2:
        ok = df[df["is_usable"]]
        fig = px.box(ok.sample(min(6000, len(ok)), random_state=0), x="light_condition", y="mean_confidence",
                     category_orders={"light_condition": ["day", "twilight", "night"]}, color_discrete_sequence=[TEAL],
                     title="YOLO confidence by light condition",
                     labels={"mean_confidence": "Mean box confidence", "light_condition": ""})
        show(style(fig, legend=False))

    st.markdown("##### YOLO counting accuracy")
    val = pd.read_csv(VALIDATION / "yolo_validation.csv")
    st.dataframe(pd.read_csv(VALIDATION / "yolo_validation_summary.csv"), hide_index=True, width="stretch")
    fig = px.scatter(val, x="reference_total", y="yolo_total", color="light_condition", hover_data=["image_id"],
                     title="YOLO count vs reference count (per image)",
                     labels={"reference_total": "Reference count", "yolo_total": "YOLO count"})
    big = max(val["reference_total"].max(), val["yolo_total"].max()) + 1
    fig.add_shape(type="line", x0=0, y0=0, x1=big, y1=big, line=dict(color=GREY, dash="dot"))
    show(style(fig, height=380))
    note = VALIDATION / "yolo_validation_note.md"
    if note.exists():
        st.caption(note.read_text(encoding="utf-8"))

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Choosing the confidence threshold** (40 validation images)")
        st.dataframe(pd.read_csv(VALIDATION / "threshold_sensitivity.csv"), hide_index=True, width="stretch")
        st.caption("0.25 is YOLO's usual default; here it misses ~70% of vehicles. 0.07 balances misses and false boxes.")
    with c2:
        st.markdown("**Do the conclusions depend on the threshold?**")
        st.dataframe(load_table("robustness_thresholds.csv"), hide_index=True, width="stretch")
        st.caption("Headline results recomputed from counts at every saved threshold. Stable rows = robust findings.")

    st.markdown("##### Traffic index — how cameras are made comparable")
    st.markdown("""
Each camera sees a different amount of road, so raw counts can't be compared across cameras.
For every camera we take its **median daytime vehicle count** as "normal". An image's **relative density** is its
count divided by that median (1.0 = normal, 2.0 = twice as many vehicles as usual). The **traffic index** is the
image's percentile within its own camera (0–100). These measure *visible accumulation*, not speed or congestion.
""")

    st.markdown("##### Generative AI disclosure")
    st.markdown("""
We used **Claude (Anthropic)** as a coding and analysis assistant:
- **Where:** writing and debugging the pipeline code (image preparation, YOLO batch runner, API/scraping code,
  cleaning/merge, analysis, the business location model, this dashboard), designing the statistical comparisons, and drafting documentation
  and presentation text.
- **Why:** to build a complete, tested end-to-end pipeline within the project deadline and to check methods
  (e.g. matched rain comparisons, multiple-testing caveats).
- **Not AI-generated:** the CCTV data, weather, holiday and OSM data are real downloads; every number in the
  dashboard is computed from them by the code in `data_collection/`, `model_training/` and `streamlit_app/`. The YOLO reference counts were made by
  visual inspection with AI assistance (see the validation note above), not by a human annotator.
- The group reviewed the code and results and is responsible for the conclusions.
""")
