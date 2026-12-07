# 15-minute video script — Bangkok Traffic DNA

Every slide's full narration is also in its **speaker notes** in the deck. Timings add up to 15:00.
Change [Speaker] to your group members' names. Record the dashboard demo live with `streamlit run app.py`.

| Time | Slide / screen | Speaker | What to say / do |
|---|---|---|---|
| 0:00–0:45 | 1 · Cover | [Speaker 1] | Introduce the group and the question. The cover photos are real frames from the dataset. |
| 0:45–1:45 | 2 · The question | [Speaker 1] | Five factors. One YOLO pass, one table, every analysis reuses it. |
| 1:45–2:45 | 3 · Original data | [Speaker 1] | 61,319 images, 100 cameras, 25–31 Aug, 06–21h, every 10 min, 352×288. Timestamps come from file names (one overlay clock says 1970). |
| 2:45–3:45 | 4 · Three extra sources | [Speaker 2] | Open-Meteo API, holiday scraping with BeautifulSoup (Bank of Thailand endpoint was down), OSM Overpass. Cached and hash-checked. |
| 3:45–4:45 | 5 · Architecture | [Speaker 2] | Walk the diagram left to right. Name the four components. Point out caching and resume. |
| 4:45–5:45 | 6 · Cleaning | [Speaker 3] | 504 blank frames = network outage 07:15–08:45. 550 frozen found by pixel difference (the hash found 0). Counts stay NA, not 0. |
| 5:45–7:00 | 7 · YOLO validation | [Speaker 3] | 40 stratified images. 29% found at 0.25, 71% at 0.07, ρ 0.81. Robustness across 4 thresholds. Honest limits, AI-assisted references. |
| 7:00–7:40 | 8 · Normalisation | [Speaker 3] | Relative density = count ÷ the camera's median. Snapshots are not speed. |
| 7:40–8:30 | 9 · Time of day | [Speaker 4] | Peaks at 07:00 +22% and 17:00 +38%. Weekends have no morning rush. Same at every threshold. |
| 8:30–9:15 | 10 · Day of week | [Speaker 4] | 0.83× at weekends, 94/100 cameras quieter. Friday busiest, Sunday quietest. Caveat: one example of each day. |
| 9:15–10:15 | 11 · Rain | [Speaker 4] | Matched comparison. −1.5% overall (unclear), but +8% in the morning rush and −10% in the evening rush. These are hypotheses. |
| 10:15–10:45 | 12 · Holidays | [Speaker 4] | No holiday in the week. We report it instead of inventing an effect. |
| 10:45–11:30 | 13 · Surroundings | [Speaker 5] | Malls and nightlife have no morning peak. Schools have more motorcycles. Markets hold up at weekends. 5 of 48 tests passed, about 2 expected by chance. |
| 11:30–12:00 | 14 · Personalities | [Speaker 5] | 4 k-means clusters: 44 / 25 / 20 / 6. |
| 12:00–14:00 | 15 · **Live dashboard demo** | [Speaker 5] | See the demo steps below. |
| 14:00–14:30 | 16 · Applications | [Speaker 1] | Evening-first plans, camera health monitoring, rain plans that depend on the hour, area-specific measures. |
| 14:30–15:00 | 17 · Limits + AI + thanks | [Speaker 1] | Limitations, AI disclosure, link to code and data. |

## Demo steps (2 minutes)

1. **Overview** (15 s): KPIs, camera map, weekday vs weekend line.
2. **1 · Traffic conditions** (25 s): the day × hour heatmap. Pick a camera in the drill-down and show its YOLO-annotated example image.
3. **2 · Weather** (30 s): the matched rain-vs-dry numbers, then scroll to "Rain works differently at different times of day". In the sidebar, set Weather = only dry + light_rain to show the filters working.
4. **5 · Surroundings** (20 s): the OSM map with schools and malls. Measure = "Morning peak ÷ midday" to show malls and nightlife lower.
5. **6 · Combined & insights** (20 s): two-factor explorer, Rows = Area type, Columns = Weekday/weekend. Scroll to the generated insight cards.
6. **7 · Data quality** (10 s): quality flags over time, YOLO validation scatter, threshold robustness table.

## Recording tips

- Record at 1920×1080. Present the slides from the deck's Present mode and switch windows for the demo.
- Keep the sidebar filters reset before recording (reload the page).
- Upload to YouTube as **Unlisted**, then check that the link opens in a private browser window before submitting.
