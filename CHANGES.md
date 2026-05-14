# What Changed in app.py

Three upgrades wired in. Drop this new `app.py` next to your existing `.pkl`
and `.h5` files — no need to retrain anything.

## 1. Real LSTM 7-day forecast (was: random noise)

Old code generated the 7-day forecast with `np.random.normal()` around
today's risk. The real LSTM (`lstm_model.h5`) you trained was loaded but
never used.

The new code feeds the LSTM its proper input shape `(1, 30, 5)` — 30 days
of [rainfall, temperature, humidity, water_level, river_discharge] — and
uses its real 7-day output.

## 2. District selector (was: hardcoded to 5)

Old code passed `district_encoded=5` to every model regardless of where the
user farms. Now there's a dropdown with 15 major Bangladesh districts, each
mapped to a `district_encoded` value AND lat/lon coordinates.

You can add more districts in the `DISTRICTS` dict at the top — just match
the codes your dataset used during training.

## 3. Live weather auto-fill via Open-Meteo

Click **📡 Fetch Live Weather** and the app calls the free Open-Meteo API
(no key needed) for your selected district. You get:
- 30 days of past weather → fed directly to the LSTM for a real forecast
- Today's values → pre-fill the rainfall/temp/humidity/wind sliders
- 7 days of forecast weather available (not used yet but the data is there
  if you want to extend further)

If the API is unreachable, the app falls back to sliders + an estimated
30-day history so the LSTM still runs.

## How to run

```
pip install -r requirements.txt
streamlit run app.py
```

## Notes for your viva

- Open-Meteo is free for non-commercial use and needs no API key.
- The LSTM's water_level and river_discharge inputs for the 30-day history
  use the user's slider value (held constant across 30 days) because
  Open-Meteo doesn't provide river data. To improve this, you'd integrate
  BWDB river gauge data — that's a natural next step.
- The flood model gave a suspiciously low probability (3%) on a clearly
  high-risk scenario (Sylhet, monsoon, 250mm rain, 12m water level) during
  testing. Worth double-checking your training data normalisation — this
  predates the changes above.
