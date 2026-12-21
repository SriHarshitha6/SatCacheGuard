# SatCacheGuard

SatCacheGuard checks whether satellite passes can deliver a content-cache synchronization job before its deadline.

A short pass is not failure if later passes complete the job. Failure is defined at job level: a job of size **D GB** must arrive by deadline **T hours** using the best non-overlapping pass set available to **one antenna at one ground station**.

![SatCacheGuard system architecture](assets/satcacheguard_system_architecture.png)

## What it does

- Downloads fresh Starlink and OneWeb TLEs from CelesTrak
- Computes contact windows over five ground stations with Skyfield
- Estimates per-pass capacity from a link budget
- Adjusts capacity for rain using ITU-R rain-fade models and Open-Meteo rain data
- Schedules jobs with a lookahead scheduler and compares greedy, sum-all, and first-pass-only baselines
- Reports carbon by delivered data and station grid, with an uncertainty range
- Tests early ML risk prediction and forecast-uncertainty ML against physics baselines
- Shows saved results in a simple Streamlit dashboard

Starlink Ku is the main view. Starlink Ka is a band-sensitivity comparison. OneWeb is evaluated in Ku only, as the sparse-constellation comparison.

## Example results

December 7-8, 2026 run:

| View | Satellites | Passes | Mean clear capacity | Mean rain capacity |
|---|---:|---:|---:|---:|
| Starlink Ku | 10,557 | 215,176 | 8.73 GB/pass | 8.72 GB/pass |
| Starlink Ka | 10,557 | 215,176 | 4.77 GB/pass | 4.75 GB/pass |
| OneWeb Ku | 651 | 14,745 | 5.20 GB/pass | 5.19 GB/pass |

Primary jobs of 1.5, 6, and 14 GB with a 6-hour deadline completed 100% in all views, clear and rain.

Under OneWeb Ku rain stress at a 1-hour deadline, lookahead scheduling completed 100% up to 28 GB and 84.3% at 30 GB. Greedy scheduling fell to 21.7% at 28 GB and 7.8% at 30 GB. This shows why pass selection matters when the constellation is sparse or the deadline is short.

Carbon for the 45 primary jobs was 9.056 kg CO2e, with a range of 3.019-30.186 kg from energy uncertainty.

## Setup

Python 3.11 or newer is recommended.

```bash
python -m pip install -r requirements.txt
```

Run commands from the project folder. Each program runs its constellation, band, clear/rain, and horizon variants inside itself, so normal use needs no typed input or output file names.

## Run order

```bash
python explore_satellites.py
python check_tle_epoch.py
python contact_windows.py
python check_windows.py
python link_budget.py
python weather.py --fetch
python weather.py
python scheduler.py
python carbon.py
python predict.py
python weather_sample.py
python predict_uncertainty.py
streamlit run dashboard.py
```

Run one step at a time and check the output before moving to the next step.

Internet access is needed for TLE and weather downloads. Actual archive rain can lag several days for fresh dates. Forecast mode is separate and labeled:

```bash
python weather.py --fetch-forecast
python weather.py --forecast
```

## Programs

| Program | Purpose |
|---|---|
| `explore_satellites.py` | Download fresh Starlink and OneWeb TLEs |
| `check_tle_epoch.py` | Check TLE freshness |
| `contact_windows.py` | Compute satellite passes over five ground stations |
| `check_windows.py` | Validate contact-window files |
| `link_budget.py` | Estimate capacity per pass |
| `weather.py` | Apply actual or forecast rain fade |
| `scheduler.py` | Run lookahead scheduling and baselines |
| `carbon.py` | Report carbon with uncertainty range |
| `predict.py` | Test early ML risk prediction |
| `weather_sample.py` | Download a 30-day actual/forecast rain sample |
| `predict_uncertainty.py` | Test forecast-uncertainty ML |
| `dashboard.py` | Show saved results |

## Tests

```bash
python link_budget.py --self-test
python weather.py --self-test
python scheduler.py --self-test
python carbon.py --self-test
python predict.py --self-test
python weather_sample.py --self-test
python predict_uncertainty.py --self-test
python dashboard.py --self-test
```

If pytest is installed:

```bash
python -m pytest tests -q
```

## Assumptions and scope

- Content is assumed available to any pass through gateway or relay, with lossless handover and no switch time.
- Link-budget calibration uses EIRP + G/T = 30 dB as a reference, not a manufacturer specification. Results include ±3 dB sensitivity.
- Archive rain is model grid-cell output, not a rain-gauge measurement.
- Carbon uses Ember 2024 annual grid averages and a fixed-line energy proxy of 0.06 kWh/GB, range 0.02-0.20 kWh/GB. Satellite solar generation, launch, and embodied carbon are excluded.
- ML is tested against strong physics baselines. Its value is expected to grow with live operator, load, outage, link-quality, and delivered-throughput data.

## Disclaimer

Starlink and OneWeb are trademarks of their respective owners. This independent research project is not affiliated with or endorsed by SpaceX or Eutelsat OneWeb.


## Author

Sri Harshitha Gaddamanugu  
Independent Researcher  
MSc Telecommunications and Internet Technology, King's College London
