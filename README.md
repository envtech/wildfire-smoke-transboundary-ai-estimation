# PM2.5 Next-Day Prediction — XGBoost / Random Forest / LSTM + SHAP

Companion code for:

> Lee, K.-H., et al. \*\*"Multi-Source Earth Observation and Explainable
> Machine Learning for Monitoring Northeast China Wildfire Smoke and
> Assessing Transboundary Air Quality Impacts on the Korean East Coast."\*\*
> \*International Journal of Applied Earth Observation and Geoinformation\*
> (in review).

This script trains and benchmarks three machine learning models
(XGBoost, Random Forest, LSTM) to predict next-day PM2.5 at Gangneung
station, South Korea, using surface air quality observations,
MODIS active-fire and aerosol products, and GDAS meteorological fields.
SHAP (SHapley Additive exPlanations) is used to interpret the
best-performing model (XGBoost).

## Repository contents

|File|Description|
|-|-|
|`pm25\_prediction\_xgboost\_rf\_lstm.py`|Main analysis script (produces Fig. 8 and Fig. 9 of the paper)|
|`requirements.txt`|Python package dependencies|
|`LICENSE`|MIT License|

## Data availability

Raw data are **not redistributed** in this repository due to size and
third-party licensing. Obtain them from the original sources:

|Dataset|Source|Notes|
|-|-|-|
|Surface PM2.5/PM10/CO/O3/NO2/SO2|[AirKorea](https://www.airkorea.or.kr)|Registration required|
|MODIS active fire (MOD14/MYD14)|[NASA FIRMS](https://firms.modaps.eosdis.nasa.gov)||
|MODIS aerosol (MOD04\_L2/MYD04\_L2)|[NASA Earthdata / LAADS DAAC](https://ladsweb.modaps.eosdis.nasa.gov)|Earthdata login required|
|GDAS meteorological fields|[NOAA ARL READY](https://www.ready.noaa.gov/gdas1.php)||
|`profile.exe` (GDAS extraction tool)|Distributed with [NOAA ARL HYSPLIT](https://www.ready.noaa.gov)|Third-party binary, not redistributable|

### Expected folder layout

Set the `DATA\_DIR` environment variable (or edit the script directly) to
point at a folder organized as follows:

```
DATA\_DIR/
├── AIRKOREA/
│   ├── 202201.xls  ...  202512.xls        # 2022–2025 monthly files
│   ├── 202603.xls                  # 2026 test period
│   └── 202604.xls
├── F2\_MODIS\_FIRE/
│   ├── \*\_2022.csv  ...  archive data
│   └── f\*\_2026.csv    # rename your FIRMS download to this
└── TRAJ/
    └── gdas\_data/
        ├── 2022/  gdas1.jan22.w1 ...
        ├── ...
        └── 2026/
            ├── gdas1.mar26.w1 ...
            └── profile.exe                 # obtained separately from NOAA ARL
```

## Installation

```bash
git clone https://github.com/envtech/wildfire-smoke-transboundary-ai-estimation.git
cd wildfire-smoke-transboundary-ai-estimation
pip install -r requirements.txt
```

## Usage

```bash
export PM25\_DATA\_DIR=/path/to/your/data     # Linux/macOS
# set PM25\_DATA\_DIR=D:\\path\\to\\your\\data    # Windows

python pm25\_prediction\_xgboost\_rf\_lstm.py
```

Outputs `Fig8\_model\_comparison.png` and `Fig9\_XGB\_SHAP.png` in the
working directory.

## Reproducibility

All stochastic procedures (XGBoost, Random Forest, LSTM weight
initialization, SHAP beeswarm jitter) are seeded with `RANDOM\_SEED = 42`,
set near the top of the script.

## Citation

If you use this code, please cite the paper above. A BibTeX entry will
be added here upon acceptance.

## License

MIT License — see [LICENSE](LICENSE).

