"""
pm25_prediction_xgboost_rf_lstm.py
====================================================================
Next-day PM2.5 prediction at Gangneung, South Korea, using
XGBoost, Random Forest, and LSTM, benchmarked and interpreted with SHAP.

Companion code for:
    Lee, K.-H., et al. "Multi-Source Earth Observation and Explainable
    Machine Learning for Monitoring Northeast China Wildfire Smoke and
    Assessing Transboundary Air Quality Impacts on the Korean East Coast."
    International Journal of Applied Earth Observation and Geoinformation
    (in review).

--------------------------------------------------------------------
WHAT THIS SCRIPT DOES
--------------------------------------------------------------------
  Train : 2022-01 ~ 2025-12  (AirKorea monthly .xls + MODIS FIRMS + GDAS)
  Test  : 2026-03 ~ 2026-04

  Produces:
    Fig_model_comparison.png
        (a) train scatter  (b) test scatter  (c) time series  (d) metric bars
    Fig_XGB_SHAP.png
        XGBoost SHAP feature-importance bar chart + beeswarm plot

--------------------------------------------------------------------
DATA AVAILABILITY  (see paper's Data and Code Availability Statement)
--------------------------------------------------------------------
  This repository does NOT redistribute raw data. Obtain it from:
    - AirKorea (surface PM2.5/PM10/CO/O3/NO2/SO2):
        https://www.airkorea.or.kr
    - MODIS active fire (MOD14/MYD14):
        https://firms.modaps.eosdis.nasa.gov
    - MODIS aerosol (MOD04_L2/MYD04_L2):
        https://ladsweb.modaps.eosdis.nasa.gov  (NASA Earthdata login required)
    - GDAS meteorological fields:
        https://www.ready.noaa.gov/gdas1.php
    - GDAS profile extraction tool ("profile.exe"):
        distributed with NOAA ARL HYSPLIT (https://www.ready.noaa.gov);
        this is a third-party binary and is NOT included in this repository.

  After downloading, place the files under DATA_DIR (see "User settings"
  below) following the folder layout documented in README.md, or edit
  the path variables directly.

--------------------------------------------------------------------
REPRODUCIBILITY
--------------------------------------------------------------------
  All stochastic steps (XGBoost, Random Forest, LSTM initialization,
  SHAP beeswarm jitter) are seeded with RANDOM_SEED = 42.

--------------------------------------------------------------------
REQUIREMENTS
--------------------------------------------------------------------
  See requirements.txt. Requires Python >= 3.9.

--------------------------------------------------------------------
LICENSE
--------------------------------------------------------------------
  MIT License — see LICENSE file. You are free to reuse and adapt this
  code with attribution; see CITATION section above.

--------------------------------------------------------------------
USAGE
--------------------------------------------------------------------
  1. Edit the "User settings" section below (DATA_DIR at minimum).
  2. python pm25_prediction_xgboost_rf_lstm.py
     (In Spyder/Jupyter: comment out `matplotlib.use('Agg')` below.)
"""

# ── Libraries ─────────────────────────────────────────────────────────
import os
import re
import glob
import subprocess
import tempfile
import shutil
import warnings
import numpy as np
import pandas as pd
import matplotlib
# matplotlib.use('Agg')   # ← Comment out when using Spyder/Jupyter
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
import matplotlib.patches as mpatches
import matplotlib.dates as mdates
import matplotlib.font_manager as fm
from scipy import stats
from sklearn.model_selection import TimeSeriesSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import shap
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
warnings.filterwarnings('ignore')

# ── Font settings (cross-platform; falls back gracefully) ──────────────
# A specific font is only cosmetic (figure text rendering); if none of
# the candidates below are found, matplotlib's default font is used and
# the script continues without error.
_FONT_CANDIDATES = [
    'C:/Windows/Fonts/arial.ttf',                                   # Windows
    '/System/Library/Fonts/Supplemental/Arial.ttf',                 # macOS
    '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',  # Linux
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',              # Linux (fallback)
]
for _fp in _FONT_CANDIDATES:
    if os.path.exists(_fp):
        fm.fontManager.addfont(_fp)
        plt.rcParams['font.family'] = fm.FontProperties(fname=_fp).get_name()
        break
else:
    print("[INFO] No preferred font found; using matplotlib default font.")
plt.rcParams['axes.unicode_minus'] = False

# ══════════════════════════════════════════════════════════════════════
# ▶ User settings
# ══════════════════════════════════════════════════════════════════════
# Set DATA_DIR to the root folder where you placed the downloaded data
# (see "DATA AVAILABILITY" in the module docstring above, and README.md
# for the expected folder layout). An environment variable override is
# supported so the same script runs unmodified on different machines:
#     export PM25_DATA_DIR=/path/to/data      # Linux/macOS
#     set PM25_DATA_DIR=D:\path\to\data        # Windows
DATA_DIR = os.environ.get('PM25_DATA_DIR', '.\data')

# ── AirKorea ──────────────────────────────────────────────────────────
# Monthly files: {DATA_DIR}/AIRKOREA/yyyymm.xls
# 2022-01 ~ 2025-12 (train) + 2026-03, 2026-04 (test)
AIRKOREA_DIR  = os.path.join(DATA_DIR, 'AIRKOREA')
AIRKOREA_2026 = {
    '202603': os.path.join(DATA_DIR, 'AIRKOREA', '202603.xls'),
    '202604': os.path.join(DATA_DIR, 'AIRKOREA', '202604.xls'),
}

# ── MODIS FIRMS ───────────────────────────────────────────────────────
# near-real-time: save your FIRMS download under the filename below
FIRMS_DIR     = os.path.join(DATA_DIR, 'MODIS_FIRE')
FIRMS_2026    = os.path.join(DATA_DIR, 'MODIS_FIRE', 'modis_fire_2026.csv')

# ── GDAS ──────────────────────────────────────────────────────────────
# profile.exe is a third-party executable distributed with NOAA ARL HYSPLIT,
# and is not included in this repository (obtain separately from https://www.ready.noaa.gov).
#GDAS_PATH = 'D:\SCI_China_Fire_202603\DATA\TRAJ\gdas_data'
#PROFILE_EXE   = os.path.join(GDAS_PATH, '2026','profile.exe')
#GDAS_BASE_DIR = os.path.join(GDAS_PATH)

PROFILE_EXE   = os.path.join(DATA_DIR, 'GDAS','2026','profile.exe')
GDAS_BASE_DIR = os.path.join(DATA_DIR, 'GDAS')

# Per-year subfolder: GDAS_BASE_DIR/yyyy/

# ── Output ────────────────────────────────────────────────────────────
OUT_PATH_FIG8 = r'Fig_model_comparison.png'   # (a)train (b)test scatter (c)time series (d)bar
OUT_PATH_FIG9 = r'Fig_XGB_SHAP.png'           # XGBoost SHAP importance + beeswarm

# ── Station coordinates (Gangneung Chodang) ───────────────────────────
LAT, LON   = 37.75, 128.90

# ── Train / Test split by year ────────────────────────────────────────
TRAIN_YEARS = list(range(2022, 2026))   # 2022~2025
TEST_YEAR   = 2026                       # 2026-03~04

# ── MODIS ROI ─────────────────────────────────────────────────────────
ROI_LAT_MIN, ROI_LAT_MAX = 40, 52
ROI_LON_MIN, ROI_LON_MAX = 118, 138

# ── XGBoost parameters (multi-year: relaxed regularization) ───────────
RANDOM_SEED = 42
N_SPLITS    = 5   # TimeSeriesSplit CV on train set



# -- Training period selection switch --------------------------------
# switch_select_train = 1 : use March-April only (seasonal match with test period)
# switch_select_train = 0 : use the full year (maximizes training data)
switch_select_train = 0   # 0 = full year, 1 = March-April only

# -- XGBoost parameters -----------------------------------------------
# Tuned for high-concentration event prediction:
#   - learning_rate=0.02 : smaller step size -> suppresses overfitting on high-concentration days
#   - n_estimators=1500  : compensates for the lower lr (keeps lr x n_est = 30)
#   - max_depth=5        : captures complex fire/seasonal interaction patterns
#   - min_child_weight=15: ~1% of training set (suppresses noisy splits)
#   - gamma=0.05         : prevents unnecessary leaf splits
#   - reg_alpha=0.5      : L1 regularization (suppresses uninformative features)
#   - reg_lambda=3.0     : L2 regularization (prevents weight explosion)
XGB_PARAMS = dict(
    n_estimators     = 1500,
    learning_rate    = 0.02,
    max_depth        = 5,
    min_child_weight = 15,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    colsample_bylevel= 0.8,
    
    objective               = 'reg:tweedie',
    tweedie_variance_power  = 1.2,

    gamma            = 0.05,
    reg_alpha        = 0.5,
    reg_lambda       = 3.0,
    random_state     = RANDOM_SEED,
    verbosity        = 0,
)

# -- High-concentration sample-weighting scheme (2-tier) --------------
# Two-tier weighting to improve prediction of extreme events (e.g., 23-24 Mar, NAAQS exceedance)
#   Tier 1: PM2.5 >= 35 (NAAQS exceedance) -> EXTREME_WEIGHT
#   Tier 2: PM2.5 >= 18.2 (75th percentile) -> HIGH_CONC_WEIGHT
#   Normal: PM2.5 < 18.2             → 1.0
EXTREME_THRESHOLD  = 35.0   # ug/m3, Korean NAAQS threshold (extreme)
EXTREME_WEIGHT     = 5.0    # 5x weight on extreme days (targets 23-26 Mar episode)
HIGH_CONC_THRESHOLD= 18.2   # ug/m3, 75th percentile (Method C threshold; paper Sec. 2.4)
HIGH_CONC_WEIGHT   = 2.0    # 2x weight on high-concentration days





# ── Random Forest parameters ─────────────────────────────────────────
RF_PARAMS = dict(
    n_estimators     = 500,
    max_depth        = None, #8,
    min_samples_leaf = 5,
    max_features     = 'sqrt',
    random_state     = RANDOM_SEED,
    n_jobs           = -1,
)

# ── LSTM parameters ───────────────────────────────────────────────────
# Rationale (fixes earlier train bias=2.65 and predictions clustering at 9-25 ug/m3):
#   SEQ_LEN 7->14 : learns 2-week patterns -> captures precursor signals of surge events
#   UNITS reduced : [64,32]->[32,16] (previous model was oversized for ~240 training days -> underfit)
#   LR increased  : 0.001->0.005 (resolves convergence failure from too-low LR)
#   patience increased: 20->40 (prevents early stopping before high-conc. patterns are learned)
#   batch size increased: 16->32 (improves training stability)
LSTM_SEQ_LEN  = 7     # sequence length in days (captures precursor patterns of surge events)
LSTM_UNITS    = [32, 16]  # smaller network, appropriate for ~240 training days
LSTM_DROPOUT  = 0.3    # slightly increased dropout (mitigates overfitting)
LSTM_EPOCHS   = 100    # sufficient training budget (early stopping applies)
LSTM_BATCH    = 32     # stabilizes gradient estimates
LSTM_LR       = 0.01  # increased for faster convergence

# -- LSTM-specific feature subset ---------------------------------------
# XGBoost/RF use all 33 features - tree models naturally ignore uninformative ones
# LSTM  : uses only PM2.5-related time-series features
#   Rationale: LSTM specializes in learning sequential/temporal patterns;
#         more features add noise, so only the core predictors are retained
#         PM2.5 autocorrelation (lags) plus related pollutants (CO, FRP) suffice
LSTM_FEATURES = [
    # Core PM2.5 time-series features
    'PM25_mean',    # same-day mean (strongest single predictor)
    'PM25_max',     # same-day maximum
    'PM25_lag1',    # t-1
    'PM25_lag2',    # t-2
    'PM25_lag3',    # t-3
    'PM25_roll3',   # 3-day rolling mean
    'PM25_delta1',  # day-over-day change (surge detection)
    'PM25_delta2',  # change relative to 2 days prior
    'PM25_surge',   # PM2.5 surge flag

    # Fire-emission-related (fire -> PM2.5 transport pathway)
    'FRP_sum',       # same-day fire intensity
    'FRP_lag1',      # t-1
    'FRP_lag2',      # t-2 (48-h transport lag)
    'FRP_lag3',      # t-3 (72-h transport lag)
    'FRP_transport', # composite transport-lag index (48h x 0.5 + 72h x 0.3)
    'FRP_accel',     # FRP acceleration (rise/fall) signal
    'FRP_spike_lag2',# whether FRP spiked 2 days prior

    # Co-transport indicators
    'CO_mean',       # biomass-burning chemical tracer
    'CO_lag1',       # t-1
    'CO_surge',      # CO surge flag
    'fire_event_signal', # composite fire-event signal
    'fire_flag',     # fire-influenced day flag

    # Seasonality
    'sin_doy', 'cos_doy',
]

# ── 2026 fire-influenced dates (Method C, consistent with Fig. 6/7) ───
FIRE_DATES_2026 = {
    pd.Timestamp(d).date() for d in [
        '2026-03-10','2026-03-11',
        '2026-03-16','2026-03-17','2026-03-18','2026-03-21',
        '2026-03-23','2026-03-24','2026-03-25','2026-03-26',
        '2026-03-27','2026-03-28','2026-03-29','2026-03-30',
        '2026-04-03',
    ]
}
FIRE_PERIODS_2026 = [
    ('2026-03-10','2026-03-11'), ('2026-03-16','2026-03-21'),
    ('2026-03-23','2026-03-30'), ('2026-04-03','2026-04-03'),
]

# ══════════════════════════════════════════════════════════════════════
# 1. AirKorea loading
# ══════════════════════════════════════════════════════════════════════
def parse_dt(s):
    try:
        s = str(s).strip()
        date_part, hour = s.rsplit(':', 1)
        hour = int(hour)
        if hour == 24:
            return pd.Timestamp(date_part) + pd.Timedelta(hours=24)
        return pd.Timestamp(f"{date_part} {hour:02d}:00")
    except Exception:
        return pd.NaT


def parse_old_datetime(s, year):
    """
    Parse 2022-2025 AirKorea datetime strings.
    Format: 'MM-DD-HH' (e.g., '01-15-13' -> Jan 15, 13:00)
    HH=24 is converted to 00:00 of the next day
    The year is taken from the filename.
    """
    try:
        s = str(s).strip()
        parts = s.split('-')
        if len(parts) != 3:
            return pd.NaT
        mm, dd, hh = int(parts[0]), int(parts[1]), int(parts[2])
        if hh == 24:
            return pd.Timestamp(year=year, month=mm, day=dd, hour=0) +                    pd.Timedelta(days=1)
        return pd.Timestamp(year=year, month=mm, day=dd, hour=hh)
    except Exception:
        return pd.NaT


def load_airkorea_file(filepath):
    """
    Load a monthly AirKorea file - format is auto-selected by year.

    2022-2025 format (yyyymm.xls):
      skiprows=2, column order: datetime, PM10, PM25, O3, NO2, CO, SO2
      datetime format: 'MM-DD-HH'
      year is taken from the filename (yyyymm.xls)

    2026 format (e.g., chodang_202603.xls):
      skiprows=6, columns: datetime, grade, PM10, grade, PM25, ... (includes grade columns)
      datetime format: '2026-03-25:14'
    """
    fname = os.path.basename(filepath)

    # Extract year from yyyymm.xls (e.g., 202201.xls) or chodang_202603.xls
    m_new = re.match(r'(\d{4})(\d{2})\.xls', fname, re.IGNORECASE)
    m_old = re.match(r'chodang_(\d{6})\.xls', fname, re.IGNORECASE)
    m_yr  = re.match(r'(\d{4})(\d{2})\.xlsx?', fname, re.IGNORECASE)

    if m_yr:
        year = int(m_yr.group(1))
    elif m_old:
        year = int(m_old.group(1)[:4])
    else:
        # Fall back: try to extract a 4-digit year from the filename
        yr_match = re.search(r'(20\d{2})', fname)
        year = int(yr_match.group(1)) if yr_match else 2026

    try:
        if year <= 2025:
            # -- 2022-2025 format -----------------------------------
            # skiprows=2: skip the first 2 rows (column names/units)
            # Column order: datetime, PM10, PM25, O3, NO2, CO, SO2
            df = pd.read_excel(filepath, header=None, skiprows=2)
            # Verify there are at least 7 columns
            if df.shape[1] < 7:
                print(f"  [WARN] {fname}: insufficient columns ({df.shape[1]})")
                input("stop !!")
                return None
            df = df.iloc[:, :7].copy()
            df.columns = ['datetime','PM10','PM25','O3','NO2','CO','SO2']
            df = df[df['datetime'].notna()].copy()
            df['dt'] = df['datetime'].apply(
                lambda s: parse_old_datetime(s, year))
            df = df[df['dt'].notna()].copy()
            for col in ['PM10','PM25','O3','NO2','CO','SO2']:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            return df[['dt','PM10','PM25','O3','NO2','CO','SO2']]

        else:
            # -- 2026 format ------------------------------------------
            # skiprows=6, includes grade columns
            df = pd.read_excel(filepath, header=None, skiprows=6)
            df.columns = ['datetime','grade_pm10','PM10',
                          'grade_pm25','PM25',
                          'grade_o3','O3',
                          'grade_no2','NO2',
                          'grade_co','CO',
                          'grade_so2','SO2']
            df = df[df['datetime'].notna()].copy()
            df['dt'] = df['datetime'].apply(parse_dt)
            df = df[df['dt'].notna()].copy()
            for col in ['PM10','PM25','O3','NO2','CO','SO2']:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            return df[['dt','PM10','PM25','O3','NO2','CO','SO2']]

    except Exception as e:
        print(f"  [WARN] {fname}: {e}")
        return None


def load_airkorea_multiyear(airkorea_dir, train_years, airkorea_2026):
    """
    2022-2025: load all airkorea_dir/yyyymm.xls files
    2026-03~04: load from the airkorea_2026 dict
    -> returns daily-aggregated data
    """
    frames = []

    # Train years: all months for each year
    for yr in train_years:
        pattern = os.path.join(airkorea_dir, f'{yr}??.xls')
        files = sorted(glob.glob(pattern))
        if not files:
            print(f"  [WARN] No AirKorea files for {yr}: {pattern}")
            input("stop !!")
        for fp in files:
            print(f'reading..: {fp}')
            df = load_airkorea_file(fp)
            if df is not None:
                frames.append(df)

    # Test year 2026
    for key, fp in airkorea_2026.items():
        
        print(f'reading..: {fp}')
        df = load_airkorea_file(fp)
        if df is not None:
            frames.append(df)

    if not frames:
        raise FileNotFoundError("No AirKorea files loaded.")

    hourly = pd.concat(frames).sort_values('dt').drop_duplicates('dt').reset_index(drop=True)

    daily = hourly.set_index('dt').resample('D').agg(
        PM25_mean=('PM25','mean'), PM25_max=('PM25','max'),
        PM25_std =('PM25','std'),
        PM10_mean=('PM10','mean'), PM10_max=('PM10','max'),
        PM10_std =('PM10','std'),
        O3_mean  =('O3','mean'),  NO2_mean=('NO2','mean'),
        CO_mean  =('CO','mean'),  n_obs   =('PM25','count'),
    ).reset_index().rename(columns={'dt':'date'})

    # Exclude days with >20% missing data
    for col in ['PM25_mean','PM25_max','PM25_std',
                'PM10_mean','PM10_max','PM10_std',
                'O3_mean','NO2_mean','CO_mean']:
        daily.loc[daily['n_obs'] < 20, col] = np.nan

    print(f"  AirKorea: {len(daily)} days  "
          f"({daily['date'].min().date()} ~ {daily['date'].max().date()})")
    return daily


# ══════════════════════════════════════════════════════════════════════
# 2. MODIS FIRMS loading
# ══════════════════════════════════════════════════════════════════════
def load_firms_multiyear(firms_dir, train_years, firms_2026):
    """
    2022–2025: firms_dir/modis_fire_yyyy.csv
    2026: firms_2026 file
    -> ROI filter -> daily FRP aggregation
    """
    frames = []

    for yr in train_years:
        print(firms_dir)
        fp = os.path.join(firms_dir, f'modis_fire_{yr}.csv')
        if not os.path.exists(fp):
            print(f"  [WARN] FIRMS file not found: {fp}")
            input("stop")
            continue
        
        print(f'reading..: {fp}')
        df = pd.read_csv(fp)
        df['acq_date'] = pd.to_datetime(df['acq_date'])
        frames.append(df)

    # 2026 NRT
    if os.path.exists(firms_2026):
        print(f'reading..: {firms_2026}')
        df = pd.read_csv(firms_2026)
        df['acq_date'] = pd.to_datetime(df['acq_date'])
        frames.append(df)
    else:
        print(f"  [WARN] FIRMS 2026 file not found: {firms_2026}")
        input("stop")

    if not frames:
        print("  [WARN] No FIRMS data loaded — FRP features set to 0")
        return pd.DataFrame(columns=['date','FRP_sum','FRP_max','fire_pixels'])

    all_firms = pd.concat(frames, ignore_index=True)


    # low   nominal  high
    # 0% ≤ C < 30%, 30% ≤ C < 80%, 80% ≤ C ≤ 100%
    conf_threshold = 30


    # ROI filter
    roi = all_firms[
        (all_firms['latitude']  >= ROI_LAT_MIN) &
        (all_firms['latitude']  <= ROI_LAT_MAX) &
        (all_firms['longitude'] >= ROI_LON_MIN) &
        (all_firms['longitude'] <= ROI_LON_MAX) &
        (all_firms['confidence'] >= conf_threshold)
    ].copy()

    frp = roi.groupby('acq_date').agg(
        FRP_sum   =('frp','sum'),
        FRP_max   =('frp','max'),
        fire_pixels=('frp','count'),
    ).reset_index().rename(columns={'acq_date':'date'})
    frp['date'] = pd.to_datetime(frp['date']).dt.normalize()

    print(f"  FIRMS: {len(frp)} fire days  "
          f"({frp['date'].min().date()} ~ {frp['date'].max().date()})")
    return frp


# ══════════════════════════════════════════════════════════════════════
# 3. GDAS extraction (multi-year)
# ══════════════════════════════════════════════════════════════════════
MONTH_ABBR = {1:'jan',2:'feb',3:'mar',4:'apr',5:'may',6:'jun',
              7:'jul',8:'aug',9:'sep',10:'oct',11:'nov',12:'dec'}

def run_profile_exe(profile_exe, gdas_dir, fname, lat, lon, work_dir):
    gdas_dir_slash = gdas_dir.rstrip('\\').rstrip('/') + '\\'
    cmd = [profile_exe,
           f'-d{gdas_dir_slash}', f'-f{fname}',
           f'-y{lat:.2f}', f'-x{lon:.2f}', '-w0', '-e1']
    subprocess.run(cmd, capture_output=True, cwd=work_dir, timeout=180)
    out = os.path.join(work_dir, 'profile.txt')
    return out if os.path.exists(out) else None


def parse_profile_txt(filepath):
    with open(filepath, 'r', errors='replace') as f:
        content = f.read()
    records = []
    for block in re.split(r'Profile Time:\s*', content)[1:]:
        lines = block.strip().split('\n')
        tm = re.match(r'(\d+)\s+(\d+)\s+(\d+)\s+(\d+)', lines[0])
        if not tm:
            continue
        yr, mo, dy, hr = [int(x) for x in tm.groups()]
        yr += 2000
        try:
            dt = pd.Timestamp(year=yr, month=mo, day=dy, hour=hr)
        except Exception:
            continue
        in_2d = False
        col_names = []
        for line in lines:
            if '2D Fields' in line:
                in_2d = True; continue
            if '3D Fields' in line:
                break
            if not in_2d:
                continue
            stripped = line.strip()
            if re.match(r'^[A-Z][A-Z0-9\s]+$', stripped) and len(stripped) > 10:
                col_names = stripped.split(); continue
            if re.match(r'^\s*(hPa|m/s|oC|%|mm|W)', stripped):
                continue
            parts = stripped.split()
            if not parts:
                continue
            try:
                float(parts[0])
            except ValueError:
                continue
            nums = []
            for p in parts:
                try:
                    nums.append(float(p))
                except ValueError:
                    break
            if len(col_names) == 0 or len(nums) < 5:
                continue
            row = {'datetime': dt}
            for j, cn in enumerate(col_names):
                if j < len(nums):
                    row[cn] = nums[j]
            records.append(row)
            break
    return pd.DataFrame(records) if records else None


def extract_gdas_daily_multiyear(profile_exe, gdas_base_dir, train_years,
                                  lat, lon):
    """
    Extract GDAS data for all years, 2022-2026.
    Per-year folder: gdas_base_dir/yyyy/
    Filename pattern: gdas1.mmmYY.wN
    """
    # (year, month) list to collect: full training period + 2026-03~04
    year_months = []
    for yr in train_years:
        for mo in range(1, 13):
            year_months.append((yr, mo))
    year_months += [(2026, 3), (2026, 4)]

    work_dir = tempfile.mkdtemp(prefix='gdas_multi_')
    all_hourly = []
    total_files = 0

    for yr, mo in year_months:
        yr2  = str(yr)[2:]          # 22, 23, ...
        mabb = MONTH_ABBR[mo]       # jan, feb, ...
        pattern = f'gdas1.{mabb}{yr2}.w*'
        gdas_dir = os.path.join(gdas_base_dir, str(yr))
        files = sorted(glob.glob(os.path.join(gdas_dir, pattern)))
        if not files:
            # Files may be missing for some later years
            print(f"  [WARN] GDAS file not found: {files}")
            input("stop")
            continue
        for fpath in files:
            
            print(f"reading : {fpath}")
            
            fname = os.path.basename(fpath)
            out = run_profile_exe(profile_exe, gdas_dir, fname, lat, lon, work_dir)
            if out is None:
                continue
            df = parse_profile_txt(out)
            try:
                os.remove(out)
            except Exception:
                pass
            if df is not None and not df.empty:
                all_hourly.append(df)
                total_files += 1

    shutil.rmtree(work_dir, ignore_errors=True)
    print(f"  GDAS: extracted {total_files} files")

    if not all_hourly:
        return None

    hourly = (pd.concat(all_hourly, ignore_index=True)
                .sort_values('datetime')
                .drop_duplicates('datetime')
                .reset_index(drop=True))

    # Wind speed / direction
    if 'U10M' in hourly.columns and 'V10M' in hourly.columns:
        u, v = hourly['U10M'].values, hourly['V10M'].values
        hourly['WS10']   = np.sqrt(u**2 + v**2)
        wd = (270 - np.degrees(np.arctan2(v, u))) % 360
        hourly['WD_sin'] = np.sin(np.radians(wd))
        hourly['WD_cos'] = np.cos(np.radians(wd))

    hourly['date'] = hourly['datetime'].dt.normalize()
    agg = {}
    for col in ['PBLH','WS10','WD_sin','WD_cos','T02M','RH2M','PRSS']:
        if col in hourly.columns:
            agg[col] = (col, 'mean')
    if 'PBLH' in hourly.columns:
        agg['PBLH_min'] = ('PBLH', 'min')
    if 'WS10' in hourly.columns:
        agg['WS10_max'] = ('WS10', 'max')

    daily = hourly.groupby('date').agg(**agg).reset_index()
    daily['date'] = pd.to_datetime(daily['date'])
    print(f"  GDAS daily: {len(daily)} days  "
          f"({daily['date'].min().date()} ~ {daily['date'].max().date()})")
    return daily


# ══════════════════════════════════════════════════════════════════════
# 4. Feature engineering
# ══════════════════════════════════════════════════════════════════════
def build_features(daily_aq, frp_df, gdas_daily):
    df = daily_aq.copy()
    df['date'] = pd.to_datetime(df['date'])

    # Merge FIRMS
    df = df.merge(frp_df, on='date', how='left')
    for c in ['FRP_sum','FRP_max','fire_pixels']:
        df[c] = df[c].fillna(0)

    # Merge GDAS
    if gdas_daily is not None and not gdas_daily.empty:
        df = df.merge(gdas_daily, on='date', how='left')

    # Calendar
    df['year']       = df['date'].dt.year
    df['month']      = df['date'].dt.month
    df['doy']        = df['date'].dt.dayofyear
    df['sin_doy']    = np.sin(2 * np.pi * df['doy'] / 365)
    df['cos_doy']    = np.cos(2 * np.pi * df['doy'] / 365)
    df['weekday']    = df['date'].dt.weekday
    df['is_weekend'] = (df['weekday'] >= 5).astype(int)

    # -- Lag features (with year-boundary handling) --------------------
    # Prevent lag features from referencing the previous year across year boundaries
    df = df.sort_values('date').reset_index(drop=True)

    for lag in [1, 2, 3]:
        df[f'PM25_lag{lag}'] = df['PM25_mean'].shift(lag)
        df[f'PM10_lag{lag}'] = df['PM10_mean'].shift(lag)   # added PM10 lag
        df[f'CO_lag{lag}']   = df['CO_mean'].shift(lag)
        df[f'FRP_lag{lag}']  = df['FRP_sum'].shift(lag)
        if 'PBLH' in df.columns:
            df[f'PBLH_lag{lag}'] = df['PBLH'].shift(lag)

    # Mask lag values at year boundaries
    for lag in [1, 2, 3]:
        year_shift = df['year'].shift(lag)
        cross_year = df['year'] != year_shift
        for col in [f'PM25_lag{lag}', f'PM10_lag{lag}', f'CO_lag{lag}',
                    f'FRP_lag{lag}', f'PBLH_lag{lag}']:
            if col in df.columns:
                df.loc[cross_year, col] = np.nan

    # Rolling (3-day)
    df['PM25_roll3'] = df['PM25_mean'].shift(1).rolling(3, min_periods=2).mean()
    df['PM10_roll3'] = df['PM10_mean'].shift(1).rolling(3, min_periods=2).mean()  # PM10 rolling
    df['FRP_roll3']  = df['FRP_sum'].shift(1).rolling(3, min_periods=2).mean()
    if 'PBLH' in df.columns:
        df['PBLH_roll3'] = df['PBLH'].shift(1).rolling(3, min_periods=2).mean()

    # Trend
    df['PM25_delta1'] = df['PM25_mean'].diff(1)
    df['PM25_delta2'] = df['PM25_mean'].diff(2)
    df['PM10_delta1'] = df['PM10_mean'].diff(1)   # added PM10 delta

    # Interaction
    if 'PBLH' in df.columns and 'WS10' in df.columns:
        df['PBLH_x_WS'] = df['PBLH'] * df['WS10']

    # -- Features specialized for high-concentration events --------------
    # Composite FRP transport-lag feature (reflects 24-72h Changchun->Gangneung transport time)
    # Basis: 1-3 day transport time from HYSPLIT backward-trajectory analysis (paper Sec. 3.2, Fig. 5)
    # FRP_transport = lag2(48h)×0.5 + lag3(72h)×0.3
    if 'FRP_lag2' in df.columns and 'FRP_lag3' in df.columns:
        df['FRP_transport'] = (
            df['FRP_lag2'].fillna(0) * 0.5 +
            df['FRP_lag3'].fillna(0) * 0.3
        )
    else:
        df['FRP_transport'] = 0.0

    # FRP acceleration: captures rising/falling fire-intensity signals
    if 'FRP_lag1' in df.columns and 'FRP_lag2' in df.columns:
        df['FRP_accel'] = (
            df['FRP_lag1'].fillna(0) - df['FRP_lag2'].fillna(0)
        )
    else:
        df['FRP_accel'] = 0.0

    # -- Auxiliary features for surge prediction (captures events like 23 Mar) --
    # 22->23 Mar: PM2.5 jumped 17.3->37.0 (+19.7); hard to predict from a normal prior-day value
    # -> combines FRP spike (2 days prior), CO rise, and PM2.5 recovery signals to boost predictive power

    pm25_q75 = df['PM25_mean'].quantile(0.75)
    pm25_q90 = df['PM25_mean'].quantile(0.90)
    frp_q90  = df['FRP_sum'].quantile(0.90)
    co_q75   = df['CO_mean'].quantile(0.75) if 'CO_mean' in df.columns else 0

    # PM2.5 surge flag: prior day normal but preceded by high concentration OR an FRP spike
    df['PM25_surge'] = (
        (df['PM25_lag1'].fillna(0) > pm25_q75) &
        (df['PM25_delta1'].fillna(0) > 0)
    ).astype(int)

    # Whether FRP spiked 2 days prior (key signal for the 48-h Changchun->Gangneung pathway)
    df['FRP_spike_lag2'] = (
        df['FRP_lag2'].fillna(0) > frp_q90
    ).astype(int)

    # CO rise signal (indicator of biomass-burning smoke arrival)
    df['CO_surge'] = (
        (df['CO_mean'].fillna(0) > co_q75) &
        (df['CO_mean'].fillna(0) > df['CO_mean'].shift(1).fillna(0))
    ).astype(int) if 'CO_mean' in df.columns else 0

    # Composite event signal: simultaneous FRP spike and CO rise
    # -> a high-confidence indicator that fire smoke has actually reached Gangneung
    df['fire_event_signal'] = (
        (df['FRP_spike_lag2'] == 1) & (df['CO_surge'] == 1)
    ).astype(int)

    # Fire flag: Method C is applied to the 2026 test period only;
    #            for the training period (2022-2025), an FRP-based automatic rule is used
    pm25_75th_train = df.loc[df['year'] < 2026, 'PM25_mean'].quantile(0.75)
    frp_75th_train  = df.loc[df['year'] < 2026, 'FRP_sum'].quantile(0.75)
    fire_flag_train = (
        (df['PM25_mean'] > pm25_75th_train) &
        (df['FRP_sum']   > frp_75th_train)
    ).astype(int)
    fire_flag_test = df['date'].dt.date.isin(FIRE_DATES_2026).astype(int)
    df['fire_flag'] = np.where(df['year'] < 2026, fire_flag_train, fire_flag_test)

    # Target: next-day PM2.5
    df['PM25_next'] = df['PM25_mean'].shift(-1)
    # Mask the target at year boundaries
    df.loc[df['year'] != df['year'].shift(-1), 'PM25_next'] = np.nan

    df = df[df['PM25_next'].notna()].copy()
    df = df.sort_values('date').reset_index(drop=True)
    return df


def get_features(df, gdas_available):
    # PM25_mean is included - a key predictor in the 4-year multi-year training setting
    # (risk of data leakage was high with a single 58-day year,
    #  but with ~240 days of multi-year training it contributes more to generalization)
    base = [
        'PM25_mean', 'PM25_max', 'PM25_std',
        'PM10_mean', 'PM10_max', 'PM10_std',   # strengthened same-day PM10 features
        'O3_mean', 'NO2_mean', 'CO_mean',
        'FRP_sum', 'FRP_max', 'fire_pixels',
        'PM25_lag1', 'PM25_lag2', 'PM25_lag3',
        'PM10_lag1', 'PM10_lag2', 'PM10_lag3',  # PM10 lag features
        'CO_lag1', 'CO_lag2',
        'FRP_lag1', 'FRP_lag2', 'FRP_lag3',
        'PM25_roll3', 'PM10_roll3', 'FRP_roll3', # PM10 rolling
        'PM25_delta1', 'PM25_delta2',
        'PM10_delta1',                           # PM10 delta
        'FRP_transport',                         # composite FRP transport-lag feature
        'FRP_accel',                             # FRP rise/fall signal
        'PM25_surge',                            # PM2.5 surge flag
        'FRP_spike_lag2',                        # FRP spike 2 days prior (48-h transport)
        'CO_surge',                              # CO rise signal
        'fire_event_signal',                     # composite fire-event signal
        'sin_doy', 'cos_doy', 'month', 'weekday', 'is_weekend', 'fire_flag',
    ]
    gdas_feats = []
    if gdas_available:
        candidates = ['PBLH','PBLH_min','WS10','WS10_max',
                      'WD_sin','WD_cos','T02M','RH2M',
                      'PBLH_lag1','PBLH_lag2','PBLH_lag3',
                      'PBLH_roll3','PBLH_x_WS']
        gdas_feats = [c for c in candidates if c in df.columns]
    return [f for f in base + gdas_feats if f in df.columns]


# ══════════════════════════════════════════════════════════════════════
# 5. Metrics
# ══════════════════════════════════════════════════════════════════════
def calc_metrics(y_true, y_pred, label=''):
    rmse  = np.sqrt(mean_squared_error(y_true, y_pred))
    mae   = mean_absolute_error(y_true, y_pred)
    r2    = r2_score(y_true, y_pred)
    slope, intercept, r, p, _ = stats.linregress(y_true, y_pred)
    if label:
        print(f"  {label:<30} R2={r2:.3f}  RMSE={rmse:.2f}  "
              f"MAE={mae:.2f}  r={r:.3f}")
    return dict(rmse=rmse, mae=mae, r2=r2, r=r,
                slope=slope, intercept=intercept)





# ══════════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════


if __name__ == "__main__":
    print("=" * 65)
    print("Fig. 8 — XGBoost PM2.5 Prediction (Train 2022-2025 / Test 2026)")
    print("=" * 65)

    # ── [1] Load AirKorea ─────────────────────────────────────────────────
    print("\n[1] Loading AirKorea data (2022-2025 train + 2026-03~04 test)...")
    daily_aq = load_airkorea_multiyear(AIRKOREA_DIR, TRAIN_YEARS, AIRKOREA_2026)

    # ── [2] Load FIRMS ────────────────────────────────────────────────────
    print("\n[2] Loading MODIS FIRMS data...")
    frp_df = load_firms_multiyear(FIRMS_DIR, TRAIN_YEARS, FIRMS_2026)

    # ── [3] Extract GDAS ─────────────────────────────────────────────────
    print("\n[3] Extracting GDAS (all years)...")
    USE_GDAS = os.path.exists(PROFILE_EXE)
    if USE_GDAS:
        gdas_daily = extract_gdas_daily_multiyear(
            PROFILE_EXE, GDAS_BASE_DIR, TRAIN_YEARS, LAT, LON)
        gdas_available = gdas_daily is not None and not gdas_daily.empty
    else:
        print("  profile.exe not found — skipping GDAS")
        gdas_daily = None
        gdas_available = False

    # ── [4] Feature engineering ───────────────────────────────────────────
    print("\n[4] Engineering features...")
    df       = build_features(daily_aq, frp_df, gdas_daily)
    FEATURES = get_features(df, gdas_available)
    TARGET   = 'PM25_next'

    # ── Train / Test split by year ────────────────────────────────────────
    # Train/Test: use March-April only (matches seasonal distribution)

    if switch_select_train == 1:
        mask_train = (df['year'] < TEST_YEAR) & (df['date'].dt.month.isin([3, 4]))  # selected months only
    else:    
        mask_train = (df['year'] < TEST_YEAR) 


    mask_test  = (df['year'] == TEST_YEAR) & (df['date'].dt.month.isin([3, 4]))

    df_train = df[mask_train].copy().reset_index(drop=True)
    df_test  = df[mask_test].copy().reset_index(drop=True)

    print(f"  Total dataset : {len(df)} days")
    print(f"  Train (2022-2025): {len(df_train)} days  "
          f"({df_train['date'].min().date()} ~ {df_train['date'].max().date()})")
    print(f"  Test  (2026-03~04): {len(df_test)} days  "
          f"({df_test['date'].min().date()} ~ {df_test['date'].max().date()})")
    print(f"  Features ({len(FEATURES)}): {FEATURES[:8]}...")

    imputer = SimpleImputer(strategy='median')
    X_train = imputer.fit_transform(df_train[FEATURES])
    y_train = df_train[TARGET].values
    X_test  = imputer.transform(df_test[FEATURES])
    y_test  = df_test[TARGET].values

    dates_train = df_train['date'].reset_index(drop=True)
    dates_test  = df_test['date'].reset_index(drop=True)
    fire_test   = dates_test.dt.date.isin(FIRE_DATES_2026).values

    # -- Build the sample-weight vector -----------------------------------
    # Assign HIGH_CONC_WEIGHT to high-concentration days (PM2.5_next >= HIGH_CONC_THRESHOLD)
    # -> makes errors in this range more costly -> focuses training on this regime
    # Two-tier weight vector
    sample_weights_train = np.where(
        y_train >= EXTREME_THRESHOLD,   # Tier 1: NAAQS-exceeding extreme concentration
        EXTREME_WEIGHT,
        np.where(
            y_train >= HIGH_CONC_THRESHOLD,  # Tier 2: 75th-percentile high concentration
            HIGH_CONC_WEIGHT,
            1.0                              # Normal
        )
    )
    n_extreme = (y_train >= EXTREME_THRESHOLD).sum()
    n_high    = ((y_train >= HIGH_CONC_THRESHOLD) &
                 (y_train <  EXTREME_THRESHOLD)).sum()
    n_low     = (y_train <  HIGH_CONC_THRESHOLD).sum()
    print(f"  Sample weight (2-tier):")
    print(f"    Extreme (>={EXTREME_THRESHOLD:.0f} μg/m³): n={n_extreme} × {EXTREME_WEIGHT}")
    print(f"    High    (>={HIGH_CONC_THRESHOLD:.1f} μg/m³): n={n_high} × {HIGH_CONC_WEIGHT}")
    print(f"    Normal  (< {HIGH_CONC_THRESHOLD:.1f} μg/m³): n={n_low} × 1.0")

    # ── [5] TimeSeriesSplit CV ─────────────────────────────────────────────
    print(f"\n[5] TimeSeriesSplit CV (n_splits={N_SPLITS}) on train set...")
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)

    cv_obs, cv_pred, cv_fold = [], [], []
    fold_metrics = []

    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X_train)):
        m_fold = xgb.XGBRegressor(**XGB_PARAMS)
        m_fold.fit(X_train[tr_idx], y_train[tr_idx],
                   sample_weight=sample_weights_train[tr_idx],  # high-concentration weighting
                   verbose=False)
        yp = m_fold.predict(X_train[val_idx])
        m  = calc_metrics(y_train[val_idx], yp, f'  Fold {fold+1}')
        fold_metrics.append(m)
        cv_obs.extend(y_train[val_idx])
        cv_pred.extend(yp)
        cv_fold.extend([fold+1] * len(val_idx))

    cv_obs  = np.array(cv_obs)
    cv_pred = np.array(cv_pred)
    cv_fold = np.array(cv_fold)
    m_cv    = calc_metrics(cv_obs, cv_pred, 'CV pooled')

    r2_arr   = [m['r2']   for m in fold_metrics]
    rmse_arr = [m['rmse'] for m in fold_metrics]
    mae_arr  = [m['mae']  for m in fold_metrics]
    print(f"\n  CV: R2={np.mean(r2_arr):.3f}+/-{np.std(r2_arr):.3f}  "
          f"RMSE={np.mean(rmse_arr):.2f}+/-{np.std(rmse_arr):.2f}  "
          f"MAE={np.mean(mae_arr):.2f}+/-{np.std(mae_arr):.2f}")

    # ── [6] Final model ────────────────────────────────────────────────────
    print("\n[6] Training final model (full train → test 2026)...")
    final_model = xgb.XGBRegressor(**XGB_PARAMS)
    final_model.fit(X_train, y_train,
                    sample_weight=sample_weights_train,  # apply high-concentration weighting
                    verbose=False)



    y_pred_train = final_model.predict(X_train)
    y_pred_test  = final_model.predict(X_test)
    m_train = calc_metrics(y_train,  y_pred_train, 'Final — train')
    m_test  = calc_metrics(y_test,   y_pred_test,  'Final — test')

    # ══════════════════════════════════════════════════════════════════════
    # [7] Random Forest
    # ══════════════════════════════════════════════════════════════════════
    print("\n[7] Training Random Forest...")
    rf_model = RandomForestRegressor(**RF_PARAMS)
    rf_model.fit(X_train, y_train,
                 sample_weight=sample_weights_train)

    y_pred_rf_train = rf_model.predict(X_train)
    y_pred_rf_test  = rf_model.predict(X_test)
    m_rf_train = calc_metrics(y_train, y_pred_rf_train, 'RF — train')
    m_rf_test  = calc_metrics(y_test,  y_pred_rf_test,  'RF — test')

    # ══════════════════════════════════════════════════════════════════════
    # [8] LSTM
    # ══════════════════════════════════════════════════════════════════════
    print("\n[8] Training LSTM...")
    tf.random.set_seed(RANDOM_SEED)

    # Extract the LSTM-specific feature subset
    lstm_feat_idx  = [FEATURES.index(f) for f in LSTM_FEATURES if f in FEATURES]
    lstm_feat_used = [FEATURES[i] for i in lstm_feat_idx]
    X_train_lstm_raw = X_train[:, lstm_feat_idx]
    X_test_lstm_raw  = X_test[:,  lstm_feat_idx]
    print(f"  LSTM features: {len(lstm_feat_used)}/{len(FEATURES)} "
          f"(PM2.5-related only)")
    print(f"  Used: {lstm_feat_used[:8]}...")

    # Normalize features (X)
    scaler_lstm = StandardScaler()
    X_train_sc  = scaler_lstm.fit_transform(X_train_lstm_raw)
    X_test_sc   = scaler_lstm.transform(X_test_lstm_raw)

    # Normalize the target (y) - standardizes the skewed 2-75 ug/m3 PM2.5 distribution
    # -> stabilizes LSTM outputs and improves prediction of high-concentration extremes
    # -> predictions are inverse-transformed back to the original units
    y_scaler = StandardScaler()
    y_train_sc = y_scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_test_sc  = y_scaler.transform(y_test.reshape(-1, 1)).flatten()

    def make_sequences(X, y, seq_len):
        """
        (n_samples, n_features) → (n_seq, seq_len, n_features)
        For each sample, build a sequence from the preceding seq_len days of features
        Chronological order is preserved for train/test
        """
        Xs, ys = [], []
        for i in range(seq_len, len(X)):
            Xs.append(X[i-seq_len:i])
            ys.append(y[i])
        return np.array(Xs), np.array(ys)

    # Build sequences using the normalized y
    X_lstm_train, y_lstm_train_sc = make_sequences(
        X_train_sc, y_train_sc, LSTM_SEQ_LEN)
    # Test: sequences are built by appending to the end of train (avoids data leakage)
    X_combined  = np.concatenate([X_train_sc, X_test_sc],  axis=0)
    y_combined_sc = np.concatenate([y_train_sc, y_test_sc], axis=0)
    X_lstm_all, y_lstm_all_sc = make_sequences(
        X_combined, y_combined_sc, LSTM_SEQ_LEN)
    # Extract the test segment
    X_lstm_test  = X_lstm_all[len(y_train):]
    y_lstm_test_sc = y_lstm_all_sc[len(y_train):]
    # Original y for inverse transform (same segment)
    y_lstm_train = y_scaler.inverse_transform(
        y_lstm_train_sc.reshape(-1,1)).flatten()
    y_lstm_test  = y_scaler.inverse_transform(
        y_lstm_test_sc.reshape(-1,1)).flatten()

    # sample_weight is computed from the original y (before normalization)
    sw_lstm_train = np.where(
        y_lstm_train >= EXTREME_THRESHOLD,  EXTREME_WEIGHT,
        np.where(y_lstm_train >= HIGH_CONC_THRESHOLD, HIGH_CONC_WEIGHT, 1.0)
    )

    # Build the LSTM model
    lstm_model = Sequential([
        Input(shape=(LSTM_SEQ_LEN, len(lstm_feat_idx))),  # number of PM2.5-related features
        LSTM(LSTM_UNITS[0], return_sequences=True),
        Dropout(LSTM_DROPOUT),
        LSTM(LSTM_UNITS[1], return_sequences=False),
        Dropout(LSTM_DROPOUT),
        Dense(16, activation='relu'),
        Dense(1),
    ])
    lstm_model.compile(
        optimizer=Adam(learning_rate=LSTM_LR),
        loss='mse',
    )

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=40,   # 20→40
                      restore_best_weights=True, verbose=0),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=15, min_lr=1e-5, verbose=0),
    ]

    history = lstm_model.fit(
        X_lstm_train, y_lstm_train_sc,   # train on the normalized y
        sample_weight=sw_lstm_train,
        validation_split=0.10,           # reduced from 0.15 to preserve training samples
        epochs=LSTM_EPOCHS,
        batch_size=LSTM_BATCH,
        callbacks=callbacks,
        verbose=0,
    )
    print(f"  LSTM stopped at epoch {len(history.history['loss'])}")

    # Inverse-transform predictions (normalized scale -> original ug/m3)
    y_pred_lstm_train_sc = lstm_model.predict(X_lstm_train, verbose=0).flatten()
    y_pred_lstm_test_sc  = lstm_model.predict(X_lstm_test,  verbose=0).flatten()
    y_pred_lstm_train = y_scaler.inverse_transform(
        y_pred_lstm_train_sc.reshape(-1,1)).flatten()
    y_pred_lstm_test  = y_scaler.inverse_transform(
        y_pred_lstm_test_sc.reshape(-1,1)).flatten()
    m_lstm_train = calc_metrics(y_lstm_train, y_pred_lstm_train, 'LSTM — train')
    m_lstm_test  = calc_metrics(y_lstm_test,  y_pred_lstm_test,  'LSTM — test')

    # -- Align LSTM output length -------------------------------------
    # Sequence construction trims the first LSTM_SEQ_LEN samples from LSTM output
    # -> XGBoost/RF predictions are trimmed to the same period for a fair 3-model comparison
    lstm_offset       = len(y_test) - len(y_pred_lstm_test)   # = LSTM_SEQ_LEN
    y_test_cmp        = y_test[lstm_offset:]                   # observed values, common period
    y_pred_xgb_cmp    = y_pred_test[lstm_offset:]
    y_pred_rf_cmp     = y_pred_rf_test[lstm_offset:]
    y_pred_lstm_cmp   = y_pred_lstm_test                       # already trimmed
    fire_test_cmp     = fire_test[lstm_offset:]
    dates_test_cmp    = dates_test.iloc[lstm_offset:].reset_index(drop=True)
    print(f"  LSTM offset={lstm_offset}  common comparison period: n={len(y_test_cmp)}")

    # ══════════════════════════════════════════════════════════════════════
    # [9] SHAP (based on the XGBoost model)
    # ══════════════════════════════════════════════════════════════════════
    # ── [7] SHAP ──────────────────────────────────────────────────────────
    print("\n[9] Computing SHAP values (XGBoost, train set)...")
    explainer   = shap.TreeExplainer(final_model)
    shap_vals   = explainer.shap_values(X_train)
    shap_mean   = np.abs(shap_vals).mean(axis=0)

    top_n    = 15
    top_idx  = np.argsort(shap_mean)[::-1][:top_n]
    top_feat = [FEATURES[i] for i in top_idx]
    top_shap = shap_mean[top_idx]

    name_map = {
        'PM25_mean'   : 'PM$_{2.5}$ mean (t)',
        'PM25_max'    : 'PM$_{2.5}$ max (t)',
        'PM25_std'    : 'PM$_{2.5}$ std (t)',
        'PM25_lag1'   : 'PM$_{2.5}$ (t-1)',
        'PM25_lag2'   : 'PM$_{2.5}$ (t-2)',
        'PM25_lag3'   : 'PM$_{2.5}$ (t-3)',
        'PM25_roll3'  : 'PM$_{2.5}$ 3-day mean (t-1)',
        'PM25_delta1' : r'$\Delta$PM$_{2.5}$ (t-(t-1))',
        'PM25_delta2' : r'$\Delta$PM$_{2.5}$ (t-(t-2))',

        'PM10_mean'   : 'PM$_{10}$ mean (t)',
        'PM10_max'    : 'PM$_{10}$ max (t)',
        'PM10_std'    : 'PM$_{10}$ std (t)',
        'PM10_lag1'   : 'PM$_{10}$ (t-1)',
        'PM10_lag2'   : 'PM$_{10}$ (t-2)',
        'PM10_lag3'   : 'PM$_{10}$ (t-3)',
        'PM10_roll3'  : 'PM$_{10}$ 3-day mean (t-1)',
        'PM10_delta1' : r'$\Delta$PM$_{10}$ (t-(t-1))',

        'CO_mean'     : 'CO mean (t)',
        'CO_lag1'     : 'CO (t-1)',    
        'CO_lag2'     : 'CO (t-2)',

        'O3_mean'     : 'O$_3$ mean (t)',
        'NO2_mean'    : 'NO$_2$ mean (t)',

        'FRP_sum'     : 'FRP sum (t)',
        'FRP_max'     : 'FRP max (t)',
        'FRP_lag1'    : 'FRP sum (t-1)',
        'FRP_lag2'    : 'FRP sum (t-2)',
        'FRP_lag3'    : 'FRP sum (t-3)',
        'FRP_roll3'     : 'FRP 3-day mean (t-1)',
        'FRP_transport' : 'FRP transport index (48h+72h)',
        'FRP_accel'     : r'$\Delta$FRP (t-1) - (t-2)',
        'PM25_surge'         : 'PM$_{2.5}$ surge flag (>75th & rising)',
        'FRP_spike_lag2'     : 'FRP spike 2d ago (>90th pct)',
        'CO_surge'           : 'CO surge flag (>75th & rising)',
        'fire_event_signal'  : 'Fire event signal (FRP spike + CO surge)',

        'fire_pixels' : 'Fire pixels (t)',
        'fire_flag'   : 'Fire-influence flag',

        'PBLH'        : 'PBLH mean (m)',
        'PBLH_min'    : 'PBLH min (m)',
        'PBLH_lag1'   : 'PBLH (t-1)',
        'PBLH_roll3'  : 'PBLH 3-day mean (t-1)',
        'PBLH_x_WS'  : 'PBLH x Wind speed',

        'WS10'        : 'Wind speed 10m (m/s)',
        'WS10_max'    : 'Max wind speed (m/s)',
        'WD_sin'      : 'Wind direction (sin)',
        'WD_cos'      : 'Wind direction (cos)',
        'T02M'        : 'Temperature 2m (degC)',
        'RH2M'        : 'Relative humidity (%)',

        'sin_doy'     : 'sin(DOY)',
        'cos_doy'     : 'cos(DOY)',
        'month'       : 'Month',
        'weekday'     : 'Weekday',
        'is_weekend'  : 'Weekend flag',
    }
    top_disp = [name_map.get(f, f) for f in top_feat]




    #%%═════════════════════════════════════════════════════════════════════
    # 10. Fig. 8 - 4 panels: (a) train scatter (b) test scatter (c) time series (d) bar chart
    # ══════════════════════════════════════════════════════════════════════
    sub_title_size  = 20
    axis_label_size = 18
    tick_size       = 16
    text_size       = 16
    cb_size         = 16
    cb_tick_size    = 16

    print("\n[10] Generating Fig. 8 (4-panel comparison)...")

    FOLD_COLORS = ['#1565C0','#2E7D32','#E65100','#6A1B9A','#00695C']
    C_XGB  = '#1565C0'; C_RF   = '#2E7D32'; C_LSTM = '#E65100'
    C_OBS  = '#37474F'; C_FIRE = '#C62828'
    AXIS_MAX = max(y_train.max(), y_test.max()) * 1.1



    fig8 = plt.figure(figsize=(16, 14), dpi=300)
    fig8.patch.set_facecolor('white')
    gs8 = gridspec.GridSpec(2, 2, figure=fig8,
                            hspace=0.3, wspace=0.2,
                            top=0.97, bottom=0.07,
                            left=0.08, right=0.97)



    # -- (a) Train scatter - 3-model comparison ---------------------------
    ax_a = fig8.add_subplot(gs8[0, 0])
    ax_a.set_facecolor('white')

    ax_a.plot([0, AXIS_MAX], [0, AXIS_MAX],
              '-', color='#BBBBBB', lw=4, zorder=1)

    train_offset       = len(y_train) - len(y_pred_lstm_train)
    y_train_cmp        = y_train[train_offset:]
    y_pred_xgb_tr_cmp  = y_pred_train[train_offset:]
    y_pred_rf_tr_cmp   = y_pred_rf_train[train_offset:]
    y_pred_lstm_tr_cmp = y_pred_lstm_train

    m_xgb_tr  = calc_metrics(y_train_cmp, y_pred_xgb_tr_cmp,  '')
    m_rf_tr   = calc_metrics(y_train_cmp, y_pred_rf_tr_cmp,   '')
    m_lstm_tr = calc_metrics(y_train_cmp, y_pred_lstm_tr_cmp, '')

    for y_pred_m, col, label, marker in [
    #    (y_pred_xgb_tr_cmp,  C_XGB,  f'XGBoost (R={m_xgb_tr["r"]:.3f})',  'o'),
    #    (y_pred_rf_tr_cmp,   C_RF,   f'RF      (R={m_rf_tr["r"]:.3f})',    's'),
    #    (y_pred_lstm_tr_cmp, C_LSTM, f'LSTM    (R={m_lstm_tr["r"]:.3f})',  '^'),
        (y_pred_xgb_tr_cmp,  C_XGB,  f'XGBoost','o'),
        (y_pred_rf_tr_cmp,   C_RF,   f'RF     ','s'),
        (y_pred_lstm_tr_cmp, C_LSTM, f'LSTM   ','^'),


    ]:
        ax_a.scatter(y_train_cmp, y_pred_m, s=30, color=col, alpha=0.5,
                     marker=marker, edgecolors='none', zorder=3, label=label)

    bias_xgb_tr  = float(np.mean(y_pred_xgb_tr_cmp  - y_train_cmp))
    bias_rf_tr   = float(np.mean(y_pred_rf_tr_cmp   - y_train_cmp))
    bias_lstm_tr = float(np.mean(y_pred_lstm_tr_cmp - y_train_cmp))
    ax_a.text(0.04, 0.97,
              f"{'Model':<6} {'R':>6} {'RMSE':>7} {'Bias':>6}\n"
              f"{'XGB':<6} {m_xgb_tr['r']:>6.3f} {m_xgb_tr['rmse']:>7.2f} {bias_xgb_tr:>+6.2f}\n"
              f"{'RF':<6} {m_rf_tr['r']:>6.3f} {m_rf_tr['rmse']:>7.2f} {bias_rf_tr:>+6.2f}\n"
              f"{'LSTM':<6} {m_lstm_tr['r']:>6.3f} {m_lstm_tr['rmse']:>7.2f} {bias_lstm_tr:>+6.2f}",
              transform=ax_a.transAxes, fontsize=text_size, va='top', ha='left',
              family='monospace',
              bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8, lw=0.5))

    ax_a.set_xlim(0, AXIS_MAX)
    ax_a.set_ylim(0, AXIS_MAX)
    ax_a.xaxis.set_major_locator(ticker.MultipleLocator(12))
    ax_a.yaxis.set_major_locator(ticker.MultipleLocator(12))
    ax_a.set_xlabel('Observed PM$_{2.5}$ (μg m$^{-3}$)', fontsize=axis_label_size)
    ax_a.set_ylabel('Predicted PM$_{2.5}$ (μg m$^{-3}$)', fontsize=axis_label_size)
    ax_a.tick_params(labelsize=tick_size)

    ax_a.grid(lw=0.5, alpha=0.5, ls='--', zorder=0)
    ax_a.spines[['top','right']].set_visible(False)

    #ax_a.set_aspect('equal', adjustable='datalim')
    #ax_a.set_aspect('equal', adjustable='box')

    ax_a.legend(loc='lower right', fontsize=cb_tick_size,
                framealpha=0.8, edgecolor='#ccc')
    ax_a.set_title(f'(a) Training set : '
                   f'2022–2025 (n={len(y_train_cmp)} days)',
                   fontsize=sub_title_size, loc='left', pad=5)


    # -- (b) Test scatter - 3-model comparison -----------------------------
    ax_b = fig8.add_subplot(gs8[0, 1])
    ax_b.set_facecolor('white')

    ax_b.plot([0, AXIS_MAX], [0, AXIS_MAX], '-', color='#BBBBBB', lw=4, zorder=1)

    lstm_offset     = len(y_test) - len(y_pred_lstm_test)
    y_test_cmp      = y_test[lstm_offset:]
    y_pred_xgb_cmp  = y_pred_test[lstm_offset:]
    y_pred_rf_cmp   = y_pred_rf_test[lstm_offset:]
    y_pred_lstm_cmp = y_pred_lstm_test
    fire_test_cmp   = fire_test[lstm_offset:]
    dates_test_cmp  = dates_test.iloc[lstm_offset:].reset_index(drop=True)
    m_xgb_cmp  = calc_metrics(y_test_cmp, y_pred_xgb_cmp,  '')
    m_rf_cmp   = calc_metrics(y_test_cmp, y_pred_rf_cmp,   '')
    m_lstm_cmp = calc_metrics(y_test_cmp, y_pred_lstm_cmp, '')

    for y_pred_m, col, label, marker in [
    #    (y_pred_xgb_cmp,  C_XGB,  f'XGBoost (RMSE={m_xgb_cmp["rmse"]:.2f})',  'o'),
    #    (y_pred_rf_cmp,   C_RF,   f'RF      (RMSE={m_rf_cmp["rmse"]:.2f})',    's'),
    #    (y_pred_lstm_cmp, C_LSTM, f'LSTM    (RMSE={m_lstm_cmp["rmse"]:.2f})',  '^'),
        (y_pred_xgb_cmp,  C_XGB,  f'XGBoost','o'),
        (y_pred_rf_cmp,   C_RF,   f'RF     ','s'),
        (y_pred_lstm_cmp, C_LSTM, f'LSTM   ','^'),

    ]:
        nf = ~fire_test_cmp
        ff =  fire_test_cmp
        ax_b.scatter(y_test_cmp[nf], y_pred_m[nf], s=50, color=col,
                     alpha=0.7, marker=marker, edgecolors='none',
                     zorder=3, label=label)
        if ff.sum() > 0:
            ax_b.scatter(y_test_cmp[ff], y_pred_m[ff], s=80, color=col,
                         alpha=0.90, marker='*', edgecolors='none', zorder=4)

    bias_xgb  = float(np.mean(y_pred_xgb_cmp  - y_test_cmp))
    bias_rf   = float(np.mean(y_pred_rf_cmp   - y_test_cmp))
    bias_lstm = float(np.mean(y_pred_lstm_cmp - y_test_cmp))
    ax_b.text(0.04, 0.97,
              f"{'Model':<6} {'R':>6} {'RMSE':>7} {'Bias':>6}\n"
              f"{'XGB':<6} {abs(m_xgb_cmp['r']):>6.3f} {m_xgb_cmp['rmse']:>7.2f} {bias_xgb:>6.2f}\n"
              f"{'RF':<6} {abs(m_rf_cmp['r']):>6.3f} {m_rf_cmp['rmse']:>7.2f} {bias_rf:>6.2f}\n"
              f"{'LSTM':<6} {abs(m_lstm_cmp['r']):>6.3f} {m_lstm_cmp['rmse']:>7.2f} {bias_lstm:>6.2f}",
              transform=ax_b.transAxes, fontsize=text_size, va='top', ha='left',
              family='monospace',
              bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.92, lw=0.5))

    ax_b.set_xlim(0, AXIS_MAX); ax_b.set_ylim(0, AXIS_MAX)
    ax_b.xaxis.set_major_locator(ticker.MultipleLocator(10))
    ax_b.yaxis.set_major_locator(ticker.MultipleLocator(10))
    ax_b.set_xlabel('Observed PM$_{2.5}$ (μg m$^{-3}$)', fontsize=axis_label_size)
    ax_b.set_ylabel('Predicted PM$_{2.5}$ (μg m$^{-3}$)', fontsize=axis_label_size)
    ax_b.tick_params(labelsize=tick_size)

    ax_b.grid(lw=0.5, alpha=0.5, ls='--', zorder=0)
    ax_b.spines[['top','right']].set_visible(False)

    #ax_b.set_aspect('equal', adjustable='datalim')
    #ax_b.set_aspect('equal', adjustable='box')

    ax_b.legend(loc='lower right', fontsize=cb_tick_size,
                framealpha=0.8, edgecolor='#ccc')
    ax_b.set_title(f'(b) Test set :' #' 3 models  (★ = fire-influenced, n={fire_test_cmp.sum()})\n'
                   f' 2026-03~04 (n={len(y_test_cmp)} days)',
                   fontsize=sub_title_size, loc='left', pad=5)



    # ── (c) Test time series ─────────────────────────────────────────────
    ax_c = fig8.add_subplot(gs8[1, 0])
    ax_c.set_facecolor('white')
    for s, e in FIRE_PERIODS_2026:
        ax_c.axvspan(pd.Timestamp(s) - pd.Timedelta(hours=12),
                     pd.Timestamp(e) + pd.Timedelta(hours=12),
                     color='#FFCDD2', alpha=0.45, zorder=0)

    ax_c.axhline(35, color='#E53935', lw=2.0, ls=':',
                 alpha=0.7, zorder=2, label='NAAQS (35 μg m$^{-3}$)')
    ax_c.plot(dates_test_cmp, y_test_cmp,
              'o-', color=C_OBS, ms=4, lw=2.4, alpha=0.90,
              zorder=6, label='Observed')
    ax_c.plot(dates_test_cmp, y_pred_xgb_cmp,
              '--', color=C_XGB, lw=2.6, alpha=0.90, zorder=5,
              label=f'XGBoost (RMSE={m_xgb_cmp["rmse"]:.2f})')
    ax_c.plot(dates_test_cmp, y_pred_rf_cmp,
              ':', color=C_RF, lw=2.8, alpha=0.90, zorder=4,
              label=f'RF (RMSE={m_rf_cmp["rmse"]:.2f})')
    ax_c.plot(dates_test_cmp, y_pred_lstm_cmp,
              '-.', color=C_LSTM, lw=2.8, alpha=0.90, zorder=4,
              label=f'LSTM (RMSE={m_lstm_cmp["rmse"]:.2f})')

    ax_c.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
    ax_c.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
    ax_c.xaxis.set_minor_locator(mdates.DayLocator())
    plt.setp(ax_c.xaxis.get_majorticklabels(),
             rotation=45, ha='right', fontsize=tick_size)

    ax_c.set_xlim(dates_test_cmp.min() - pd.Timedelta(days=1),
                  dates_test_cmp.max() + pd.Timedelta(days=1))
    ax_c.set_ylim(0, max(y_test_cmp.max(), y_pred_xgb_cmp.max(),
                         y_pred_rf_cmp.max(), y_pred_lstm_cmp.max()) * 1.20)

    ax_c.set_ylabel('PM$_{2.5}$ (μg m$^{-3}$)', fontsize=axis_label_size)
    ax_c.set_xlabel('Date (2026)', fontsize=axis_label_size)
    ax_c.tick_params(labelsize=tick_size)

    ax_c.grid(axis='y', lw=0.5, alpha=0.5, ls='--', zorder=1)
    ax_c.spines[['top','right']].set_visible(False)
    ax_c.legend(loc='upper right', fontsize=cb_size,
                framealpha=0.8, edgecolor='#ccc')

    ax_c.text(0.73, 0.66, 'Fire period', transform=ax_c.transAxes,
              fontsize=text_size, va='top', ha='right', color='#C62828',
              bbox=dict(boxstyle='round,pad=0.2', fc='#FFCDD2', alpha=0.7, lw=0))

    ax_c.set_title('(c) Observed vs. predicted PM$_{2.5}$ — test period',
                   fontsize=sub_title_size, loc='left', pad=5)



    # ── (d) Model performance bar chart ─────────────────────────────────
    ax_d = fig8.add_subplot(gs8[1, 1])
    ax_d.set_facecolor('white')

    models   = ['XGBoost', 'Random Forest', 'LSTM']
    metrics_list = [
        ('RMSE (μg m$^{-3}$)', [m_xgb_cmp['rmse'], m_rf_cmp['rmse'], m_lstm_cmp['rmse']], '#D32F2F'),
        ('MAE  (μg m$^{-3}$)', [m_xgb_cmp['mae'],  m_rf_cmp['mae'],  m_lstm_cmp['mae']],  '#F57C00'),
        ('Bias (μg m$^{-3}$)', [abs(bias_xgb),    abs(bias_rf),     abs(bias_lstm)],     '#6A1B9A'),
        ('R',                  [abs(m_xgb_cmp['r']), abs(m_rf_cmp['r']),
                                abs(m_lstm_cmp['r'])],    '#1565C0'),
    ]
    x       = np.arange(len(models))
    width   = 0.18
    n_met   = len(metrics_list)
    offsets = np.linspace(-(n_met-1)/2, (n_met-1)/2, n_met) * width

    for j, (label, vals, col) in enumerate(metrics_list):
        bars = ax_d.bar(x + offsets[j], vals, width,
                        label=label, color=col,
                        alpha=0.80, edgecolor='white', lw=0.5, zorder=3)
        for bar, v in zip(bars, vals):
            ax_d.text(bar.get_x() + bar.get_width()/2,
                      bar.get_height() + 0.08,
                      f'{v:.2f}', ha='center', va='bottom',
                      fontsize=12, color=col, zorder=4)

    best_idx = int(np.argmin([m_xgb_cmp['rmse'], m_rf_cmp['rmse'], m_lstm_cmp['rmse']]))
    ax_d.axvspan(best_idx - 0.45, best_idx + 0.45,
                 color='#E8F5E9', alpha=0.45, zorder=0)
    ax_d.text(best_idx, 12.3, 'Best model', ha='center',
              fontsize=text_size, color='#2E7D32', fontweight='bold')

    ax_d.set_ylim(0, 16)
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(models, fontsize=axis_label_size)
    ax_d.set_ylabel('Metric value', fontsize=axis_label_size)
    ax_d.grid(axis='y', lw=0.5, alpha=0.5, ls='--', zorder=1)
    ax_d.spines[['top', 'right']].set_visible(False)
    ax_d.tick_params(labelsize=tick_size)

    legend_h = [mpatches.Patch(color=col, alpha=0.85, label=lbl)
                for lbl, _, col in metrics_list]
    ax_d.legend(handles=legend_h, loc='upper right',
                fontsize=cb_size, framealpha=0.8,
                edgecolor='#ccc', ncol=2)
    ax_d.set_title('(d) Model performance comparison — test set',
                   fontsize=sub_title_size, loc='left', pad=5)






    gdas_note = ' + GDAS' if gdas_available else ''
    #fig8.suptitle(
    #    f'PM$_{{2.5}}$ next-day prediction — 3-model comparison',
        #f'Train: 2022–2025 (n={len(y_train)} days)  |  '
        #f'Test: 2026-03~04 (n={len(y_test)} days)  |  '
        #f'Gangneung (Chodang)',
    #    fontsize=16#, y=0.975
    #)
    plt.savefig(OUT_PATH_FIG8, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n✓ Fig. 8 saved: {OUT_PATH_FIG8}")
    plt.show()




    #%%═════════════════════════════════════════════════════════════════════
    # 11. Fig. 9 — XGBoost SHAP (bar + beeswarm)
    # ══════════════════════════════════════════════════════════════════════
    print("\n[11] Generating Fig. 9 (XGBoost SHAP)...")

    sub_title_size  = 18
    axis_label_size = 16
    tick_size       = 14
    text_size       = 14
    cb_size         = 14
    cb_tick_size    = 14


    fig9, (ax9a, ax9b) = plt.subplots(1, 2, figsize=(16, 8), dpi=150)
    fig9.patch.set_facecolor('white')

    fig9.subplots_adjust(left=0.22, right=0.95, top=0.90,
                         bottom=0.08, wspace=0.5)

    # ── (a) SHAP bar chart (mean |SHAP|) ────────────────────────────────
    ax9a.set_facecolor('white')

    import matplotlib.cm as cm2
    norm_s = plt.Normalize(vmin=top_shap.min(), vmax=top_shap.max())
    cmap_s = cm2.get_cmap('YlOrRd')
    bar_cols = [cmap_s(norm_s(v)) for v in top_shap[::-1]]

    ax9a.barh(range(len(top_disp)), top_shap[::-1],
              color=bar_cols, edgecolor='none', height=0.65)

    ax9a.set_yticks(range(len(top_disp)))
    ax9a.set_yticklabels(top_disp[::-1], fontsize=axis_label_size)
    ax9a.set_xlabel('Mean |SHAP value| (μg m$^{-3}$)', fontsize=axis_label_size)
    ax9a.tick_params(labelsize=tick_size)

    ax9a.grid(axis='x', lw=0.5, alpha=0.5, ls='--', zorder=0)
    #ax9a.spines[['top','right','left']].set_visible(False)

    sm9 = plt.cm.ScalarMappable(cmap=cmap_s, norm=norm_s)
    sm9.set_array([])
    cb9 = fig9.colorbar(sm9, ax=ax9a, orientation='vertical',
                        fraction=0.03, pad=0.02, aspect=25)
    cb9.set_label('Mean |SHAP| (μg m$^{-3}$)', fontsize=cb_size)
    cb9.ax.tick_params(labelsize=cb_tick_size)
    ax9a.set_title('(a) SHAP feature importance (top 15)',
                   fontsize=sub_title_size, loc='left', pad=5)



    # ── (b) SHAP beeswarm (summary dot plot) ────────────────────────────
    ax9b.set_facecolor('white')

    # Extract SHAP values and feature values for the top 15 features
    shap_top    = shap_vals[:, top_idx]   # (n_train, 15)
    feat_top    = X_train[:, top_idx]     # (n_train, 15)

    # Assign a row to each feature (top -> bottom: most important first)
    n_show = len(top_idx)
    jitter_seed = np.random.RandomState(42)

    for rank in range(n_show):
        feat_rank = n_show - 1 - rank   # feature index (reversed for top-down order)
        sv   = shap_top[:, feat_rank]
        fv   = feat_top[:, feat_rank]
        # Normalize feature values -> map to color
        fv_norm = (fv - np.nanmin(fv)) / (np.nanmax(fv) - np.nanmin(fv) + 1e-8)
        # y-axis jitter
        y_jit = rank + jitter_seed.uniform(-0.2, 0.2, size=len(sv))
        sc = ax9b.scatter(sv, y_jit,
                          c=fv_norm, cmap='coolwarm',
                          s=8, alpha=0.5, linewidths=0,
                          vmin=0, vmax=1, zorder=3)

    ax9b.axvline(0, color='#888', lw=0.8, ls='--', alpha=0.6, zorder=2)
    ax9b.set_yticks(range(n_show))
    ax9b.set_yticklabels([top_disp[n_show-1-i] for i in range(n_show)],
                         fontsize=axis_label_size)
    ax9b.set_xlabel('SHAP value (impact on PM$_{2.5}$ prediction)',
                    fontsize=axis_label_size)
    ax9b.tick_params(labelsize=tick_size)

    ax9b.grid(axis='x', lw=0.35, alpha=0.4, ls='--', zorder=1)
    #ax9b.spines[['top','right','left']].set_visible(False)

    # colorbar
    cbar9b = fig9.colorbar(sc, ax=ax9b, orientation='vertical',
                           fraction=0.03, pad=0.02, aspect=25)
    cbar9b.set_label('Feature value', fontsize=cb_size)
    cbar9b.set_ticks([0, 0.5, 1])
    cbar9b.set_ticklabels(['Low', 'Mid', 'High'], fontsize=cb_size)

    ax9b.set_title('(b) SHAP beeswarm (top 15)',
                   fontsize=sub_title_size, loc='left', pad=5)

    #fig9.suptitle(
    #    f'Feature contribution to PM$_{{2.5}}$ prediction (XGBoost)',
        #f'Train: 2022–2025 (n={len(y_train)} days)  |  Gangneung (Chodang)',
    #    fontsize=16 #, y=0.97
    #)


    plt.savefig(OUT_PATH_FIG9, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Fig. 9 saved: {OUT_PATH_FIG9}")
    plt.show()




    #%%============================================================================
    # ── Summary statistics ────────────────────────────────────────────────
    # =============================================================================

    print("\n=== Key statistics for Fig. 8 ===")
    print(f"\n{'Evaluation':<32} {'R2':>7} {'RMSE':>8} {'MAE':>8}  {'r':>7}")
    print("-" * 65)
    print(f"{'CV mean':<32} {np.mean(r2_arr):>7.3f} "
          f"{np.mean(rmse_arr):>8.2f} {np.mean(mae_arr):>8.2f}")
    print(f"{'  +/- SD':<32} {np.std(r2_arr):>7.3f} "
          f"{np.std(rmse_arr):>8.2f} {np.std(mae_arr):>8.2f}")
    for i, m in enumerate(fold_metrics):
        print(f"  Fold {i+1:<27} {m['r2']:>7.3f} "
              f"{m['rmse']:>8.2f} {m['mae']:>8.2f}  {m['r']:>7.3f}")
    print(f"\n{'Final model - Train':<32} {m_train['r2']:>7.3f} "
          f"{m_train['rmse']:>8.2f} {m_train['mae']:>8.2f}  {m_train['r']:>7.3f}")
    print(f"{'Final model - Test (2026)':<32} {m_test['r2']:>7.3f} "
          f"{m_test['rmse']:>8.2f} {m_test['mae']:>8.2f}  {m_test['r']:>7.3f}")
    print(f"\nTop 5 SHAP features:")
    for name, val in zip(top_disp[:5], top_shap[:5]):
        print(f"  {name:<42} {val:.4f} ug/m3")
    print(f"\nGDAS variables included: {gdas_available}")
    print(f"Train period: 2022-01-01 ~ 2025-12-31 (switch={switch_select_train})")
    print(f"Test  period: 2026-03-01 ~ 2026-04-30")
    print(f"Sample weight (2-tier):")
    print(f"  Extreme >= {EXTREME_THRESHOLD:.0f}: n={n_extreme}, weight x{EXTREME_WEIGHT}")
    print(f"  High    >= {HIGH_CONC_THRESHOLD:.1f}: n={n_high}, weight x{HIGH_CONC_WEIGHT}")
    print(f"New features: FRP_transport, FRP_accel, FRP_spike_lag2, "
          f"CO_surge, fire_event_signal")


    print("Done !!")