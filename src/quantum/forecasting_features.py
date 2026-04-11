"""
Forecasting Feature Engineering for Quantum Weather Prediction.

This module creates time-series features from the temporally-ordered
daily weather dataset. These features allow the quantum model to learn
from historical patterns rather than treating each row independently.

Feature Groups
--------------
1. Lag features      : Target values at t-1, t-7, t-14, t-30 days
2. Rolling stats     : 7-day and 14-day rolling mean & std of target
3. Seasonality       : Day-of-year encoded as sin/cos (cyclic)
4. Cross-city temps  : Top weather features from other cities (from GBR importance)

Usage
-----
    from forecasting_features import build_forecasting_dataset, temporal_split
    df_feat = build_forecasting_dataset(df_raw)
    X_train, X_test, y_train, y_test = temporal_split(df_feat, test_frac=0.2)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Lag windows in days
LAG_DAYS = [1, 7, 14, 30]

# Rolling window sizes in days
ROLL_WINDOWS = [7, 14]

TARGET = "BASEL_temp_mean"


def _parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse the DATE column (YYYYMMDD integer) into a proper datetime index.
    Returns a copy of df sorted chronologically.
    """
    df = df.copy()
    df["DATE"] = pd.to_datetime(df["DATE"].astype(str), format="%Y%m%d")
    df = df.sort_values("DATE").reset_index(drop=True)
    return df


def _lag_features(series: pd.Series, lags: list) -> pd.DataFrame:
    """
    Generate lag features for a given target series.

    Parameters
    ----------
    series : pd.Series
        The target temperature series (sorted chronologically).
    lags : list of int
        Number of days to lag.

    Returns
    -------
    pd.DataFrame with columns 'lag_<n>' for each n in lags.
    """
    result = {}
    for lag in lags:
        result[f"lag_{lag}"] = series.shift(lag)
    return pd.DataFrame(result, index=series.index)


def _rolling_features(series: pd.Series, windows: list) -> pd.DataFrame:
    """
    Generate rolling mean and std features for the target series.

    Parameters
    ----------
    series : pd.Series
        The target temperature series (sorted chronologically).
    windows : list of int
        Rolling window sizes in days.

    Returns
    -------
    pd.DataFrame with columns 'roll_mean_<w>' and 'roll_std_<w>'.
    """
    result = {}
    for w in windows:
        roll = series.shift(1).rolling(window=w)   # shift(1) avoids current-day leakage
        result[f"roll_mean_{w}"] = roll.mean()
        result[f"roll_std_{w}"] = roll.std()
    return pd.DataFrame(result, index=series.index)


def _seasonality_features(dates: pd.Series) -> pd.DataFrame:
    """
    Encode day-of-year as cyclic (sin/cos) features to capture seasonality.

    sin/cos encoding allows the model to see day 1 and day 365 as close
    together (continuous cyclical signal) rather than as endpoints.
    """
    doy = dates.dt.dayofyear
    angle = 2 * np.pi * doy / 365.0
    return pd.DataFrame(
        {"season_sin": np.sin(angle), "season_cos": np.cos(angle)},
        index=dates.index,
    )


def build_forecasting_dataset(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Build the full forecasting-ready dataset by:
    1. Parsing and sorting dates chronologically.
    2. Adding lag features (1, 7, 14, 30 days).
    3. Adding rolling mean/std (7, 14-day windows).
    4. Adding cyclic day-of-year seasonality features.
    5. Dropping rows with NaNs introduced by lagging.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Raw DataFrame loaded via load_data_with_date() — must contain a
        'DATE' column (YYYYMMDD format) and the target column BASEL_temp_mean.

    Returns
    -------
    pd.DataFrame
        Cleaned, feature-enriched DataFrame ready for model training.
        The DATE column is set as the index.

    Notes
    -----
    * All lag and rolling features are shifted so they only use information
      available *before* the prediction day — no leakage.
    * After calling this function, drop any Basel-specific columns to prevent
      target leakage before running classical GBR feature selection.
    """
    df = _parse_dates(df_raw)

    target = df[TARGET]

    # 1. Lag features
    lags_df = _lag_features(target, LAG_DAYS)

    # 2. Rolling features
    roll_df = _rolling_features(target, ROLL_WINDOWS)

    # 3. Seasonality
    season_df = _seasonality_features(df["DATE"])

    # 4. Assemble
    df_feat = pd.concat([df, lags_df, roll_df, season_df], axis=1)

    # 5. Set DATE as index (not a feature)
    df_feat = df_feat.set_index("DATE")

    # 6. Drop rows with NaNs (from lags at the start of series)
    df_feat = df_feat.dropna()

    print(
        f"[ForecastingFeatures] Built dataset: {df_feat.shape[0]} rows × "
        f"{df_feat.shape[1]} columns after dropping NaN lag rows."
    )
    print(
        f"  Date range: {df_feat.index[0].date()} → {df_feat.index[-1].date()}"
    )
    new_cols = list(lags_df.columns) + list(roll_df.columns) + list(season_df.columns)
    print(f"  New forecasting features added: {new_cols}")

    return df_feat


def temporal_split(
    df_feat: pd.DataFrame, test_frac: float = 0.2
) -> tuple:
    """
    Perform a chronological train/test split — no shuffling.

    The first (1 - test_frac) fraction of rows by date form the training set;
    the remaining rows form the test set. This guarantees the model never sees
    future data during training (no temporal leakage).

    Parameters
    ----------
    df_feat : pd.DataFrame
        Feature-enriched DataFrame with a DatetimeIndex (output of
        build_forecasting_dataset).
    test_frac : float
        Fraction of the data to use for testing. Default 0.20 (20%).

    Returns
    -------
    (X_train, X_test, y_train, y_test) : tuple of pd.DataFrame / pd.Series
    """
    n = len(df_feat)
    split_idx = int(n * (1 - test_frac))

    train = df_feat.iloc[:split_idx]
    test = df_feat.iloc[split_idx:]

    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]
    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET]

    print(
        f"[TemporalSplit] Train: {len(train)} rows "
        f"({train.index[0].date()} → {train.index[-1].date()})"
    )
    print(
        f"[TemporalSplit] Test:  {len(test)} rows "
        f"({test.index[0].date()} → {test.index[-1].date()})"
    )

    return X_train, X_test, y_train, y_test


def select_top_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_top: int = 8,
) -> list:
    """
    Use a Gradient Boosting Regressor to rank all features (including the
    new forecasting features) and return the names of the top N.

    This re-runs feature selection on the enriched feature set so the
    quantum model's 8 input qubits always encode the most predictive signals
    — whether that's a lag feature, a rolling stat, or a cross-city variable.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features (output of temporal_split).
    y_train : pd.Series
        Training target values.
    n_top : int
        Number of top features to select. Must equal n_qubits in the model.

    Returns
    -------
    list of str — feature names of the top N most important features.
    """
    from sklearn.ensemble import GradientBoostingRegressor

    gbr = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=4,
        random_state=42,
    )
    gbr.fit(X_train, y_train)

    importances = pd.Series(gbr.feature_importances_, index=X_train.columns)
    top_features = importances.nlargest(n_top).index.tolist()

    print(f"\n[FeatureSelection] Top {n_top} features (GBR importance):")
    for rank, feat in enumerate(top_features, 1):
        print(f"  {rank:2d}. {feat:40s}  importance={importances[feat]:.4f}")

    return top_features
