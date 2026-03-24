import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def add_transaction_frequency(df: pd.DataFrame, window_hours: int = 24) -> pd.DataFrame:
    """
    Count how many transactions each user made within the past `window_hours`.

    Requires columns: user_id, Time (seconds from epoch/start).
    """
    if "user_id" not in df.columns or "Time" not in df.columns:
        logger.warning("user_id or Time column missing — skipping frequency feature.")
        df["tx_frequency"] = 0
        return df

    df = df.sort_values("Time").reset_index(drop=True)
    window_secs = window_hours * 3600

    # For each row, count transactions by same user within the past window
    freq = []
    for idx, row in df.iterrows():
        mask = (
            (df["user_id"] == row["user_id"]) &
            (df["Time"] >= row["Time"] - window_secs) &
            (df["Time"] < row["Time"])
        )
        freq.append(mask.sum())

    df["tx_frequency"] = freq
    logger.info("Added tx_frequency (window=%dh)", window_hours)
    return df


def add_user_avg_amount(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute each user's historical average transaction amount.
    Uses an expanding mean (excludes current transaction).
    """
    if "user_id" not in df.columns or "Amount" not in df.columns:
        logger.warning("user_id or Amount column missing — skipping avg amount feature.")
        df["user_avg_amount"] = df.get("Amount", 0)
        df["amount_deviation"] = 0
        return df

    df = df.sort_values("Time").reset_index(drop=True)

    # Expanding mean per user (shift by 1 so we don't include current tx)
    df["user_avg_amount"] = (
        df.groupby("user_id")["Amount"]
        .transform(lambda x: x.expanding().mean().shift(1))
        .fillna(df["Amount"].mean())
    )

    # Deviation: current amount vs user's average
    df["amount_deviation"] = df["Amount"] - df["user_avg_amount"]

    logger.info("Added user_avg_amount and amount_deviation.")
    return df


def add_rolling_statistics(
    df: pd.DataFrame,
    window: int = 5,
) -> pd.DataFrame:
    """
    Per-user rolling mean and std of transaction amounts over the last
    `window` transactions.

    Captures sudden spikes in spending (high std) or unusual amounts.
    """
    if "user_id" not in df.columns or "Amount" not in df.columns:
        logger.warning("Skipping rolling statistics — missing columns.")
        df["rolling_mean_amount"] = df.get("Amount", 0)
        df["rolling_std_amount"] = 0
        return df

    df = df.sort_values("Time").reset_index(drop=True)

    df["rolling_mean_amount"] = (
        df.groupby("user_id")["Amount"]
        .transform(lambda x: x.rolling(window, min_periods=1).mean())
    )
    df["rolling_std_amount"] = (
        df.groupby("user_id")["Amount"]
        .transform(lambda x: x.rolling(window, min_periods=1).std().fillna(0))
    )

    logger.info("Added rolling_mean_amount and rolling_std_amount (window=%d).", window)
    return df


def add_amount_zscore(df: pd.DataFrame) -> pd.DataFrame:
    """
    Global z-score of transaction Amount.
    Highlights extreme outliers relative to the overall population.
    """
    if "Amount" not in df.columns:
        df["amount_zscore"] = 0
        return df

    mean = df["Amount"].mean()
    std = df["Amount"].std()
    df["amount_zscore"] = (df["Amount"] - mean) / (std + 1e-9)
    logger.info("Added amount_zscore.")
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract hour-of-day and day-of-week from the Time column.
    Fraud patterns often cluster in off-hours (2–5 AM).
    """
    if "Time" not in df.columns:
        df["hour_of_day"] = 12
        df["is_night"] = 0
        return df

    df["hour_of_day"] = (df["Time"] % 86400 / 3600).astype(int)
    df["is_night"] = df["hour_of_day"].apply(lambda h: 1 if (h < 6 or h >= 22) else 0)
    logger.info("Added hour_of_day and is_night.")
    return df


def engineer_features(df: pd.DataFrame, fast_mode: bool = True) -> pd.DataFrame:
   
    logger.info("Starting feature engineering (fast_mode=%s) …", fast_mode)

    df = add_amount_zscore(df)
    df = add_time_features(df)
    df = add_user_avg_amount(df)
    df = add_rolling_statistics(df)

    if not fast_mode:
        df = add_transaction_frequency(df)
    else:
        df["tx_frequency"] = 0  # placeholder for schema consistency

    logger.info("Feature engineering complete. New columns: %s",
                ["tx_frequency", "user_avg_amount", "amount_deviation",
                 "rolling_mean_amount", "rolling_std_amount",
                 "amount_zscore", "hour_of_day", "is_night"])
    return df


def get_engineered_feature_names(base_features: list) -> list:
   
    engineered = [
        "amount_zscore",
        "hour_of_day",
        "is_night",
        "user_avg_amount",
        "amount_deviation",
        "rolling_mean_amount",
        "rolling_std_amount",
        "tx_frequency",
    ]
    return base_features + [f for f in engineered if f not in base_features]