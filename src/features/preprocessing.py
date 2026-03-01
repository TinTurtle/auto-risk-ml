"""
Baseline preprocessing — MUST match notebooks/test.ipynb exactly.
Uses existing one_hot_encoder.pkl, ordinal_encoder.pkl, standardscaler.pkl.
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder

# --- Canonical feature lists (must match test.ipynb) ---
TARGET_COL = "RiskScore"

NUMERIC_FEATURES = [
    "Age", "AnnualIncome", "CreditScore", "Experience", "LoanAmount", "LoanDuration",
    "NumberOfDependents", "MonthlyDebtPayments", "CreditCardUtilizationRate", "NumberOfOpenCreditLines",
    "NumberOfCreditInquiries", "DebtToIncomeRatio", "LengthOfCreditHistory", "SavingsAccountBalance",
    "CheckingAccountBalance", "TotalAssets", "TotalLiabilities", "MonthlyIncome", "JobTenure", "NetWorth",
    "BaseInterestRate", "InterestRate", "MonthlyLoanPayment", "TotalDebtToIncomeRatio",
]

ONE_HOT_CATEGORICAL_FEATURES = [
    "EmploymentStatus", "MaritalStatus", "HomeOwnershipStatus", "LoanPurpose",
]

ORDINAL_CATEGORICAL_FEATURES = [
    "EducationLevel", "BankruptcyHistory", "PreviousLoanDefaults", "PaymentHistory", "UtilityBillsPaymentHistory",
]

ALL_FEATURE_COLS = NUMERIC_FEATURES + ONE_HOT_CATEGORICAL_FEATURES + ORDINAL_CATEGORICAL_FEATURES

_CACHE = {
    "scaler": None,
    "ohe": None,
    "ord_enc": None,
    "preprocessors_dir": None,
}


def _preprocessors_dir(preprocessors_dir: Optional[str | Path] = None) -> Path:
    if preprocessors_dir is not None:
        return Path(preprocessors_dir)
    if _CACHE["preprocessors_dir"] is not None:
        return _CACHE["preprocessors_dir"]
    return Path(__file__).resolve().parents[2]  # project root


def _load_preprocessors(preprocessors_dir: Optional[str | Path] = None) -> tuple:
    """Load scaler, one-hot encoder, ordinal encoder from pickle files."""
    import pickle
    d = _preprocessors_dir(preprocessors_dir)
    if _CACHE["scaler"] is not None and _CACHE["preprocessors_dir"] == d:
        return _CACHE["scaler"], _CACHE["ohe"], _CACHE["ord_enc"]
    with open(d / "standardscaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(d / "one_hot_encoder.pkl", "rb") as f:
        ohe = pickle.load(f)
    with open(d / "ordinal_encoder.pkl", "rb") as f:
        ord_enc = pickle.load(f)
    _CACHE["scaler"], _CACHE["ohe"], _CACHE["ord_enc"] = scaler, ohe, ord_enc
    _CACHE["preprocessors_dir"] = d
    return scaler, ohe, ord_enc


def fill_missing_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values as in test.ipynb: numeric → median, categorical → mode or 'Unknown'."""
    df = df.copy()
    for c in NUMERIC_FEATURES:
        if c in df.columns and df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())
    for c in ONE_HOT_CATEGORICAL_FEATURES + ORDINAL_CATEGORICAL_FEATURES:
        if c in df.columns and df[c].isna().any():
            mode_ = df[c].mode()
            df[c] = df[c].fillna(mode_.iloc[0] if len(mode_) else "Unknown")
    return df


def transform_features(
    df: pd.DataFrame,
    preprocessors_dir: Optional[str | Path] = None,
    fill_missing: bool = True,
) -> np.ndarray:
    """
    Transform raw DataFrame to model input matrix. Same column order as baseline:
    [numeric_scaled | one_hot_encoded | ordinal_encoded].
    """
    if fill_missing:
        df = fill_missing_baseline(df)
    scaler, ohe, ord_enc = _load_preprocessors(preprocessors_dir)
    # Ensure columns in canonical order
    X_num = scaler.transform(df[NUMERIC_FEATURES])
    X_ohe = ohe.transform(df[ONE_HOT_CATEGORICAL_FEATURES])
    X_ord = ord_enc.transform(df[ORDINAL_CATEGORICAL_FEATURES])
    return np.hstack([X_num, X_ohe, X_ord])


def fit_preprocessors(
    df: pd.DataFrame,
    save_dir: Optional[str | Path] = None,
) -> None:
    """
    Fit scaler and encoders on df and save to save_dir (project root by default).
    Used when retraining with updated train.csv; otherwise use existing pickles.
    """
    import pickle
    df = fill_missing_baseline(df)
    save_dir = Path(save_dir) if save_dir else _preprocessors_dir()
    save_dir = save_dir.resolve()
    scaler = StandardScaler()
    X_num = scaler.fit_transform(df[NUMERIC_FEATURES])
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    ohe.fit(df[ONE_HOT_CATEGORICAL_FEATURES])
    ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    ord_enc.fit(df[ORDINAL_CATEGORICAL_FEATURES])
    with open(save_dir / "standardscaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(save_dir / "one_hot_encoder.pkl", "wb") as f:
        pickle.dump(ohe, f)
    with open(save_dir / "ordinal_encoder.pkl", "wb") as f:
        pickle.dump(ord_enc, f)
    # refresh cache so next transform uses new preprocessors
    _CACHE["scaler"], _CACHE["ohe"], _CACHE["ord_enc"] = scaler, ohe, ord_enc
    _CACHE["preprocessors_dir"] = save_dir
