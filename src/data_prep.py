"""Leakage-aware preparation for the Diabetes 130-US Hospitals capstone."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
import config as cfg

ID_CODE_COLS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
# A fixed clinical grouping avoids learning category frequencies from held-out rows.
SPECIALTY_KEEP = {
    "InternalMedicine", "Family/GeneralPractice", "Cardiology", "Emergency/Trauma",
    "Surgery-General", "Orthopedics", "Nephrology", "Endocrinology", "Pulmonology",
    "Gastroenterology",
}


def load_raw():
    if not cfg.RAW_CSV.exists():
        raise FileNotFoundError("Dataset not found at %s; place diabetic_data.csv in data/" % cfg.RAW_CSV)
    return pd.read_csv(cfg.RAW_CSV, na_values=["?"], low_memory=False)


def clean(df):
    """Keep first encounter per patient, exclude invalid outcomes, and derive target."""
    out = df.copy()
    out = out.drop_duplicates("patient_nbr", keep="first")
    out = out[~pd.to_numeric(out["discharge_disposition_id"], errors="coerce").isin(
        cfg.EXPIRED_HOSPICE_DISPOSITIONS)].copy()
    out[cfg.TARGET] = out["readmitted"].eq("<30").astype("int8")
    # Medication columns can be constant in a particular dataset version.
    drop = [c for c in cfg.DROP_COLS if c in out.columns]
    out = out.drop(columns=drop)
    for col in cfg.MED_COLS:
        if col in out and out[col].nunique(dropna=False) <= 1:
            out = out.drop(columns=col)
    return out.reset_index(drop=True)


def _diag_group(value):
    if pd.isna(value):
        return "Unknown"
    s = str(value).strip()
    if s.startswith("V") or s.startswith("E"):
        return "Other"
    try:
        code = float(s)
    except (TypeError, ValueError):
        return "Other"
    if 390 <= code <= 459 or code == 785:
        return "Circulatory"
    if 460 <= code <= 519 or code == 786:
        return "Respiratory"
    if 250 <= code < 251:
        return "Diabetes"
    if 800 <= code <= 999:
        return "Injury"
    return "Other"


def engineer_features(df):
    out = df.copy()
    for col in ("diag_1", "diag_2", "diag_3"):
        if col in out:
            out[col + "_group"] = out[col].map(_diag_group).astype("object")
            out = out.drop(columns=col)
    if "age" in out:
        age_map = {"[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35,
                   "[40-50)": 45, "[50-60)": 55, "[60-70)": 65, "[70-80)": 75,
                   "[80-90)": 85, "[90-100)": 95}
        out["age"] = out["age"].map(age_map).astype(float)
    util = [c for c in ("number_outpatient", "number_emergency", "number_inpatient") if c in out]
    if util:
        out["service_utilization"] = out[util].fillna(0).sum(axis=1)
    meds = [c for c in cfg.MED_COLS if c in out]
    if meds:
        out["num_med_changes"] = out[meds].isin(["Up", "Down"]).sum(axis=1).astype("int16")
    if "medical_specialty" in out:
        out["medical_specialty"] = out["medical_specialty"].where(
            out["medical_specialty"].isin(SPECIALTY_KEEP), "Other")
    # Non-target identifiers/outcome proxies are not model features.
    out = out.drop(columns=[c for c in ("patient_nbr", "encounter_id", "readmitted") if c in out])
    return out


def get_feature_lists(df):
    numeric, categorical = [], []
    for col in df.columns:
        if col == cfg.TARGET:
            continue
        if pd.api.types.is_numeric_dtype(df[col]) and col not in ID_CODE_COLS:
            numeric.append(col)
        else:
            categorical.append(col)
    return numeric, categorical


def build_preprocessor(numeric, categorical):
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                             ("scaler", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                                 ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("numeric", numeric_pipe, numeric),
                              ("categorical", categorical_pipe, categorical)],
                             remainder="drop")


def get_model_frame():
    return engineer_features(clean(load_raw()))


def get_splits(df=None):
    df = get_model_frame() if df is None else df.copy()
    X, y = df.drop(columns=[cfg.TARGET]), df[cfg.TARGET].astype(int)
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=cfg.TEST_SIZE, random_state=cfg.RANDOM_STATE, stratify=y)
    val_fraction = cfg.VAL_SIZE / (1.0 - cfg.TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_fraction, random_state=cfg.RANDOM_STATE, stratify=y_trainval)
    return X_train, X_val, X_test, y_train, y_val, y_test
