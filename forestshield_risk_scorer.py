import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
import joblib

DATA_FILE = "ForestShield - Adjusted ML Training Dataset.xlsx"
MODEL_FILE = "forestshield_rf_model.joblib"

VEG_COLS = [
    "Veg_Broadleaf / Deciduous Forest",
    "Veg_Coniferous / Exotic Plantation",
    "Veg_Coniferous Forest",
    "Veg_Cropland / Agriculture",
    "Veg_Grassland / Pasture",
    "Veg_Peatland / Heathland",
    "Veg_Scrub / Shrubland",
    "Veg_Wetland / Marsh",
]

NUM_COLS = [
    "Temp_Max_C",
    "Relative_Humidity_Pct",
    "Wind_Speed_kmh",
    "Precipitation_24h_mm",
    "FWI_Score",
    "NDVI_Vegetation_Index",
    "Elevation_m",
    "Slope_Deg",
    "Dist_to_Road_m",
    "Dist_to_Settlement_m",
]

FEATURE_COLS = NUM_COLS + VEG_COLS

VEG_ALIAS_TO_COL = {
    "broadleaf": "Veg_Broadleaf / Deciduous Forest",
    "broadleaf / deciduous forest": "Veg_Broadleaf / Deciduous Forest",
    "deciduous broadleaf": "Veg_Broadleaf / Deciduous Forest",
    "oak": "Veg_Broadleaf / Deciduous Forest",
    "riparian": "Veg_Broadleaf / Deciduous Forest",
    "coniferous / exotic plantation": "Veg_Coniferous / Exotic Plantation",
    "eucalyptus": "Veg_Coniferous / Exotic Plantation",
    "coniferous forest": "Veg_Coniferous Forest",
    "coniferous": "Veg_Coniferous Forest",
    "pine": "Veg_Coniferous Forest",
    "mediterranean pine forest": "Veg_Coniferous Forest",
    "cropland / agriculture": "Veg_Cropland / Agriculture",
    "cropland": "Veg_Cropland / Agriculture",
    "agriculture": "Veg_Cropland / Agriculture",
    "grassland / pasture": "Veg_Grassland / Pasture",
    "grassland": "Veg_Grassland / Pasture",
    "pasture": "Veg_Grassland / Pasture",
    "peatland / heathland": "Veg_Peatland / Heathland",
    "peatland": "Veg_Peatland / Heathland",
    "heathland": "Veg_Peatland / Heathland",
    "peatland/heath": "Veg_Peatland / Heathland",
    "scrub / shrubland": "Veg_Scrub / Shrubland",
    "scrub": "Veg_Scrub / Shrubland",
    "shrubland": "Veg_Scrub / Shrubland",
    "gorse": "Veg_Scrub / Shrubland",
    "maquis": "Veg_Scrub / Shrubland",
    "wetland / marsh": "Veg_Wetland / Marsh",
    "wetland": "Veg_Wetland / Marsh",
    "marsh": "Veg_Wetland / Marsh",
}

# Physical direction of fire risk (+1 = higher increases risk, -1 = lower increases risk)
PHYS_DIR = {
    "Temp_Max_C": 1.0,
    "Relative_Humidity_Pct": -1.0,
    "Wind_Speed_kmh": 1.0,
    "Precipitation_24h_mm": -1.0,
    "FWI_Score": 1.0,
    "NDVI_Vegetation_Index": -1.0,
    "Elevation_m": 1.0,
    "Slope_Deg": 1.0,
    "Dist_to_Road_m": -1.0,
    "Dist_to_Settlement_m": -1.0,
}


def _load_training_matrix(xlsx_path: str) -> pd.DataFrame:
    raw = pd.read_excel(xlsx_path, sheet_name="ML_Ready_Training_Matrix", header=None)
    header_idx = raw[raw[0] == "Temp_Max_C"].index[0]
    df = raw.iloc[header_idx + 1 :].copy()
    df.columns = raw.iloc[header_idx].tolist()
    df = df.dropna(how="all").reset_index(drop=True)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=FEATURE_COLS + ["Historical_Fire_Occurred"])


def train_model(xlsx_path: str = DATA_FILE, model_path: str = MODEL_FILE) -> dict:
    df = _load_training_matrix(xlsx_path)
    X = df[FEATURE_COLS]
    y = df["Historical_Fire_Occurred"].astype(int)

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=3,
        random_state=42,
        class_weight="balanced",
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_acc = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    cv_auc = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")
    print(f"5-fold CV Accuracy: {cv_acc.mean():.3f} | ROC-AUC: {cv_auc.mean():.3f} (n={len(df)})")

    clf.fit(X, y)

    baseline = {
        "means": X.mean().to_dict(),
        "stds": X.std().replace(0, 1.0).to_dict(),
        "veg_fire_rate": {
            vc: float(y[X[vc] == 1].mean()) if (X[vc] == 1).sum() > 0 else 0.5
            for vc in VEG_COLS
        },
    }
    bundle = {"model": clf, "baseline": baseline}
    joblib.dump(bundle, model_path)
    return bundle


def get_bundle(xlsx_path: str = DATA_FILE, model_path: str = MODEL_FILE) -> dict:
    if os.path.exists(model_path):
        loaded = joblib.load(model_path)
        if isinstance(loaded, dict) and "model" in loaded and "baseline" in loaded:
            return loaded
    return train_model(xlsx_path=xlsx_path, model_path=model_path)


def _location_dict_to_row(loc: dict) -> dict:
    row = {col: 0.0 for col in FEATURE_COLS}
    for k in NUM_COLS:
        if k not in loc:
            raise KeyError(f"Missing required environmental field: {k}")
        row[k] = float(loc[k])

    if "Vegetation" in loc and loc["Vegetation"]:
        key = str(loc["Vegetation"]).strip().lower()
        if key not in VEG_ALIAS_TO_COL:
            raise ValueError(
                f"Unknown vegetation '{loc['Vegetation']}'. Use one of: {list(VEG_ALIAS_TO_COL.keys())}"
            )
        row[VEG_ALIAS_TO_COL[key]] = 1.0

    for veg_col in VEG_COLS:
        if veg_col in loc:
            row[veg_col] = float(loc[veg_col])

    return row


def compute_susceptibility_score(row: dict) -> float:
    """Graduated 0-100 environmental susceptibility index (not a guaranteed fire probability)."""
    temp_s = np.clip((row["Temp_Max_C"] - 15.0) / (40.0 - 15.0), 0.0, 1.0)
    rh_s = np.clip((80.0 - row["Relative_Humidity_Pct"]) / (80.0 - 15.0), 0.0, 1.0)
    wind_s = np.clip((row["Wind_Speed_kmh"] - 8.0) / (40.0 - 8.0), 0.0, 1.0)
    rain_s = np.clip((10.0 - row["Precipitation_24h_mm"]) / 10.0, 0.0, 1.0)
    fwi_s = np.clip(row["FWI_Score"] / 55.0, 0.0, 1.0)
    ndvi_s = np.clip((0.80 - row["NDVI_Vegetation_Index"]) / (0.80 - 0.30), 0.0, 1.0)
    slope_s = np.clip(row["Slope_Deg"] / 30.0, 0.0, 1.0)
    prox_s = 0.5 * np.clip((1500.0 - row["Dist_to_Road_m"]) / 1400.0, 0.0, 1.0) + (
        0.5 * np.clip((2500.0 - row["Dist_to_Settlement_m"]) / 2300.0, 0.0, 1.0)
    )

    factors = {
        "FWI_Score": fwi_s,
        "Relative_Humidity_Pct": rh_s,
        "Wind_Speed_kmh": wind_s,
        "Temp_Max_C": temp_s,
        "NDVI_Vegetation_Index": ndvi_s,
        "Slope_Deg": slope_s,
        "Proximity (Road/Town)": prox_s,
        "Precipitation_24h_mm": rain_s,
    }
    weights = {
        "FWI_Score": 0.24,
        "Relative_Humidity_Pct": 0.16,
        "Wind_Speed_kmh": 0.14,
        "Temp_Max_C": 0.14,
        "NDVI_Vegetation_Index": 0.10,
        "Slope_Deg": 0.08,
        "Proximity (Road/Town)": 0.08,
        "Precipitation_24h_mm": 0.06,
    }
    score = sum(factors[k] * weights[k] for k in weights) * 100.0
    return round(float(np.clip(score, 0.0, 100.0)), 1)


def risk_tier_from_score(score: float) -> str:
    if score >= 75.0:
        return "HIGH"
    if score >= 45.0:
        return "MODERATE"
    return "LOW"


def _top_pushing_drivers(row: dict, baseline: dict, top_n: int = 3) -> list[str]:
    means = baseline["means"]
    stds = baseline["stds"]
    veg_rates = baseline["veg_fire_rate"]

    pushes = []
    for k in NUM_COLS:
        z = ((row[k] - means[k]) / stds[k]) * PHYS_DIR[k]
        pushes.append((k, z, f"{k}={row[k]} ({z:+.2f}σ)"))

    for vc in VEG_COLS:
        if row[vc] >= 0.5:
            veg_push = (veg_rates.get(vc, 0.5) - 0.5) * 3.0
            short_name = vc.replace("Veg_", "")
            pushes.append((short_name, veg_push, f"{short_name} ({veg_push:+.2f}σ)"))

    pushes.sort(key=lambda item: item[1], reverse=True)
    return [item[2] for item in pushes[:top_n] if item[1] > 0]


def score_locations(locations: list[dict], bundle: dict) -> list[dict]:
    clf = bundle["model"]
    baseline = bundle["baseline"]

    rows = [_location_dict_to_row(loc) for loc in locations]
    X_in = pd.DataFrame(rows)[FEATURE_COLS]
    vote_shares = clf.predict_proba(X_in)[:, 1]

    results = []
    for loc, row, vote in zip(locations, rows, vote_shares):
        susc_score = compute_susceptibility_score(row)
        drivers = _top_pushing_drivers(row, baseline, top_n=3)
        results.append({
            "name": loc.get("name", "Unnamed Location"),
            "susceptibility_score": susc_score,
            "tree_vote_share": round(float(vote), 3),
            "risk_tier": risk_tier_from_score(susc_score),
            "pushing_drivers": drivers,
        })
    return results


LOCATIONS_TO_SCORE = [
    {
        "name": "Grand Étang National Park - Rainforest Lake (505m)",
        "Temp_Max_C": 24.0,
        "Relative_Humidity_Pct": 80.0,
        "Wind_Speed_kmh": 30.0,
        "Precipitation_24h_mm": 2.5,
        "FWI_Score": 2.5,
        "NDVI_Vegetation_Index": 0.82,
        "Elevation_m": 505.0,
        "Slope_Deg": 18.0,
        "Dist_to_Road_m": 150.0,
        "Dist_to_Settlement_m": 4500.0,
        "Vegetation": "Tropical Rainforest",
    },
    {
        "name": "Mount Saint Catherine - Summit (840m)",
        "Temp_Max_C": 22.0,
        "Relative_Humidity_Pct": 84.0,
        "Wind_Speed_kmh": 28.0,
        "Precipitation_24h_mm": 2.0,
        "FWI_Score": 2.0,
        "NDVI_Vegetation_Index": 0.78,
        "Elevation_m": 840.0,
        "Slope_Deg": 28.0,
        "Dist_to_Road_m": 4500.0,
        "Dist_to_Settlement_m": 6000.0,
        "Vegetation": "Montane Rainforest",
    },
    {
        "name": "Levera National Park - Coastal Scrub & Wetland (25m)",
        "Temp_Max_C": 31.0,
        "Relative_Humidity_Pct": 76.0,
        "Wind_Speed_kmh": 26.0,
        "Precipitation_24h_mm": 1.5,
        "FWI_Score": 6.5,
        "NDVI_Vegetation_Index": 0.55,
        "Elevation_m": 25.0,
        "Slope_Deg": 8.0,
        "Dist_to_Road_m": 400.0,
        "Dist_to_Settlement_m": 2500.0,
        "Vegetation": "Coastal Scrub & Mangrove",
    },
]

if __name__ == "__main__":
    bundle = get_bundle()
    scored = score_locations(LOCATIONS_TO_SCORE, bundle)
    print("\n--- Wildfire Susceptibility Report ---")
    for item in scored:
        drivers_txt = ", ".join(item["pushing_drivers"]) if item["pushing_drivers"] else "None above baseline"
        print(
            f"{item['name']} -> Susceptibility: {item['susceptibility_score']}/100 "
            f"[{item['risk_tier']}] | RF Tree Vote: {item['tree_vote_share']:.3f}"
        )
        print(f"   Pushing risk up: {drivers_txt}")