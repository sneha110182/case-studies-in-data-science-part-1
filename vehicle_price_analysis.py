import json
import os
import re
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------- settings
AUS_FILE = "aus_vehicle_prices.csv"
US_FILE = "us_used_cars.csv"
RUN_CV = True          
RNG = 42               
AUS_REF_YEAR = 2023    
US_REF_YEAR = 2024     
MI_TO_KM = 1.609344
os.makedirs("figs", exist_ok=True)

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8985", "#e3e2df", "#ffffff"


def header(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# =========================================================================
# 1. CLEANING
# =========================================================================
def to_num(s):
    """'$10,300' or '51,000 mi.' -> float."""
    return pd.to_numeric(s.astype(str).str.replace(r"[^0-9.\-]", "", regex=True),
                         errors="coerce")


def parse_aus_engine(x):
    """'4 cyl, 2.2 L' -> (cylinders, litres)"""
    if not isinstance(x, str):
        return (np.nan, np.nan)
    cyl = re.search(r"(\d+)\s*cyl", x)
    lit = re.search(r"([\d.]+)\s*L", x)
    return (float(cyl.group(1)) if cyl else np.nan,
            float(lit.group(1)) if lit else np.nan)


def parse_us_engine(x):
    """'300.0HP 3.7L V6 Cylinder Engine ...' -> (hp, litres, cylinders)"""
    if not isinstance(x, str):
        return (np.nan, np.nan, np.nan)
    hp = re.search(r"([\d.]+)\s*HP", x, re.I)
    lit = re.search(r"([\d.]+)\s*L\b", x, re.I)
    cyl = re.search(r"\b[VIH]?(\d{1,2})\s*Cylinder", x, re.I) or re.search(r"\bV(\d{1,2})\b", x, re.I)
    return (float(hp.group(1)) if hp else np.nan,
            float(lit.group(1)) if lit else np.nan,
            float(cyl.group(1)) if cyl else np.nan)


def us_trans_type(x):
    if not isinstance(x, str):
        return "Unknown"
    xl = x.lower()
    if "m/t" in xl or "manual" in xl:
        return "Manual"
    if any(k in xl for k in ("a/t", "automatic", "cvt", "dual shift", "shift mode")):
        return "Automatic"
    return "Unknown"


def us_trans_speeds(x):
    m = re.search(r"(\d+)[\s-]*Speed", x, re.I) if isinstance(x, str) else None
    return float(m.group(1)) if m else np.nan


def harmonise_fuel(x):
    """Map both datasets' fuel labels onto one shared vocabulary."""
    if not isinstance(x, str):
        return "Unknown"
    xl = x.lower()
    if "plug" in xl:
        return "PHEV"
    if "hybrid" in xl:
        return "Hybrid"
    if "electric" in xl:
        return "Electric"
    if "diesel" in xl:
        return "Diesel"
    if any(k in xl for k in ("premium", "unleaded", "gasoline", "leaded", "e85", "flex")):
        return "Petrol"
    if "lpg" in xl:
        return "LPG"
    return "Unknown"


header("1. CLEANING")

# ---- Australia ----------------------------------------------------------
aus = pd.read_csv(AUS_FILE)
n_aus_raw = len(aus)

aus["price"] = to_num(aus["Price"].where(aus["Price"].astype(str).str.upper() != "POA"))
aus["odometer_km"] = to_num(aus["Kilometres"])
aus["year"] = pd.to_numeric(aus["Year"], errors="coerce")
aus["age_years"] = AUS_REF_YEAR - aus["year"]
eng = aus["Engine"].apply(parse_aus_engine)
aus["cylinders"] = [e[0] for e in eng]
aus["engine_litres"] = [e[1] for e in eng]
aus["fuel_l_100km"] = to_num(aus["FuelConsumption"].str.extract(r"([\d.]+)\s*L", expand=False))
aus["doors"] = to_num(aus["Doors"])
aus["seats"] = to_num(aus["Seats"])
aus["state"] = aus["Location"].str.extract(r",\s*([A-Z]{2,3})\s*$", expand=False).fillna("Unknown")
aus["ext_colour"] = aus["ColourExtInt"].str.split("/").str[0].str.strip().fillna("Unknown")
aus["brand"] = aus["Brand"].fillna("Unknown")
aus["model"] = aus["Model"].fillna("Unknown")
aus["body_type"] = aus["BodyType"].fillna("Unknown")
aus["transmission"] = aus["Transmission"].replace("-", "Unknown").fillna("Unknown")
aus["drive_type"] = aus["DriveType"].replace("-", "Unknown").fillna("Unknown")
aus["fuel_type"] = aus["FuelType"].replace("-", np.nan).apply(harmonise_fuel)
aus["condition"] = aus["UsedOrNew"].fillna("Unknown")

n_poa = int((pd.read_csv(AUS_FILE)["Price"].astype(str).str.upper() == "POA").sum())
aus = aus[aus["price"].notna()]
aus = aus[(aus["price"] >= 1000) & (aus["price"] <= 500_000)]       # plausibility window
aus = aus[aus["odometer_km"].notna() & (aus["odometer_km"] <= 1_000_000)]
aus = aus[aus["age_years"].notna() & aus["age_years"].between(0, 60)]

AUS = aus[["price", "brand", "model", "age_years", "year", "odometer_km", "fuel_type",
           "transmission", "drive_type", "body_type", "cylinders", "engine_litres",
           "fuel_l_100km", "doors", "seats", "state", "ext_colour",
           "condition"]].reset_index(drop=True)

# ---- United States ------------------------------------------------------
us = pd.read_csv(US_FILE)
n_us_raw = len(us)

us["price"] = to_num(us["price"])
us["odometer_km"] = to_num(us["milage"]) * MI_TO_KM
us["year"] = us["model_year"]
us["age_years"] = US_REF_YEAR - us["year"]
eng = us["engine"].apply(parse_us_engine)
us["horsepower"] = [e[0] for e in eng]
us["engine_litres"] = [e[1] for e in eng]
us["cylinders"] = [e[2] for e in eng]
us["trans_speeds"] = us["transmission"].apply(us_trans_speeds)
us["transmission"] = us["transmission"].apply(us_trans_type)
us["fuel_type"] = us["fuel_type"].replace({"–": np.nan, "not supported": np.nan}).apply(harmonise_fuel)
us["accident_flag"] = (us["accident"] == "At least 1 accident or damage reported").astype(int)
us["accident_known"] = us["accident"].notna().astype(int)
us["clean_title"] = us["clean_title"].fillna("Unknown")
us["ext_colour"] = us["ext_col"].fillna("Unknown")
us["int_colour"] = us["int_col"].fillna("Unknown")

us = us[us["price"].notna()]
us = us[(us["price"] >= 1000) & (us["price"] <= 500_000)]
us = us[us["odometer_km"].notna() & (us["odometer_km"] <= 1_000_000)]
us = us[us["age_years"].between(0, 60)]

US = us[["price", "brand", "model", "age_years", "year", "odometer_km", "fuel_type",
         "transmission", "trans_speeds", "cylinders", "engine_litres", "horsepower",
         "accident_flag", "accident_known", "clean_title", "ext_colour",
         "int_colour"]].reset_index(drop=True)

print(f"Australia: {n_aus_raw:,} raw -> {len(AUS):,} retained "
      f"({100*len(AUS)/n_aus_raw:.1f}%)   [{n_poa} 'POA' listings had no price]")
print(f"US:        {n_us_raw:,} raw -> {len(US):,} retained ({100*len(US)/n_us_raw:.1f}%)")
print(f"\nAU price: median ${AUS['price'].median():,.0f}  mean ${AUS['price'].mean():,.0f}")
print(f"US price: median ${US['price'].median():,.0f}  mean ${US['price'].mean():,.0f}")
print(f"\nAU high-cardinality check: {AUS['brand'].nunique()} brands, "
      f"{AUS['model'].nunique()} models")

# harmonised view: only the attributes both datasets share
COMMON = ["price", "brand", "age_years", "odometer_km", "fuel_type", "transmission",
          "cylinders", "engine_litres"]
H = pd.concat([AUS[COMMON].assign(market="AU"), US[COMMON].assign(market="US")],
              ignore_index=True)



class RareLumper(BaseEstimator, TransformerMixin):
    """Keep the top-k levels per column; everything else becomes 'Other'.

    Two reasons: HistGradientBoosting caps native categorical features at 255
    levels (Australian 'model' has 781), and rare levels add variance without
    adding signal. Unseen levels at prediction time also land in 'Other'.
    """

    def __init__(self, top_k=200):
        self.top_k = top_k

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.keep_ = {c: set(X[c].astype(str).value_counts().head(self.top_k).index)
                      for c in X.columns}
        self.columns_ = list(X.columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c in self.columns_:
            X[c] = np.where(X[c].astype(str).isin(self.keep_[c]), X[c].astype(str), "Other")
        return X


def tree_pre(num, cat):
    """Ordinal encoding -- fine for trees, and keeps brand/model usable."""
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("lump", RareLumper(200)),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value",
                                   unknown_value=np.nan, encoded_missing_value=np.nan)),
        ]), cat)])


def knn_pre(num, cat_low):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=20))]),
         cat_low)])


def dollar_metrics(y_true, y_pred):
    """All metrics on the dollar scale, even though models train on log(price)."""
    err = y_pred - y_true
    ape = np.abs(err) / y_true
    return {
        "MAE": float(np.mean(np.abs(err))),
        "MedAE": float(np.median(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE": float(np.mean(ape) * 100),
        "MedAPE": float(np.median(ape) * 100),          # headline: scale-free
        "R2": float(1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)),
        "Hit10": float(np.mean(ape <= 0.10) * 100),     # operational threshold
        "Hit20": float(np.mean(ape <= 0.20) * 100),
    }


SPECS = {
    "AU": dict(df=AUS, currency="AUD",
               num=["age_years", "odometer_km", "cylinders", "engine_litres",
                    "fuel_l_100km", "doors", "seats"],
               cat=["brand", "model", "fuel_type", "transmission", "drive_type",
                    "body_type", "state", "ext_colour", "condition"]),
    "US": dict(df=US, currency="USD",
               num=["age_years", "odometer_km", "cylinders", "engine_litres",
                    "horsepower", "trans_speeds", "accident_flag", "accident_known"],
               cat=["brand", "model", "fuel_type", "transmission", "clean_title",
                    "ext_colour", "int_colour"]),
}

ORDER = ["Median baseline", "kNN (k=10)", "Random Forest", "Gradient Boosting"]
results, cv_store, importances, preds_store, splits = {}, {}, {}, {}, {}

header("2. MODELS")

for market, spec in SPECS.items():
    df, num, cat = spec["df"], spec["num"], spec["cat"]
    X, y, y_dollar = df[num + cat], np.log(df["price"].values), df["price"].values
    cat_mask = [False] * len(num) + [True] * len(cat)
    cat_low = [c for c in cat if df[c].nunique() <= 60]

    idx = np.arange(len(df))
    Xtr, Xte, ytr, yte, dtr, dte, itr, ite = train_test_split(
        X, y, y_dollar, idx, test_size=0.2, random_state=RNG)
    splits[market] = ite

    models = {
        # the two REFERENCE BASELINES -- not candidate models
        "Median baseline": Pipeline([("pre", tree_pre(num, cat)),
                                     ("m", DummyRegressor(strategy="median"))]),
        "kNN (k=10)": Pipeline([("pre", knn_pre(num, cat_low)),
                                ("m", KNeighborsRegressor(n_neighbors=10, weights="distance"))]),
        # the two MACHINE LEARNING ALGORITHMS being compared
        "Random Forest": Pipeline([("pre", tree_pre(num, cat)),
                                   ("m", RandomForestRegressor(n_estimators=400,
                                                               min_samples_leaf=2,
                                                               n_jobs=-1, random_state=RNG))]),
        "Gradient Boosting": Pipeline([("pre", tree_pre(num, cat)),
                                       ("m", HistGradientBoostingRegressor(
                                           max_iter=600, learning_rate=0.06,
                                           max_leaf_nodes=31, min_samples_leaf=20,
                                           l2_regularization=1.0, early_stopping=True,
                                           validation_fraction=0.15,
                                           categorical_features=cat_mask,
                                           random_state=RNG))]),
    }

    results[market], cv_store[market] = {}, {}
    preds_store[market] = {"actual": dte}
    print(f"\n--- {'Australia' if market == 'AU' else 'United States'} "
          f"(n={len(df):,}, {spec['currency']}) ---")

    for name, pipe in models.items():
        pipe.fit(Xtr, ytr)
        pred = np.exp(pipe.predict(Xte))          # back to dollars
        results[market][name] = dollar_metrics(dte, pred)
        preds_store[market][name] = pred

        if RUN_CV:
            cv = cross_val_score(pipe, Xtr, ytr, cv=KFold(5, shuffle=True, random_state=RNG),
                                 scoring="neg_mean_absolute_error", n_jobs=1)
            cv_store[market][name] = {"cv_logMAE_mean": float(-cv.mean()),
                                      "cv_logMAE_sd": float(cv.std())}
            cv_txt = f"  CV logMAE {-cv.mean():.3f}+/-{cv.std():.3f}"
        else:
            cv_store[market][name] = {"cv_logMAE_mean": float("nan"), "cv_logMAE_sd": float("nan")}
            cv_txt = ""

        r = results[market][name]
        print(f"  {name:18s} MAE ${r['MAE']:>8,.0f}   MedAPE {r['MedAPE']:5.1f}%   "
              f"R2 {r['R2']:6.3f}   within +/-10% {r['Hit10']:4.1f}%{cv_txt}")

    # permutation importance for the two ML models only
    importances[market] = {}
    for name in ["Random Forest", "Gradient Boosting"]:
        pi = permutation_importance(models[name], Xte, yte, n_repeats=8, random_state=RNG,
                                    scoring="neg_mean_absolute_error", n_jobs=-1)
        importances[market][name] = (pd.Series(pi.importances_mean, index=X.columns)
                                     .sort_values(ascending=False).to_dict())
    print("  top drivers (gradient boosting): " + ", ".join(
        f"{k} {v:.3f}" for k, v in list(importances[market]["Gradient Boosting"].items())[:4]))



header("3. CROSS-MARKET TRANSFER")
print("Train on one market, predict the other, using only the attributes both share.")
print("A single calibration constant is fitted on the TARGET market's TRAINING split")
print("(never the test split) to absorb currency and price-level differences.\n")

HNUM = ["age_years", "odometer_km", "cylinders", "engine_litres"]
HCAT = ["brand", "fuel_type", "transmission"]


def fit_harmonised(train_df):
    pipe = Pipeline([("pre", tree_pre(HNUM, HCAT)),
                     ("m", HistGradientBoostingRegressor(
                         max_iter=500, learning_rate=0.06,
                         categorical_features=[False] * len(HNUM) + [True] * len(HCAT),
                         early_stopping=True, random_state=RNG))])
    pipe.fit(train_df[HNUM + HCAT], np.log(train_df["price"]))
    return pipe


transfer = {}
for src, tgt in [("AU", "US"), ("US", "AU")]:
    tr_in, te_in = train_test_split(H[H["market"] == tgt], test_size=0.2, random_state=RNG)

    within = dollar_metrics(te_in["price"].values,
                            np.exp(fit_harmonised(tr_in).predict(te_in[HNUM + HCAT])))

    x_pipe = fit_harmonised(H[H["market"] == src])
    cal_log = np.median(np.log(tr_in["price"]) - x_pipe.predict(tr_in[HNUM + HCAT]))
    moved = dollar_metrics(te_in["price"].values,
                           np.exp(x_pipe.predict(te_in[HNUM + HCAT]) + cal_log))

    transfer[f"{src}->{tgt}"] = {"within_target": within, "transferred": moved,
                                 "calibration_factor": float(np.exp(cal_log))}
    print(f"  train {src} -> test {tgt}:  MedAPE {within['MedAPE']:.1f}% within-market "
          f"vs {moved['MedAPE']:.1f}% transferred   "
          f"(R2 {within['R2']:.2f} -> {moved['R2']:.2f}, calibration x{np.exp(cal_log):.2f})")

print("\n  For reference: the 2023 average rate was AUD 1 = USD 0.6645, so pure currency")
print(f"  conversion would imply a US->AU factor of {1/0.6645:.2f}, not "
      f"{transfer['US->AU']['calibration_factor']:.2f}.")

# depreciation curves
dep = H[H["age_years"] <= 15].groupby(["market", "age_years"])["price"].median().unstack(0)
retention = dep / dep.loc[0]
print("\n  Median value retained vs a brand-new car:")
for age in [3.0, 5.0, 10.0]:
    print(f"    {int(age):2d} years:  Australia {retention['AU'].loc[age]*100:4.0f}%   "
          f"United States {retention['US'].loc[age]*100:4.0f}%")


header("4. ERROR BY SEGMENT (Australia)")

te = AUS.iloc[splits["AU"]].copy()
te["pred"] = preds_store["AU"]["Gradient Boosting"]
te["ape"] = (te["pred"] - te["price"]).abs() / te["price"]
agg = dict(n=("ape", "size"), MedAPE=("ape", lambda s: round(s.median() * 100, 1)),
           Hit10=("ape", lambda s: round((s <= .1).mean() * 100, 1)))

te["age_band"] = pd.cut(te["age_years"], [-1, 3, 6, 10, 15, 100],
                        labels=["0-3", "4-6", "7-10", "11-15", "16+"])
te["price_band"] = pd.cut(te["price"], [0, 10_000, 20_000, 40_000, 80_000, 1e9],
                          labels=["<$10k", "$10-20k", "$20-40k", "$40-80k", ">$80k"])

print("By vehicle age:\n", te.groupby("age_band", observed=True).agg(**agg).to_string())
print("\nBy price band:\n", te.groupby("price_band", observed=True).agg(**agg).to_string())
print("\nBy body type:\n",
      te.groupby("body_type").agg(**agg).query("n >= 25").sort_values("MedAPE").to_string())
print("\nBy state (differences here are small -- location is NOT a major error driver):\n",
      te.groupby("state").agg(**agg).query("n >= 25").sort_values("MedAPE").to_string())


header("5. FIGURES")

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "font.family": "DejaVu Sans",
    "font.size": 8, "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "axes.labelsize": 8, "axes.titlesize": 8.8, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.facecolor": SURFACE,
})


def tidy(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(axis=grid_axis, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)


# Fig 1 -- model comparison
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), layout="constrained")
for ax, mkt, colour in zip(axes, ["AU", "US"], [BLUE, ORANGE]):
    vals = [results[mkt][m]["MedAPE"] for m in ORDER]
    ypos = np.arange(len(ORDER))[::-1]
    bars = ax.barh(ypos, vals, height=0.6, color=colour, zorder=3)
    for b, m in zip(bars, ORDER):
        if m in ("Median baseline", "kNN (k=10)"):
            b.set_alpha(0.3)                      # de-emphasise the baselines
    for b, v in zip(bars, vals):
        ax.text(v + max(vals) * 0.025, b.get_y() + b.get_height() / 2, f"{v:.1f}%",
                va="center", fontsize=7.5, color=INK)
    ax.set_yticks(ypos, ORDER)
    ax.set_xlim(0, max(vals) * 1.22)
    ax.set_title(f"{'Australia' if mkt == 'AU' else 'United States'} "
                 f"(n={len(SPECS[mkt]['df']):,})", loc="left")
    tidy(ax, "x")
fig.supxlabel("Median absolute percentage error on the held-out test set (lower is better)",
              fontsize=8, color=INK2)
fig.savefig("figs/fig1_model_comparison.png")
plt.close(fig)

# Fig 2 -- permutation importance
LABEL = {"age_years": "Vehicle age", "odometer_km": "Odometer (km)", "model": "Model",
         "brand": "Brand", "engine_litres": "Engine size (L)", "cylinders": "Cylinders",
         "drive_type": "Drive type", "fuel_type": "Fuel type", "body_type": "Body type",
         "fuel_l_100km": "Fuel use (L/100km)", "horsepower": "Horsepower",
         "trans_speeds": "Gearbox speeds", "state": "State", "seats": "Seats",
         "doors": "Doors", "ext_colour": "Exterior colour", "int_colour": "Interior colour",
         "transmission": "Transmission", "accident_flag": "Accident reported",
         "accident_known": "Accident field present", "clean_title": "Clean title",
         "condition": "New/used/demo"}

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), layout="constrained")
for ax, mkt, colour in zip(axes, ["AU", "US"], [BLUE, ORANGE]):
    imp = pd.Series(importances[mkt]["Gradient Boosting"]).head(8)[::-1]
    ypos = np.arange(len(imp))
    ax.barh(ypos, imp.values, height=0.6, color=colour, zorder=3)
    for y, v in zip(ypos, imp.values):
        ax.text(v + imp.max() * 0.03, y, f"{v:.3f}", va="center", fontsize=7, color=INK2)
    ax.set_yticks(ypos, [LABEL.get(i, i) for i in imp.index])
    ax.set_xlim(0, imp.max() * 1.28)
    ax.set_title("Australia" if mkt == "AU" else "United States", loc="left")
    tidy(ax, "x")
fig.supxlabel("Permutation importance: rise in log-price MAE when the feature is shuffled",
              fontsize=8, color=INK2)
fig.savefig("figs/fig2_importance.png")
plt.close(fig)

# Fig 3 -- depreciation
fig, ax = plt.subplots(figsize=(3.45, 2.5), layout="constrained")
for mkt, colour in [("AU", BLUE), ("US", ORANGE)]:
    ax.plot(retention.index, retention[mkt] * 100, color=colour, lw=2, marker="o", ms=4,
            markerfacecolor=colour, markeredgecolor=SURFACE, markeredgewidth=1.0, zorder=3)
ax.text(11.4, retention["AU"].loc[11] * 100 + 6, "Australia", color=BLUE, fontsize=8, weight="bold")
ax.text(11.4, retention["US"].loc[11] * 100 - 11, "United States", color=ORANGE, fontsize=8,
        weight="bold")
ax.set_xlabel("Vehicle age (years)")
ax.set_ylabel("Median price retained")
ax.set_title("Value retention diverges by market", loc="left")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
ax.xaxis.set_major_locator(MultipleLocator(5))
ax.set_ylim(0, 108)
ax.set_xlim(-0.5, 17.5)
tidy(ax)
fig.savefig("figs/fig3_depreciation.png")
plt.close(fig)

# Fig 4 -- predicted vs actual
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), layout="constrained")
for ax, mkt, colour in zip(axes, ["AU", "US"], [BLUE, ORANGE]):
    a, g = preds_store[mkt]["actual"], preds_store[mkt]["Gradient Boosting"]
    lo, hi = 2000, 500_000
    ax.fill_between([lo, hi], [lo * 0.9, hi * 0.9], [lo * 1.1, hi * 1.1],
                    color=MUTED, alpha=0.20, zorder=2, linewidth=0)
    ax.scatter(a, g, s=4, color=colour, alpha=0.25, linewidths=0, zorder=3)
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1.0, ls="--", zorder=4)
    ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi))
    fmt = FuncFormatter(lambda v, _: f"${v/1000:,.0f}k" if v >= 1000 else f"${v:,.0f}")
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    cur = SPECS[mkt]["currency"]
    ax.set_xlabel(f"Actual listing price ({cur}, log scale)")
    ax.set_ylabel(f"Predicted price ({cur}, log scale)")
    ax.set_title("Australia" if mkt == "AU" else "United States", loc="left")
    ax.text(0.04, 0.94, f"{results[mkt]['Gradient Boosting']['Hit10']:.0f}% inside the "
                        f"±10% band\nMedAPE {results[mkt]['Gradient Boosting']['MedAPE']:.1f}%",
            transform=ax.transAxes, va="top", fontsize=7.5, color=INK2)
    tidy(ax, "both")
fig.savefig("figs/fig4_pred_vs_actual.png")
plt.close(fig)

print("Saved 4 figures to figs/")

# save every metric for the LaTeX tables
with open("results.json", "w") as f:
    json.dump({"results": results, "cv": cv_store, "importances": importances,
               "transfer": transfer, "retention": retention.round(4).to_dict(),
               "n": {"AU": int(len(AUS)), "US": int(len(US))}}, f, indent=2)

header("DONE")
print("results.json written. Every number quoted in the report appears above.")
