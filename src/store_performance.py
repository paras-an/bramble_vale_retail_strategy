"""Store performance for the Bramble & Vale retail case."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)

# Work out the project root whether the script is run from the root or from src/
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_original" / "bramble_store_panel.csv"
CLEAN = ROOT / "data_cleaned"
TABLES = ROOT / "outputs" / "tables"
FIGS = ROOT / "outputs" / "figures"
for folder in (CLEAN, TABLES, FIGS):
    folder.mkdir(parents=True, exist_ok=True)
SEED = 42

# Colour system used in every figure of this project (validated for colour blind readers):
# one accent colour for the point being made, grey for context, blue to red for good and bad.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
RED, GREY, GREY_DARK = "#ec4647", "#c4c4c4", "#7a7a7a"
INK, INK_SOFT = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#cfcfcf", "text.color": INK, "axes.labelcolor": INK_SOFT,
                     "xtick.color": INK_SOFT, "ytick.color": INK_SOFT, "figure.dpi": 100})
SOURCE_NOTE = "Source: Bramble & Vale store panel, 29 Sep 2025 to 21 Sep 2026 (80 stores)."
print("Reading:", RAW.name)

panel = pd.read_csv(RAW, parse_dates=["week"])
print("Rows, columns:", panel.shape)
print("Stores:", panel["store_id"].nunique(), "| weeks per store:", panel.groupby("store_id").size().unique())
print("Date range:", panel["week"].min().date(), "to", panel["week"].max().date())
print("Duplicate store-weeks:", panel.duplicated(["store_id", "week"]).sum())
print("\nMissing values per column:")
print(panel.isna().sum()[panel.isna().sum() > 0])

# Which stores lack footfall? Compare with the year the store opened.
by_store = panel.groupby("store_id").agg(opened_year=("opened_year", "first"),
                                         footfall_missing_share=("footfall", lambda s: s.isna().mean()))
by_store["no_footfall"] = by_store["footfall_missing_share"] == 1
print("Stores with no footfall at all:", int(by_store["no_footfall"].sum()))
print("Stores with partial footfall gaps:", int(((by_store["footfall_missing_share"] > 0) & (~by_store["no_footfall"])).sum()))
print("Opened before 2021, with no footfall:", int(((by_store["opened_year"] < 2021) & by_store["no_footfall"]).sum()),
      "of", int((by_store["opened_year"] < 2021).sum()))
print("Opened 2021 or later, with no footfall:", int(((by_store["opened_year"] >= 2021) & by_store["no_footfall"]).sum()),
      "of", int((by_store["opened_year"] >= 2021).sum()))
print("\nConclusion: footfall is missing for every store opened before 2021 and for no other store.")
print("The gap is structural (sensors installed from 2021), so it is not random and is not imputed.")

# Unusual weeks. A refit closure shows up as revenue far below the store's own normal level.
store_median = panel.groupby("store_id")["revenue"].transform("median")
panel["revenue_vs_store_median"] = panel["revenue"] / store_median
closure = panel[panel["revenue_vs_store_median"] < 0.10]
print("Weeks with revenue below 10% of the store's own median (refit closure candidates):")
print(closure[["store_id", "week", "footfall", "revenue", "revenue_vs_store_median"]].round({"revenue_vs_store_median": 3}))

other_low = panel[(panel["revenue_vs_store_median"] >= 0.10) & (panel["revenue_vs_store_median"] < 0.40)]
print("\nOther low weeks (10% to 40% of store median):", len(other_low), "weeks in", other_low["store_id"].nunique(), "stores")
print(other_low[["store_id", "week", "revenue", "revenue_vs_store_median"]].round({"revenue_vs_store_median": 2}).to_string(index=False))

print("\nHighest five weeks:")
print(panel.nlargest(5, "revenue")[["store_id", "week", "promotions_days", "marketing_spend", "revenue"]].to_string(index=False))

# Seasonality: is a store's average over 52 weeks comparable between stores?
panel["month"] = panel["week"].dt.month
monthly = panel[panel["revenue_vs_store_median"] >= 0.10].groupby("month")["revenue"].mean().round(0)
print("Average weekly revenue by calendar month (refit weeks excluded):")
print(monthly.to_string())
print("\nEvery store is observed for the same 52 weeks, so averaging over the year compares stores fairly.")

panel["refit_week"] = panel["revenue_vs_store_median"] < 0.10
refit_store = panel.loc[panel["refit_week"], "store_id"].unique()
print("Refit store:", list(refit_store), "| weeks removed:", int(panel["refit_week"].sum()))

panel_clean = panel[~panel["refit_week"]].drop(columns=["revenue_vs_store_median", "month"]).copy()
panel_clean.to_csv(CLEAN / "panel_clean_weekly.csv", index=False)
print("Cleaned weekly file:", panel_clean.shape)

store = panel_clean.groupby("store_id").agg(
    city=("city", "first"), region=("region", "first"), store_format=("store_format", "first"),
    opened_year=("opened_year", "first"), floor_area_sqm=("floor_area_sqm", "first"), staff_fte=("staff_fte", "first"),
    catchment_population=("catchment_population", "first"), median_income=("median_income", "first"),
    competitor_count=("competitor_count", "first"), transport_score=("transport_score", "first"),
    avg_weekly_revenue=("revenue", "mean"), avg_marketing_spend=("marketing_spend", "mean"),
    avg_promotion_days=("promotions_days", "mean"), avg_weekly_footfall=("footfall", "mean"),
    weeks_used=("revenue", "size"))
store["revenue_per_sqm"] = store["avg_weekly_revenue"] / store["floor_area_sqm"]
store.to_csv(CLEAN / "store_level.csv")
print("Store level file:", store.shape, "| weeks used per store:", store["weeks_used"].min(), "to", store["weeks_used"].max())
store.describe().T[["count", "mean", "std", "min", "max"]].round(1)

# Figure: the two data quirks in one picture (left: who has footfall; right: the refit closure)
import matplotlib.dates as mdates
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})

order_b = ["Before 2021", "2021", "2022", "2023", "2024", "2025"]
order_lbl = ["Before\n2021", "2021", "2022", "2023", "2024", "2025"]
bucket = pd.Series(np.where(store["opened_year"] < 2021, "Before 2021", store["opened_year"].astype(str)), index=store.index)
has_ff = store["avg_weekly_footfall"].notna()
n_with = bucket[has_ff].value_counts().reindex(order_b, fill_value=0)
n_without = bucket[~has_ff].value_counts().reindex(order_b, fill_value=0)
xs = np.arange(len(order_b))
ax1.bar(xs, n_with, color=BLUE, width=0.62, edgecolor="white", linewidth=1.5, label="Footfall recorded")
ax1.bar(xs, n_without, bottom=n_with, color=GREY, width=0.62, edgecolor="white", linewidth=1.5, label="No footfall at all")
for xi, total in enumerate(n_with + n_without):
    ax1.text(xi, total + 0.5, "%d" % total, ha="center", fontsize=9.5, color=INK)
ax1.set_xticks(xs); ax1.set_xticklabels(order_lbl); ax1.set_ylim(0, (n_with + n_without).max() * 1.15)
ax1.set_xlabel("Year the store opened"); ax1.set_ylabel("Number of stores")
ax1.set_title("Footfall exists only for\nthe %d stores opened from 2021" % has_ff.sum(), loc="left", fontsize=11)
ax1.legend(frameon=False, loc="upper right", fontsize=9)

sid = refit_store[0]
s_ref = panel[panel["store_id"] == sid].sort_values("week")
ax2.plot(s_ref["week"], s_ref["revenue"] / 1000, color=GREY_DARK, lw=1.6)
closed = s_ref[s_ref["refit_week"]]
ax2.scatter(closed["week"], closed["revenue"] / 1000, color=BLUE, s=60, zorder=3, edgecolor="white", linewidth=1.5)
normal = s_ref.loc[~s_ref["refit_week"], "revenue"].median() / 1000
ax2.axhline(normal, color=GREY_DARK, lw=1.2, ls=":", label="Usual week: about £%.1fk" % normal)
ax2.legend(frameon=False, loc="lower left", fontsize=9)
dates = ", ".join(d.strftime("%d %b") for d in closed["week"])
ax2.annotate("Refit closure, weeks of %s 2026\n(these %d weeks are removed from the analysis)" % (dates, len(closed)),
             xy=(closed["week"].iloc[1], closed["revenue"].iloc[1] / 1000), xytext=(0.30, 0.22), textcoords="axes fraction", fontsize=9, color=INK,
             arrowprops=dict(arrowstyle="-", color=GREY_DARK), bbox=dict(facecolor="white", edgecolor="none", pad=2))
ax2.set_ylim(0, s_ref["revenue"].max() / 1000 * 1.1)
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2)); ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
ax2.set_ylabel("Weekly revenue (£ thousand)")
ax2.set_title("Store %s was shut for three\nweeks in July 2026" % sid, loc="left", fontsize=11)
fig.text(0.01, -0.02, SOURCE_NOTE, fontsize=8, color=INK_SOFT)
plt.tight_layout(); plt.savefig(FIGS / "task1_data_quality.png", dpi=200, bbox_inches="tight"); plt.show()

corr_cols = ["avg_weekly_revenue", "floor_area_sqm", "staff_fte", "catchment_population", "median_income",
             "competitor_count", "transport_score", "avg_marketing_spend", "avg_promotion_days"]
corr = store[corr_cols].corr().round(2)
print(corr["avg_weekly_revenue"].drop("avg_weekly_revenue").sort_values(ascending=False).to_string())
print("\nMarketing spend is closely tied to population (r = %.2f), so it mostly reflects the catchment, not an independent lever."
      % corr.loc["avg_marketing_spend", "catchment_population"])

# Within store check: do weeks with higher marketing or promotion earn more, for the same store?
demeaned = panel_clean.groupby("store_id")[["revenue", "marketing_spend", "promotions_days"]].transform(lambda s: s - s.mean())
print("Within store correlation with weekly revenue: marketing %.2f, promotion days %.2f"
      % (demeaned["revenue"].corr(demeaned["marketing_spend"]), demeaned["revenue"].corr(demeaned["promotions_days"])))

def build_X(d):
    """Turn a store table into the predictor table (X) used by the regression.

    In plain English: pick the store characteristics we think might drive revenue and put them in friendly units,
    so that each coefficient reads as "pounds of weekly revenue per one unit".

    Choices made here:
      * population and income are divided by 1,000, so a coefficient means "per 1,000 people" or "per GBP 1,000".
      * store_format is a category, so it becomes two yes/no columns (market_town, retail_park).
        city_centre is left out on purpose: it is the reference group the other two are compared with.

    Parameters
    ----------
    d : DataFrame with one row per store (needs the columns used below).

    Returns
    -------
    DataFrame with 8 columns and the same index as d.
    """
    X = pd.DataFrame({
        "floor_area_sqm": d["floor_area_sqm"].astype(float),
        "staff_fte": d["staff_fte"].astype(float),
        "population_000": d["catchment_population"] / 1000,
        "income_000": d["median_income"] / 1000,
        "competitors": d["competitor_count"].astype(float),
        "transport": d["transport_score"].astype(float),
        "market_town": (d["store_format"] == "market_town").astype(float),
        "retail_park": (d["store_format"] == "retail_park").astype(float)}, index=d.index)
    return X

def ols(X, y):
    """Fit a linear regression by ordinary least squares and report the usual statistics.

    In plain English: find the straight line (in several dimensions) that gets closest to the observed revenues,
    then say how sure we are about each effect. Written with numpy and scipy only, so the pack needs no extra packages.

    Parameters
    ----------
    X : DataFrame of predictors (from build_X). An intercept column is added inside the function.
    y : Series of the outcome (average weekly revenue).

    Returns
    -------
    table : DataFrame, one row per term, with coef (the effect), std_err, t, p_value and a 95% confidence interval.
            A p_value below 0.05 means the effect is unlikely to be zero.
    info  : dict with r2, adj_r2 (share of differences between stores explained; adjusted for the number of predictors),
            n (stores), k (predictors), resid, fitted and rmse (typical size of a prediction error, in GBP).
    """
    A = np.column_stack([np.ones(len(X)), X.values])
    names = ["intercept"] + list(X.columns)
    beta, *_ = np.linalg.lstsq(A, y.values, rcond=None)
    resid = y.values - A @ beta
    n, k = A.shape
    sigma2 = resid @ resid / (n - k)
    cov = sigma2 * np.linalg.inv(A.T @ A)
    se = np.sqrt(np.diag(cov))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), n - k)
    crit = stats.t.ppf(0.975, n - k)
    r2 = 1 - resid @ resid / ((y - y.mean()) ** 2).sum()
    adj = 1 - (1 - r2) * (n - 1) / (n - k)
    out = pd.DataFrame({"coef": beta, "std_err": se, "t": t, "p_value": p,
                        "ci_low": beta - crit * se, "ci_high": beta + crit * se}, index=names)
    return out, dict(r2=r2, adj_r2=adj, n=n, k=k - 1, resid=resid, fitted=A @ beta, rmse=np.sqrt(sigma2))

def vif(X):
    """Variance inflation factor (VIF) for each predictor.

    In plain English: a predictor with a high VIF moves together with the other predictors, so the model cannot
    separate its effect from theirs. As a rule of thumb, above 5 is a warning and above 10 is a problem.
    This is why catchment population shows no clear effect on its own (VIF about 7).

    Parameters
    ----------
    X : DataFrame of predictors (from build_X).

    Returns
    -------
    Series of VIF values, one per predictor.
    """
    res = {}
    for c in X.columns:
        others = X.drop(columns=c)
        A = np.column_stack([np.ones(len(X)), others.values])
        b, *_ = np.linalg.lstsq(A, X[c].values, rcond=None)
        r2 = 1 - ((X[c].values - A @ b) ** 2).sum() / ((X[c] - X[c].mean()) ** 2).sum()
        res[c] = 1 / (1 - r2)
    return pd.Series(res)

X = build_X(store)
y = store["avg_weekly_revenue"]
fit, info = ols(X, y)
print("Model: average weekly revenue (£) on size, site and format | n = %d stores, %d predictors" % (info["n"], info["k"]))
print("R-squared %.3f | adjusted R-squared %.3f | residual std error £%.0f" % (info["r2"], info["adj_r2"], info["rmse"]))
fit.round(3).assign(vif=vif(X).round(2).reindex(fit.index))

# Validation: repeated 5 fold cross validation against a baseline that predicts the average store.
def cv_scores(X, y, reps=50, seed=SEED):
    """Repeated 5 fold cross validation: how well does the model predict stores it has NOT seen?

    In plain English: hide a fifth of the stores, fit the model on the rest, predict the hidden ones, and repeat until
    every store has been hidden once. Do this 50 times with different random splits and average. The same is done for a
    "baseline" that simply predicts the average store, so we can say how much better the model is than a no effort guess.

    Parameters
    ----------
    X, y : predictors and outcome (store level).
    reps : number of times the whole 5 fold procedure is repeated with a new shuffle.
    seed : starting random seed, so the result is the same every time the script runs.

    Returns
    -------
    (model R squared, model RMSE, baseline R squared, baseline RMSE), all averaged over the repeats.
    RMSE is the typical prediction error in GBP per week; lower is better.
    """
    r2_m, rmse_m, r2_b, rmse_b = [], [], [], []
    for r in range(reps):
        pred = np.zeros(len(y)); base = np.zeros(len(y))
        for tr, te in KFold(5, shuffle=True, random_state=seed + r).split(X):
            pred[te] = LinearRegression().fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
            base[te] = y.iloc[tr].mean()
        sst = ((y - y.mean()) ** 2).sum()
        r2_m.append(1 - ((y - pred) ** 2).sum() / sst); rmse_m.append(np.sqrt(((y - pred) ** 2).mean()))
        r2_b.append(1 - ((y - base) ** 2).sum() / sst); rmse_b.append(np.sqrt(((y - base) ** 2).mean()))
    return np.mean(r2_m), np.mean(rmse_m), np.mean(r2_b), np.mean(rmse_b)

sets = {"Size only (area, staff)": ["floor_area_sqm", "staff_fte"],
        "Site only (population, income, competitors, transport)": ["population_000", "income_000", "competitors", "transport"],
        "Site + format": ["population_000", "income_000", "competitors", "transport", "market_town", "retail_park"],
        "Full model (size + site + format)": list(X.columns)}
rows = []
for label, cols in sets.items():
    r2_m, rmse_m, r2_b, rmse_b = cv_scores(X[cols], y)
    rows.append({"model": label, "cv_r2": r2_m, "cv_rmse_gbp": rmse_m, "baseline_cv_rmse_gbp": rmse_b})
cv_table = pd.DataFrame(rows).round(3)
cv_table.to_csv(TABLES / "task1_cv_comparison.csv", index=False)
print("Cross validated on unseen stores (50 repeats of 5 folds). Baseline = predict the average store (R-squared about 0).")
cv_table

# Residual checks for the full model (linearity, constant spread, normality) and influential stores.
resid, fitted = info["resid"], info["fitted"]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
axes[0].scatter(fitted, resid, s=18, color=BLUE, edgecolor="white", linewidth=0.8); axes[0].axhline(0, color=GREY_DARK, lw=1)
axes[0].set_xlabel("Fitted weekly revenue (£)")
axes[0].xaxis.set_major_formatter(lambda v, _: "£%dk" % (v / 1000)); axes[0].xaxis.set_major_locator(plt.MultipleLocator(2000)); axes[0].set_ylabel("Residual (£)"); axes[0].set_title("Errors show no pattern")
(osm, osr), (qq_slope, qq_icpt, _) = stats.probplot(resid, dist="norm")
axes[1].scatter(osm, osr, s=18, color=BLUE, edgecolor="white", linewidth=0.8)
axes[1].plot(osm, qq_slope * osm + qq_icpt, color=GREY_DARK, lw=1.2)
axes[1].set_xlabel("Expected if errors were normal"); axes[1].set_ylabel("Actual residual (£)")
axes[1].set_title("Residuals follow the normal line")
for fmt_name, fmt_colour, fmt_label in (("city_centre", BLUE, "City centre"), ("market_town", ORANGE, "Market town"), ("retail_park", AQUA, "Retail park")):
    sel = store["store_format"] == fmt_name
    axes[2].scatter(store.loc[sel, "floor_area_sqm"], y[sel], color=fmt_colour, s=26, edgecolor="white", linewidth=0.8, label="%s (%d)" % (fmt_label, sel.sum()))
axes[2].legend(frameon=False, fontsize=8.5, loc="upper left")
axes[2].set_xlabel("Floor area (sq m)"); axes[2].set_ylabel("Average weekly revenue (£)"); axes[2].set_title("Retail parks are the large stores")
plt.tight_layout(); plt.savefig(FIGS / "task1_diagnostics.png", dpi=200); plt.show()

shapiro = stats.shapiro(resid)
bp_aux = ols(pd.DataFrame({"fitted": fitted}), pd.Series(resid ** 2))[0].loc["fitted"]
print("Shapiro-Wilk test of residuals: p = %.3f (p above 0.05: no evidence against normality)" % shapiro.pvalue)
print("Spread check (squared residuals on fitted values): slope p = %.3f (p above 0.05: no evidence of changing spread)" % bp_aux["p_value"])
hat = np.einsum("ij,jk,ik->i", np.column_stack([np.ones(len(X)), X.values]), np.linalg.inv(np.column_stack([np.ones(len(X)), X.values]).T @ np.column_stack([np.ones(len(X)), X.values])), np.column_stack([np.ones(len(X)), X.values]))
cooks = resid ** 2 / (info["k"] + 1) / info["rmse"] ** 2 * hat / (1 - hat) ** 2
print("Largest Cook's distance: %.2f (store %s); values above 1 would be a concern" % (cooks.max(), store.index[cooks.argmax()]))

def coef_row(label, d_store, outcome="avg_weekly_revenue", extra=None):
    """Refit the main model on a different version of the data, as a robustness check.

    Parameters
    ----------
    label   : a name for the check (only for readability; not used in the calculation).
    d_store : the store table to use (for example, without the refit store).
    outcome : the column to explain; the default is average weekly revenue.
    extra   : optional extra predictor columns to add (used for the footfall check).

    Returns
    -------
    (coefficient table, info dict), the same as ols().
    """
    Xd = build_X(d_store)
    if extra is not None:
        Xd = Xd.join(extra)
    f, i = ols(Xd, d_store[outcome])
    return f, i

main_fit, _ = coef_row("main", store)
checks = {"Main model": main_fit["coef"]}

# (a) without the refit store
fit_a, _ = coef_row("a", store.drop(index=refit_store))
checks["(a) Without refit store"] = fit_a["coef"]

# (b) without the other unusual weeks (below 40% of the store's own median)
weeks_ok = panel[(panel["revenue_vs_store_median"] >= 0.40)]
store_b = store.copy()
store_b["avg_weekly_revenue"] = weeks_ok.groupby("store_id")["revenue"].mean()
fit_b, _ = coef_row("b", store_b)
checks["(b) Without other low weeks"] = fit_b["coef"]

check_table = pd.DataFrame(checks).round(1)
check_table.to_csv(TABLES / "task1_robustness_coefficients.csv")
print("Coefficients (£ of weekly revenue per unit of each characteristic):")
print(check_table.to_string())

# (c) revenue per square metre as the outcome
Xc = build_X(store).drop(columns=["floor_area_sqm"])
fit_c, info_c = ols(Xc, store["revenue_per_sqm"])
print("\n(c) Outcome = revenue per sq m. Adjusted R-squared %.3f" % info_c["adj_r2"])
print(fit_c[["coef", "p_value"]].round(3).to_string())

# (d) footfall on the 55 stores that have it
ff_store = store.dropna(subset=["avg_weekly_footfall"]).copy()
print("Stores with footfall:", len(ff_store))
print("Correlation of footfall with catchment population: %.2f" % ff_store["avg_weekly_footfall"].corr(ff_store["catchment_population"]))
print("Correlation of footfall with revenue: %.2f" % ff_store["avg_weekly_footfall"].corr(ff_store["avg_weekly_revenue"]))

ff_r2 = ff_store["avg_weekly_footfall"].corr(ff_store["catchment_population"]) ** 2
print("Share of footfall differences explained by catchment population alone: %.0f%%" % (100 * ff_r2))
store["cohort"] = np.where(store["opened_year"] < 2021, "opened before 2021 (no footfall)", "opened 2021 or later (footfall)")
print("\nAre the older stores different? Average characteristics by cohort:")
print(store.groupby("cohort")[["avg_weekly_revenue", "floor_area_sqm", "staff_fte", "catchment_population", "median_income",
                              "competitor_count", "transport_score"]].mean().round(1).T.to_string())
print("Stores per cohort:", store["cohort"].value_counts().to_dict())

X55 = build_X(ff_store)
fit55, info55 = ols(X55, ff_store["avg_weekly_revenue"])
X55f = X55.join((ff_store["avg_weekly_footfall"] / 1000).rename("footfall_000"))
fit55f, info55f = ols(X55f, ff_store["avg_weekly_revenue"])
print("\n55 store model without footfall: adjusted R-squared %.3f" % info55["adj_r2"])
print("55 store model with footfall:     adjusted R-squared %.3f" % info55f["adj_r2"])
print("Footfall coefficient: %.0f (p = %.3f)" % (fit55f.loc["footfall_000", "coef"], fit55f.loc["footfall_000", "p_value"]))
print("VIF of footfall in that model: %.1f" % vif(X55f)["footfall_000"])

fig, ax = plt.subplots(figsize=(5.2, 3.8))
ax.scatter(ff_store["catchment_population"] / 1000, ff_store["avg_weekly_footfall"], s=26, color=BLUE, edgecolor="white", linewidth=0.8)
ax.set_xlabel("Catchment population (thousands)"); ax.set_ylabel("Average weekly footfall")
ax.set_title("Footfall tracks catchment population (55 stores)")
plt.tight_layout(); plt.savefig(FIGS / "task1_footfall_vs_population.png", dpi=200); plt.show()

# Standardised effects: how much does weekly revenue change for a one standard deviation move in each characteristic?
Xz = (X - X.mean()) / X.std()
fit_z, _ = ols(Xz, y)
effects = fit_z.drop(index="intercept")[["coef", "ci_low", "ci_high", "p_value"]].rename(columns={"coef": "effect_per_1sd_gbp"})
effects["sd_of_characteristic"] = X.std()
effects = effects.round(3)
effects.to_csv(TABLES / "task1_standardised_effects.csv")
print(effects.round(1).to_string())

fig, ax = plt.subplots(figsize=(7, 3.8))
order = effects.sort_values("effect_per_1sd_gbp").index
labels = {"floor_area_sqm": "Floor area", "staff_fte": "Staff (FTE)", "population_000": "Catchment population", "income_000": "Median income",
          "competitors": "Competitors", "transport": "Transport score", "market_town": "Market town (vs city centre)", "retail_park": "Retail park (vs city centre)"}
vals = effects.loc[order]
ax.barh([labels[i] for i in order], vals["effect_per_1sd_gbp"],
        xerr=[vals["effect_per_1sd_gbp"] - vals["ci_low"], vals["ci_high"] - vals["effect_per_1sd_gbp"]],
        color=[(BLUE if lo > 0 else RED if hi < 0 else GREY) for lo, hi in zip(vals["ci_low"], vals["ci_high"])], capsize=3, edgecolor="white", linewidth=1.2, ecolor=GREY_DARK)
ax.axvline(0, color=GREY_DARK, lw=1)
ax.set_xlabel("Change in average weekly revenue (£) for a one standard deviation increase\n(lines show the 95% interval)")
fig.suptitle("Staff, income, floor area and fewer competitors go with higher revenue", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
ax.set_title("Blue: clearly higher   Red: clearly lower   Grey: not clearly different from zero", loc="left", fontsize=8.5, color=INK_SOFT)
plt.tight_layout(rect=(0, 0, 1, 0.95)); plt.savefig(FIGS / "task1_standardised_effects.png", dpi=200, bbox_inches="tight"); plt.show()

# Evidence for the four Site selection criteria that Store analysis can speak to. Size and format are store choices, not site criteria.
site_cols = ["population_000", "income_000", "competitors", "transport"]
point = effects.loc[site_cols, "effect_per_1sd_gbp"].abs()
point_share = point / point.sum()

rng = np.random.default_rng(SEED)
boot = []
for _ in range(2000):
    idx = rng.integers(0, len(store), len(store))
    xb, yb = X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
    if xb.std().min() == 0:
        continue
    fb, _ = ols((xb - xb.mean()) / xb.std(), yb)
    ab = fb.loc[site_cols, "coef"].abs()
    boot.append(ab / ab.sum())
boot = pd.DataFrame(boot)
share = pd.DataFrame({"share_of_site_effect": point_share, "boot_2.5%": boot.quantile(0.025), "boot_97.5%": boot.quantile(0.975)}).round(3)
share.to_csv(TABLES / "task1_site_criteria_evidence.csv")
print("Relative size of the four site effects (they add to 1), with bootstrap 95% intervals over 2000 resamples of stores:")
print(share.to_string())

# Profile of the strongest stores: top quartile of average weekly revenue against the rest.
store["top_quartile"] = store["avg_weekly_revenue"] >= store["avg_weekly_revenue"].quantile(0.75)
profile = store.groupby("top_quartile")[["avg_weekly_revenue", "floor_area_sqm", "staff_fte", "catchment_population", "median_income",
                                         "competitor_count", "transport_score", "revenue_per_sqm"]].mean().T.round(1)
profile.columns = ["Other stores", "Top quartile"]
profile.loc["number of stores"] = [int((~store["top_quartile"]).sum()), int(store["top_quartile"].sum())]
profile.loc["share retail park (%)"] = [round(100 * (store.loc[~store["top_quartile"], "store_format"] == "retail_park").mean(), 1),
                                        round(100 * (store.loc[store["top_quartile"], "store_format"] == "retail_park").mean(), 1)]
profile.to_csv(TABLES / "task1_top_quartile_profile.csv")
profile

# 1. Store format: revenue per store against revenue per square metre
FORMATS = ["city_centre", "market_town", "retail_park"]
FMT_LABEL = {"city_centre": "City centre", "market_town": "Market town", "retail_park": "Retail park"}
fmt = store.groupby("store_format").agg(stores=("avg_weekly_revenue", "size"), revenue_per_store=("avg_weekly_revenue", "mean"),
                                        revenue_per_sqm=("revenue_per_sqm", "mean"), floor_area_sqm=("floor_area_sqm", "mean"),
                                        staff_fte=("staff_fte", "mean"), transport=("transport_score", "mean"),
                                        population=("catchment_population", "mean")).loc[FORMATS]
fmt.round(1).to_csv(TABLES / "task1_format_productivity.csv")
print(fmt.round(1).to_string())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
labels = ["%s (%d stores)" % (FMT_LABEL[f], fmt.loc[f, "stores"]) for f in FORMATS]
for ax, col, title, fmt_str in ((ax1, "revenue_per_store", "Revenue per store, per week", "£%s"), (ax2, "revenue_per_sqm", "Revenue per square metre, per week", "£%.0f")):
    vals = fmt[col].values
    top_is_retail = (fmt[col].idxmax() == "retail_park")
    cols = [BLUE if f == "retail_park" else GREY for f in FORMATS]
    bars = ax.barh(labels, vals, color=cols, height=0.55, edgecolor="white", linewidth=1.5)
    for rect, v in zip(bars, vals):
        ax.text(v * 1.01, rect.get_y() + rect.get_height() / 2, (fmt_str % format(v, ",.0f")) if col == "revenue_per_store" else (fmt_str % v),
                va="center", fontsize=10, color=INK)
    ax.set_xlim(0, vals.max() * 1.18); ax.set_title(title, loc="left", fontsize=11); ax.invert_yaxis()
    ax.xaxis.set_major_formatter((lambda v, _: "£%dk" % (v / 1000)) if col == "revenue_per_store" else (lambda v, _: "£%d" % v))
fig.suptitle("Retail parks earn the most per store but the least per square metre", x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.text(0.01, -0.07, "Average floor area: retail parks %.0f sq m, city centres %.0f sq m. %s"
         % (fmt.loc["retail_park", "floor_area_sqm"], fmt.loc["city_centre", "floor_area_sqm"], SOURCE_NOTE), fontsize=8, color=INK_SOFT, wrap=True)
plt.tight_layout(rect=(0, 0, 1, 0.93)); plt.savefig(FIGS / "task1_format_productivity.png", dpi=200, bbox_inches="tight"); plt.show()

# 2. Are there problem stores? Compare each store with what the model expects, and ask whether the spread is more than chance.
resid_s = pd.Series(info["resid"], index=store.index)
rows = []
for k in (1.0, 1.5, 2.0):
    cut = k * info["rmse"]
    rows.append({"distance_from_expectation": "more than %.1f typical errors (£%s a week)" % (k, format(cut, ",.0f")),
                 "stores_below": int((resid_s < -cut).sum()), "stores_above": int((resid_s > cut).sum()),
                 "expected_each_side_if_pure_chance": round(len(resid_s) * stats.norm.sf(k), 1)})
outlier_check = pd.DataFrame(rows)
outlier_check.to_csv(TABLES / "task1_store_outlier_check.csv", index=False)
print(outlier_check.to_string(index=False))
watch = store.assign(gap_vs_expected=resid_s).nsmallest(5, "gap_vs_expected")[["city", "store_format", "opened_year", "avg_weekly_revenue", "gap_vs_expected"]].round(0)
watch.to_csv(TABLES / "task1_watch_list.csv")
print("\nFive stores furthest below expectation (a watch list, not a verdict):")
print(watch.to_string())
print("\nConclusion: the number of unusually weak or strong stores is about what chance alone would produce, so the data point to")
print("structural drivers (size, staffing, competition, format) and not to a handful of failing stores.")

# 3. Does marketing or promotion move revenue? Compare each store with itself, week by week, after removing the shared seasonal pattern.
pc = panel_clean.reset_index(drop=True)
for c in ("revenue", "marketing_spend", "promotions_days"):
    within = pc[c] - pc.groupby("store_id")[c].transform("mean")
    pc[c + "_adj"] = within - within.groupby(pc["week"]).transform("mean")
Xm = pc[["marketing_spend_adj", "promotions_days_adj"]].values
ym = pc["revenue_adj"].values
bm = np.linalg.solve(Xm.T @ Xm, Xm.T @ ym)
um = ym - Xm @ bm
bread = np.linalg.inv(Xm.T @ Xm)
meat = np.zeros((2, 2))
for _, g in pc.groupby("store_id"):
    sc = Xm[g.index.values].T @ um[g.index.values]
    meat += np.outer(sc, sc)
se_m = np.sqrt(np.diag(bread @ meat @ bread))
annual_marketing = pc["marketing_spend"].mean() * 52
marketing_check = pd.DataFrame({"estimate": [bm[0], bm[1], annual_marketing],
                                "std_err": [se_m[0], se_m[1], np.nan],
                                "ci_low": [bm[0] - 1.96 * se_m[0], bm[1] - 1.96 * se_m[1], np.nan],
                                "ci_high": [bm[0] + 1.96 * se_m[0], bm[1] + 1.96 * se_m[1], np.nan]},
                               index=pd.Index(["marketing_per_pound_same_week", "revenue_per_promotion_day", "avg_annual_marketing_per_store"], name="measure"))
marketing_check.round(3).to_csv(TABLES / "task1_marketing_check.csv")
print(marketing_check.round(3).to_string())
print("\nSame week link: each extra £1 of marketing in a week goes with about £%.2f more revenue in that week (95%% interval £%.2f to £%.2f)." %
      (bm[0], bm[0] - 1.96 * se_m[0], bm[0] + 1.96 * se_m[0]))
print("Promotion days: £%.0f per extra promotional day, interval £%.0f to £%.0f, which includes zero (no clear effect)." %
      (bm[1], bm[1] - 1.96 * se_m[1], bm[1] + 1.96 * se_m[1]))
print("A typical store spends about £%s a year on marketing (%.1f%% of revenue)." % (format(annual_marketing, ",.0f"), 100 * pc["marketing_spend"].sum() / pc["revenue"].sum()))
print("Caution: this is an association within the same week. It cannot show lasting effects, and it is not proof of cause. It is a reason to treat the launch file's marketing return (Budget optimisation) with care.")

SITE_FILE = ROOT / "data_original" / "bramble_site_options.csv"
sites_raw = pd.read_csv(SITE_FILE, nrows=6).set_index("criterion")
SITE_COLS = {"Site1_ListerYard": "Lister Yard", "Site2_FoundryLane": "Foundry Lane", "Site3_RiversideWharf": "Riverside Wharf",
             "Site4_Cornmarket": "Cornmarket", "Site5_PortviewSquare": "Portview Square"}
sites_blue = sites_raw[list(SITE_COLS)].rename(columns=SITE_COLS)

# Store measure, site criterion, label, unit divisor (store file is in people and pounds, site file in thousands), higher is better?
MEASURES = [("catchment_population", "catchment_population", "Catchment population (thousand)", 1000, True),
            ("median_income", "median_income", "Median income (£ thousand)", 1000, True),
            ("competitor_count", "competitor_intensity", "Competitors within half a mile", 1, False),
            ("transport_score", "accessibility", "Accessibility score (0 to 100)", 1, True)]
top = store[store["top_quartile"]]
rows = []
for s_col, c_col, label, div, higher in MEASURES:
    q1, med, q3 = (top[s_col] / div).quantile([0.25, 0.5, 0.75])
    row = {"measure": label, "estate_average": (store[s_col] / div).mean(), "top_quarter_average": (top[s_col] / div).mean(),
           "top_quarter_low_end": q1, "top_quarter_high_end": q3}
    for name in sites_blue.columns:
        row[name] = sites_blue.loc[c_col, name]
    rows.append(row)
blueprint = pd.DataFrame(rows).set_index("measure")
blueprint.round(1).to_csv(TABLES / "task1_new_store_blueprint.csv")
print(blueprint.round(1).T.to_string())

# How many of the four measures does each site match, using the middle of the top quarter's range as the bar?
match = {}
for name in sites_blue.columns:
    n = 0
    for s_col, c_col, label, div, higher in MEASURES:
        med = (top[s_col] / div).median(); val = sites_blue.loc[c_col, name]
        n += int(val >= med) if higher else int(val <= med)
    match[name] = n
print("\nMeasures (of 4) on which each site is at least as good as the median top quarter store:", match)

# Footfall is only known for 55 stores, so it is reported separately and never used as a site criterion (the site file has none).
ff_now = store.dropna(subset=["avg_weekly_footfall"])
ff_top = ff_now[ff_now["top_quartile"]]["avg_weekly_footfall"]; ff_rest = ff_now[~ff_now["top_quartile"]]["avg_weekly_footfall"]
print("\nFootfall (55 stores with sensors): top quarter average %s a week (%d stores), other stores %s (%d stores)." %
      (format(ff_top.mean(), ",.0f"), len(ff_top), format(ff_rest.mean(), ",.0f"), len(ff_rest)))
print("Footfall tracks catchment population (r = 0.97) but hardly tracks revenue (r = %.2f). A busy catchment is not the same as busy tills,"
      % ff_now[["avg_weekly_footfall", "avg_weekly_revenue"]].corr().iloc[0, 1])
print("so population and footfall are not good stand alone reasons to pick a site. Staffing, size, income and competition matter more.")

# Figure: the five sites against the range of our strongest stores, one panel per measure
SITE_ORDER = list(sites_blue.columns)
fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4)); axes = axes.ravel()
for ax, (s_col, c_col, label, div, higher) in zip(axes, MEASURES):
    lo, hi = blueprint.loc[label, "top_quarter_low_end"], blueprint.loc[label, "top_quarter_high_end"]
    ax.axvspan(lo, hi, color=BLUE, alpha=0.16, linewidth=0)
    ax.axvline(blueprint.loc[label, "estate_average"], color=GREY_DARK, lw=1, ls=":")
    vals = [sites_blue.loc[c_col, n] for n in SITE_ORDER]
    ax.scatter(vals, range(len(SITE_ORDER)), s=70, color=INK, zorder=3, edgecolor="white", linewidth=1.5)
    for yv, v in enumerate(vals):
        ax.text(v, yv - 0.32, ("%g" % v), ha="center", va="bottom", fontsize=8.5, color=INK_SOFT, bbox=dict(facecolor="white", edgecolor="none", pad=1, alpha=0.85))
    ax.set_title(label + ("\n(lower is better)" if not higher else "\n(higher is better)"), fontsize=9.5, loc="left")
    ax.set_yticks(range(len(SITE_ORDER))); ax.set_yticklabels(SITE_ORDER); ax.invert_yaxis(); ax.set_ylim(len(SITE_ORDER) - 0.4, -0.9)
    ax.grid(axis="y", color="#eeeeee", lw=0.8); ax.set_axisbelow(True)
fig.suptitle("Where the five sites sit against the range of our strongest stores", x=0.01, ha="left", fontsize=13, fontweight="bold")
best_n = max(match.values()); best_sites = " and ".join(n for n, v in match.items() if v == best_n)
fig.text(0.01, -0.04, "Blue band: middle half of the 20 top quarter stores. Dotted line: estate average. %s" % SOURCE_NOTE,
         fontsize=8, color=INK_SOFT)
plt.tight_layout(rect=(0, 0, 1, 0.97)); plt.savefig(FIGS / "task1_new_store_blueprint.png", dpi=200, bbox_inches="tight"); plt.show()
