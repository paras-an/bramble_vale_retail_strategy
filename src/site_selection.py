"""Site selection for the Bramble & Vale retail case."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)

ROOT = Path(__file__).resolve().parents[1]
SITE_FILE = ROOT / "data_original" / "bramble_site_options.csv"
EVIDENCE_FILE = ROOT / "outputs" / "tables" / "task1_site_criteria_evidence.csv"
STORE_FILE = ROOT / "data_cleaned" / "store_level.csv"
TABLES = ROOT / "outputs" / "tables"
FIGS = ROOT / "outputs" / "figures"
for folder in (TABLES, FIGS):
    folder.mkdir(parents=True, exist_ok=True)
for needed in (SITE_FILE, EVIDENCE_FILE, STORE_FILE):
    if not needed.exists():
        raise FileNotFoundError("Missing %s. Run src/store_performance.py first (and check data_original)." % needed)

SEED = 42
# Colour system shared by the analysis scripts: one accent colour for the point being made, grey for context.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
RED, GREY, GREY_DARK = "#ec4647", "#c4c4c4", "#7a7a7a"
INK, INK_SOFT = "#191919", "#666666"
BLUE_PALE, RED_PALE = "#d6e6fa", "#f6d3d3"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#cfcfcf", "text.color": INK, "axes.labelcolor": INK_SOFT,
                     "xtick.color": INK_SOFT, "ytick.color": INK_SOFT, "figure.dpi": 100})
NAVY, MID = BLUE, GREY_DARK  # old names kept so every cell below still runs
print("Files found. Reading:", SITE_FILE.name)

# The file holds two blocks: the criteria table, then the MD's pairwise matrix.
criteria = pd.read_csv(SITE_FILE, nrows=6)
lines = SITE_FILE.read_text(encoding="utf-8").splitlines()
matrix_start = next(i for i, line in enumerate(lines) if line.startswith("MD pairwise")) + 1
from io import StringIO
pairwise = pd.read_csv(StringIO("\n".join(lines[matrix_start:])), index_col=0)

SITE_NAMES = {"Site1_ListerYard": "Lister Yard, Harrogate", "Site2_FoundryLane": "Foundry Lane, Leicester",
              "Site3_RiversideWharf": "Riverside Wharf, Leeds", "Site4_Cornmarket": "Cornmarket Arcade, Oxford",
              "Site5_PortviewSquare": "Portview Square, Bristol"}
SHORT = {"Lister Yard, Harrogate": "Lister Yard", "Foundry Lane, Leicester": "Foundry Lane", "Riverside Wharf, Leeds": "Riverside Wharf",
         "Cornmarket Arcade, Oxford": "Cornmarket", "Portview Square, Bristol": "Portview Square"}
CRIT_LABEL = {"annual_lease_cost": "Lease cost", "catchment_population": "Catchment population", "median_income": "Median income",
              "competitor_intensity": "Competitors nearby", "accessibility": "Accessibility", "sustainability": "Sustainability"}
assert [c for c in criteria.columns if c.startswith("Site")] == list(SITE_NAMES), "Unexpected site columns"

crit_ids = list(criteria["criterion"])
is_cost = criteria["description"].str.contains("lower is better").values       # True for lease cost and competitors
board_w = pd.Series(criteria["indicative_weight"].values, index=crit_ids)
perf = criteria.set_index("criterion")[list(SITE_NAMES)].T.rename(index=SITE_NAMES)   # sites in rows, criteria in columns
perf = perf[crit_ids].astype(float)

print("Sites:", perf.shape[0], "| criteria:", perf.shape[1], "| missing values:", int(perf.isna().sum().sum()))
print("Criteria where lower is better:", [CRIT_LABEL[c] for c, flag in zip(crit_ids, is_cost) if flag])
print("Indicative weights add up to: %.3f" % board_w.sum())
perf.rename(columns=CRIT_LABEL)

# Check the MD's pairwise matrix: reciprocal entries (a_ij x a_ji = 1) and values on the 1 to 9 scale.
A = pairwise.loc[crit_ids, crit_ids].values.astype(float)
print("Largest departure from reciprocal (should be 0):", np.abs(A * A.T - 1).max().round(6))
print("Smallest and largest judgement:", A.min(), "and", A.max(), "(Saaty scale runs from 1/9 to 9)")

def ahp_weights(A):
    """Turn the Managing Director's pairwise comparisons into criteria weights (AHP).

    In plain English: the MD said things like "sustainability matters twice as much as income". Those judgements are
    written as a matrix A, where A[i, j] says how many times more important criterion i is than criterion j. The
    weights are the principal eigenvector of A, scaled to add up to 1. We also check the judgements are consistent
    with each other (for example, if a > b and b > c then a should be > c).

    Parameters
    ----------
    A : square numpy array, the pairwise comparison matrix on Saaty's 1 to 9 scale.

    Returns
    -------
    w       : weights, one per criterion, adding up to 1.
    lam_max : largest eigenvalue (equals the number of criteria if the judgements are perfectly consistent).
    ci      : consistency index.
    cr      : consistency ratio. Below 0.10 is acceptable; ours is about 0.017, which is very consistent.
    """
    n = A.shape[0]
    values, vectors = np.linalg.eig(A)
    k = values.real.argmax()
    w = np.abs(vectors[:, k].real)
    w = w / w.sum()
    ci = (values.real.max() - n) / (n - 1)
    ri = {3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32}[n]       # Saaty random index
    return w, values.real.max(), ci, ci / ri

ahp_w, lam_max, ci, cr = ahp_weights(A)
ahp_w = pd.Series(ahp_w, index=crit_ids)
print("Largest eigenvalue %.3f | consistency index %.4f | consistency ratio %.3f" % (lam_max, ci, cr))
print("A ratio below 0.10 means the MD's judgements are acceptably consistent.")

comparison = pd.DataFrame({"Board indicative": board_w, "MD pairwise (AHP)": ahp_w})
comparison["Difference"] = comparison["MD pairwise (AHP)"] - comparison["Board indicative"]
print("\nLargest gap between the two sets of weights: %.3f" % comparison["Difference"].abs().max())
comparison.round(3).rename(index=CRIT_LABEL)

evidence = pd.read_csv(EVIDENCE_FILE, index_col=0)
to_task2 = {"population_000": "catchment_population", "income_000": "median_income",
            "competitors": "competitor_intensity", "transport": "accessibility"}
evidence_share = pd.Series({to_task2[k]: v for k, v in evidence["share_of_site_effect"].items()})
evidence_share = evidence_share / evidence_share.sum()      # the saved shares are rounded to 3 decimals, so rescale to exactly 1
group = list(evidence_share.index)

BLEND = 0.5            # 0 = board weights only, 1 = Store analysis evidence only inside the group
group_total = board_w[group].sum()
board_share = board_w[group] / group_total
refined = board_w.copy()
refined[group] = group_total * ((1 - BLEND) * board_share + BLEND * evidence_share)
assert abs(refined.sum() - 1) < 1e-9

weights_table = pd.DataFrame({"Board indicative": board_w, "MD pairwise (AHP)": ahp_w,
                              "Store analysis evidence share (within group)": evidence_share, "Refined (used as base case)": refined}).reindex(crit_ids)
weights_table.round(3).to_csv(TABLES / "task2_weights.csv")
print("Combined weight of the four evidence covered criteria: %.3f (unchanged)" % group_total)
weights_table.round(3).rename(index=CRIT_LABEL)

# Figure: how the base case weights differ from the board's and the MD's
order = [CRIT_LABEL[c] for c in crit_ids]
fig, ax = plt.subplots(figsize=(7.8, 4.3))
y = np.arange(len(crit_ids))
h = 0.26
sets = [("Board indicative", board_w, GREY), ("MD pairwise (AHP)", ahp_w, GREY_DARK), ("Refined with Store analysis evidence (base case)", refined, BLUE)]
for i, (label, w, colour) in enumerate(sets):
    bars = ax.barh(y + (i - 1) * h, w.values * 100, height=h, label=label, color=colour, edgecolor="white", linewidth=1.2)
    if colour == BLUE:
        for rect, val in zip(bars, w.values * 100):
            ax.text(val + 0.4, rect.get_y() + rect.get_height() / 2, "%.1f%%" % val, va="center", fontsize=9, color=INK)
ax.set_yticks(y); ax.set_yticklabels(order); ax.invert_yaxis()
ax.set_xlabel("Weight (% of the decision)"); ax.set_xlim(0, 30)
ax.set_title("Store analysis shifts weight towards income and competitors;\nthe board and the MD largely agree", loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=8.5)
plt.tight_layout(); plt.savefig(FIGS / "task2_weights.png", dpi=200, bbox_inches="tight"); plt.show()

def minmax_scale(D, cost):
    """Rescale every criterion to a common 0 to 1 scale where 1 is always the best site.

    In plain English: lease cost is in thousands of pounds and accessibility is a score out of 100, so they cannot be
    added up directly. This puts them on one scale. For "lower is better" criteria (lease cost, competitors) the scale is
    flipped so that the cheapest or least crowded site scores 1.

    Parameters
    ----------
    D    : array, rows = sites, columns = criteria (original units).
    cost : boolean array, True for the criteria where lower is better.

    Returns
    -------
    Array of the same shape with values from 0 (worst of the five) to 1 (best of the five).
    """
    D = np.asarray(D, float)
    scaled = (D - D.min(0)) / (D.max(0) - D.min(0))
    scaled[:, cost] = 1 - scaled[:, cost]
    return scaled

def topsis(D, w, cost):
    """TOPSIS: score each site by how close it is to the best possible site and how far from the worst.

    In plain English: imagine an ideal site that takes the best value on every criterion and an anti ideal site that
    takes the worst on every criterion. A good site is close to the ideal and far from the anti ideal. The closeness
    score runs from 0 (as bad as the anti ideal) to 1 (the ideal). Because it looks at the distance on every criterion,
    a serious weakness on one criterion pulls a site down, which is what the three directors asked for.

    Steps: (1) divide each column by its length (vector normalisation); (2) multiply by the weights;
    (3) find the best and worst value of each column, remembering that for cost criteria the best is the smallest;
    (4) measure each site's distance to both; (5) closeness = distance to worst / (distance to best + distance to worst).

    Parameters
    ----------
    D, w, cost : site values (rows = sites), criteria weights (adding to 1), and the lower-is-better flags.

    Returns
    -------
    Array of closeness scores, one per site. Higher is better.
    """
    D = np.asarray(D, float)
    V = D / np.sqrt((D ** 2).sum(0)) * np.asarray(w, float)
    best = np.where(cost, V.min(0), V.max(0))
    worst = np.where(cost, V.max(0), V.min(0))
    d_best = np.sqrt(((V - best) ** 2).sum(1))
    d_worst = np.sqrt(((V - worst) ** 2).sum(1))
    return d_worst / (d_best + d_worst)

def wsm(D, w, cost):
    """Weighted sum model (WSM): rescale to 0 to 1, multiply by the weights, add up. Higher is better.

    The simplest method and used here as a cross check on TOPSIS. Its weakness is that a very high score on one
    criterion can hide a very low score on another.
    """
    return minmax_scale(D, cost) @ np.asarray(w, float)

def vikor(D, w, cost, v=0.5):
    """VIKOR: a compromise ranking that balances overall performance against the single worst weakness.

    S is the weighted total distance from the best value (overall performance). R is the weighted distance on the
    site's single worst criterion (its biggest regret). Q blends the two, with v = 0.5 giving them equal importance.
    A LOWER Q is better. Used here as a second cross check.

    Returns
    -------
    Q, S, R : arrays with one value per site.
    """
    D = np.asarray(D, float)
    f_best = np.where(cost, D.min(0), D.max(0))
    f_worst = np.where(cost, D.max(0), D.min(0))
    terms = (f_best - D) / (f_best - f_worst) * np.asarray(w, float)
    S, R = terms.sum(1), terms.max(1)
    Q = v * (S - S.min()) / (S.max() - S.min()) + (1 - v) * (R - R.min()) / (R.max() - R.min())
    return Q, S, R

D = perf.values
w_base = refined.values
t_score = topsis(D, w_base, is_cost)
w_score = wsm(D, w_base, is_cost)
q_score, S_score, R_score = vikor(D, w_base, is_cost)

results = pd.DataFrame({"TOPSIS closeness (main)": t_score, "WSM score": w_score, "VIKOR Q (lower is better)": q_score}, index=perf.index)
results["TOPSIS rank"] = results["TOPSIS closeness (main)"].rank(ascending=False).astype(int)
results["WSM rank"] = results["WSM score"].rank(ascending=False).astype(int)
results["VIKOR rank"] = results["VIKOR Q (lower is better)"].rank().astype(int)
results = results.sort_values("TOPSIS rank")
results.round(3).to_csv(TABLES / "task2_base_case_scores.csv")
print("Base case (refined weights). Higher is better for TOPSIS and WSM; lower is better for VIKOR.")
print(results.round(3).rename(index=SHORT).to_string())

winner = results.index[0]; runner_up = results.index[1]
gap = results["TOPSIS closeness (main)"].iloc[0] - results["TOPSIS closeness (main)"].iloc[1]
print("\nWinner: %s | runner-up: %s | TOPSIS gap: %.3f" % (SHORT[winner], SHORT[runner_up], gap))

# VIKOR's two formal conditions for a single compromise solution
q_sorted = np.sort(q_score)
dq = 1 / (len(q_score) - 1)
c1 = (q_sorted[1] - q_sorted[0]) >= dq
best_vikor = perf.index[q_score.argmin()]
c2 = (best_vikor == perf.index[S_score.argmin()]) or (best_vikor == perf.index[R_score.argmin()])
print("VIKOR: best site %s | advantage over second %.3f (needs %.2f): %s | also best on S or R: %s"
      % (SHORT[best_vikor], q_sorted[1] - q_sorted[0], dq, "met" if c1 else "not met", "yes" if c2 else "no"))

# Figure: site scorecard. Colour = standing among the five sites (green best, red worst), number = actual value.
scaled = pd.DataFrame(minmax_scale(D, is_cost), index=perf.index, columns=crit_ids)
rank_order = list(results.index)
cmap = LinearSegmentedColormap.from_list("br", ["#f1a5a4", "#efefef", "#7fb3f0"])  # red (worst) to grey to blue (best): safe for colour blind readers
units = {"annual_lease_cost": "£%dk", "catchment_population": "%dk", "median_income": "£%.1fk",
         "competitor_intensity": "%d", "accessibility": "%d", "sustainability": "%d"}
fig, ax = plt.subplots(figsize=(8.6, 4.6))
ax.imshow(scaled.loc[rank_order].values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
for i, site in enumerate(rank_order):
    for j, c in enumerate(crit_ids):
        val = perf.loc[site, c]
        ax.text(j, i, units[c] % val, ha="center", va="center", fontsize=10, fontweight="bold" if scaled.loc[site, c] in (0.0, 1.0) else None)
ax.set_xticks(range(len(crit_ids)))
dir_note = {True: "lower is better", False: "higher is better"}
ax.set_xticklabels(["%s\n(%s)\nweight %.0f%%" % (CRIT_LABEL[c], dir_note[bool(flag)], refined[c] * 100) for c, flag in zip(crit_ids, is_cost)], fontsize=9)
ax.set_yticks(range(len(rank_order)))
ax.set_yticklabels(["%d. %s" % (k + 1, SHORT[s]) for k, s in enumerate(rank_order)], fontsize=10)
ax.xaxis.tick_top(); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xticks(np.arange(-.5, len(crit_ids)), minor=True); ax.set_yticks(np.arange(-.5, len(rank_order)), minor=True)
ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="minor", length=0)
n_best, n_worst = int((scaled.loc[winner] == 1.0).sum()), int((scaled.loc[winner] == 0.0).sum())
title = ("%s is never the weakest site on any criterion and is best on %d" % (SHORT[winner], n_best)) if n_worst == 0 else \
        ("%s is best on %d criteria and weakest on %d" % (SHORT[winner], n_best, n_worst))
fig.suptitle(title, x=0.02, ha="left", fontsize=12, fontweight="bold", y=0.99)
fig.text(0.02, 0.02, "Blue = best of the five, red = worst, grey = in between. Lease cost and competitors already reversed. Bold = best or worst.", fontsize=8.5, color=INK_SOFT)
plt.tight_layout(rect=(0, 0.04, 1, 0.95)); plt.savefig(FIGS / "task2_scorecard.png", dpi=200); plt.show()

# Figure: the ranking and whether the other two methods agree
fig, ax = plt.subplots(figsize=(8.5, 3.9))
order_sites = list(results.index)[::-1]
vals = results.loc[order_sites, "TOPSIS closeness (main)"].values
colours = [BLUE if s == winner else GREY for s in order_sites]
bars = ax.barh([SHORT[s] for s in order_sites], vals, color=colours, height=0.62, edgecolor="white", linewidth=1.5)
for rect, s, val in zip(bars, order_sites, vals):
    other = "WSM #%d | VIKOR #%d" % (results.loc[s, "WSM rank"], results.loc[s, "VIKOR rank"])
    ax.text(val + 0.01, rect.get_y() + rect.get_height() / 2, "%.2f   (%s)" % (val, other), va="center", fontsize=9, color=INK)
ax.set_xlim(0, 1.05); ax.set_xlabel("TOPSIS closeness to the ideal site (0 = worst possible, 1 = ideal)")
ax.set_title("%s ranks first, and the two cross check methods agree" % SHORT[winner] if (results["WSM rank"].iloc[0] == 1 and results["VIKOR rank"].iloc[0] == 1)
             else "%s ranks first on the main method" % SHORT[winner])
plt.tight_layout(); plt.savefig(FIGS / "task2_ranking.png", dpi=200); plt.show()

rank_each = pd.DataFrame({c: perf[c].rank(ascending=bool(flag), method="min").astype(int) for c, flag in zip(crit_ids, is_cost)})
baseline = pd.DataFrame({"Best site on this criterion": [SHORT[perf[c].idxmin() if flag else perf[c].idxmax()] for c, flag in zip(crit_ids, is_cost)],
                         "%s's rank (1 = best)" % SHORT[winner]: [rank_each.loc[winner, c] for c in crit_ids]}, index=[CRIT_LABEL[c] for c in crit_ids])
baseline.to_csv(TABLES / "task2_single_criterion_baseline.csv")
print(baseline.to_string())
cheapest = perf["annual_lease_cost"].idxmin(); biggest = perf["catchment_population"].idxmax()
if cheapest == biggest:
    last_on = [CRIT_LABEL[c] for c in crit_ids if rank_each.loc[cheapest, c] == len(perf)]
    print("\n%s is both the cheapest site and the one with the largest catchment, but it ranks last on: %s." % (SHORT[cheapest], ", ".join(last_on)))
n_different = baseline["Best site on this criterion"].nunique()
print("Single criterion rules would pick %d different sites out of 5, so instinct about one factor gives very different answers." % n_different)

store = pd.read_csv(STORE_FILE, index_col=0)
Xs = pd.DataFrame({"floor_area_sqm": store["floor_area_sqm"], "staff_fte": store["staff_fte"],
                   "population_000": store["catchment_population"] / 1000, "income_000": store["median_income"] / 1000,
                   "competitors": store["competitor_count"], "transport": store["transport_score"],
                   "market_town": (store["store_format"] == "market_town").astype(float),
                   "retail_park": (store["store_format"] == "retail_park").astype(float)}).astype(float)
yv = store["avg_weekly_revenue"]
A_fit = np.column_stack([np.ones(len(Xs)), Xs.values])
beta, *_ = np.linalg.lstsq(A_fit, yv.values, rcond=None)
resid_sd = np.sqrt(((yv.values - A_fit @ beta) ** 2).sum() / (len(yv) - A_fit.shape[1]))

new = pd.DataFrame({"floor_area_sqm": Xs["floor_area_sqm"].mean(), "staff_fte": Xs["staff_fte"].mean(),
                    "population_000": perf["catchment_population"], "income_000": perf["median_income"],
                    "competitors": perf["competitor_intensity"], "transport": perf["accessibility"],
                    "market_town": 0.0, "retail_park": 0.0})[Xs.columns]
pred = np.column_stack([np.ones(len(new)), new.values]) @ beta
index_table = pd.DataFrame({"Estimated weekly revenue (£)": pred, "Against estate average (£)": pred - yv.mean()}, index=perf.index).sort_values("Estimated weekly revenue (£)", ascending=False)
index_table.round(0).rename(index=SHORT).to_csv(TABLES / "task2_task1_revenue_crosscheck.csv")
print(index_table.round(0).rename(index=SHORT).to_string())
print("\nSpread between best and worst site: £%.0f a week. Typical model error for a store: £%.0f a week." % (pred.max() - pred.min(), resid_sd))
print("Estate range for income is £%.1fk to £%.1fk; sites outside that range are extrapolated: %s" %
      (store["median_income"].min() / 1000, store["median_income"].max() / 1000,
       [SHORT[s] for s in perf.index if not (store["median_income"].min() / 1000 <= perf.loc[s, "median_income"] <= store["median_income"].max() / 1000)]))
top_four_spread = np.sort(pred)[::-1][0] - np.sort(pred)[::-1][3]
print("Conclusion: the top four sites are within £%.0f a week of each other, less than the typical model error of £%.0f, so Store analysis cannot separate them on revenue." % (top_four_spread, resid_sd))
print("Only %s looks clearly weaker, and its income lies outside the range Store analysis learned from, so that estimate is the least reliable." % SHORT[index_table.index[-1]])
print("%s ranks %d of 5 on this revenue estimate. Store analysis supports the weights, not the site choice." % (SHORT[winner], list(index_table.index).index(winner) + 1))

def rescale_group(base, boosts):
    """Build a "what if the board cared more about X" weight set.

    Multiplies the chosen weights by a factor (for example lease cost x 2) and then rescales so the weights still add
    up to 1. Used to create the named weight scenarios in the sensitivity analysis.

    Parameters
    ----------
    base   : Series of starting weights.
    boosts : dict such as {"annual_lease_cost": 2.0} (criterion name -> multiplier).
    """
    w = base.copy()
    for c, f in boosts.items():
        w[c] *= f
    return w / w.sum()

scenarios = {
    "Base case (refined weights)": refined,
    "Board indicative weights": board_w,
    "MD pairwise weights (AHP)": ahp_w,
    "Equal weights": pd.Series(1 / 6, index=crit_ids),
    "Financial discipline (lease cost x2)": rescale_group(refined, {"annual_lease_cost": 2}),
    "Revenue potential (population, income, accessibility x1.5)": rescale_group(refined, {"catchment_population": 1.5, "median_income": 1.5, "accessibility": 1.5}),
    "Brand first (sustainability x2)": rescale_group(refined, {"sustainability": 2}),
    "Sustainability halved (stress test)": rescale_group(refined, {"sustainability": 0.5}),
}
rows = []
for name, w in scenarios.items():
    t = pd.Series(topsis(D, w.values, is_cost), index=perf.index).sort_values(ascending=False)
    ws = pd.Series(wsm(D, w.values, is_cost), index=perf.index)
    qv = pd.Series(vikor(D, w.values, is_cost)[0], index=perf.index)
    rows.append({"Scenario": name, "TOPSIS winner": SHORT[t.index[0]], "TOPSIS runner-up": SHORT[t.index[1]],
                 "TOPSIS gap": t.iloc[0] - t.iloc[1], "WSM winner": SHORT[ws.idxmax()], "VIKOR winner": SHORT[qv.idxmin()]})
scen = pd.DataFrame(rows)
scen.round(3).to_csv(TABLES / "task2_sensitivity_scenarios.csv", index=False)
print(scen.round(3).to_string(index=False))

# One at a time: move one weight from 0 to 70%, keep the others in their base proportions, and find where the winner changes.
grid = np.round(np.arange(0, 0.7001, 0.0025), 4)
sweeps = {}
switch_rows = []
for c in crit_ids:
    winners = []
    for x in grid:
        w = refined.copy()
        others = [k for k in crit_ids if k != c]
        w[others] = refined[others] / refined[others].sum() * (1 - x)
        w[c] = x
        winners.append(perf.index[topsis(D, w.values, is_cost).argmax()])
    winners = np.array(winners)
    sweeps[c] = winners
    ok = winners == winner
    base_pos = int(np.abs(grid - refined[c]).argmin())
    lo = base_pos
    while lo > 0 and ok[lo - 1]: lo -= 1
    hi = base_pos
    while hi < len(grid) - 1 and ok[hi + 1]: hi += 1
    below = SHORT[winners[lo - 1]] if lo > 0 else "none"
    above = SHORT[winners[hi + 1]] if hi < len(grid) - 1 else "none"
    switch_rows.append({"Criterion": CRIT_LABEL[c], "Base weight": refined[c], "Winner holds from": grid[lo], "Winner holds up to": grid[hi],
                        "Takes over below": below, "Takes over above": above})
switch = pd.DataFrame(switch_rows)
switch.round(3).to_csv(TABLES / "task2_switch_points.csv", index=False)
print("Range of each weight over which %s stays first (others keep their relative proportions):" % SHORT[winner])
print(switch.round(3).to_string(index=False))
nearest = switch.loc[switch["Winner holds up to"] < 0.7].sort_values("Winner holds up to").iloc[0]
print("\nLargest weight the board gave any criterion: %.1f%%. The nearest switch point is %s at %.1f%% (base %.1f%%), where %s takes over."
      % (board_w.max() * 100, nearest["Criterion"], nearest["Winner holds up to"] * 100, nearest["Base weight"] * 100, nearest["Takes over above"]))

# Random weights (and random score errors): how often does each site come first?
rng = np.random.default_rng(SEED)
N = 10000
KAPPA = 30            # higher = random weights stay closer to the base case
def monte_carlo(score_error):
    """Stress test the ranking with thousands of random weight sets.

    In plain English: nobody knows the exact weights, so we try 10,000 plausible ones, drawn around the base case, and
    count how often each site comes first. Optionally each site's scores are also nudged randomly (score_error = 0.10
    means each value can be up to 10% higher or lower) to mimic measurement error in the site data.

    Parameters
    ----------
    score_error : 0 for random weights only, or e.g. 0.10 for weights plus 10% score noise.

    Returns
    -------
    (share of draws in which each site is first, average rank of each site).
    """
    wins = np.zeros(len(perf))
    ranks = np.zeros(len(perf))
    for _ in range(N):
        w = rng.dirichlet(refined.values * KAPPA)
        Dd = D.copy()
        if score_error > 0:
            Dd = Dd * rng.uniform(1 - score_error, 1 + score_error, size=Dd.shape)
            Dd[:, [crit_ids.index("accessibility"), crit_ids.index("sustainability")]] = np.minimum(
                Dd[:, [crit_ids.index("accessibility"), crit_ids.index("sustainability")]], 100)
        s = topsis(Dd, w, is_cost)
        wins[s.argmax()] += 1
        ranks += (-s).argsort().argsort() + 1
    return wins / N, ranks / N

p_w, r_w = monte_carlo(0.0)
p_ws, r_ws = monte_carlo(0.10)
mc = pd.DataFrame({"Share first: random weights": p_w, "Share first: random weights and scores within 10%": p_ws,
                   "Average rank: random weights": r_w}, index=perf.index).sort_values("Share first: random weights", ascending=False)
mc.round(3).rename(index=SHORT).to_csv(TABLES / "task2_monte_carlo.csv")
print("%d random draws each. Random weights are centred on the base case (concentration %d)." % (N, KAPPA))
print(mc.round(3).rename(index=SHORT).to_string())

# Figure: how safe is the recommendation?
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5.0), gridspec_kw={"width_ratios": [1.25, 1]})
xmax = 0.7
for i, c in enumerate(crit_ids):
    ok = sweeps[c] == winner
    ax1.barh(i, xmax, color=GREY, alpha=0.45, height=0.5)
    start = None
    for k, flag in enumerate(ok):
        if flag and start is None: start = grid[k]
        if (not flag or k == len(ok) - 1) and start is not None:
            end = grid[k] if flag else grid[k - 1]
            ax1.barh(i, end - start + 0.0025, left=start, color=BLUE_PALE, height=0.5); start = None
    ax1.plot(refined[c], i, marker="D", color=BLUE, markersize=8, zorder=3, markeredgecolor="white", markeredgewidth=1.2)
    ax1.text(refined[c], i - 0.38, "base %.0f%%" % (refined[c] * 100), ha="center", fontsize=8, color=INK_SOFT)
ax1.set_yticks(range(len(crit_ids))); ax1.set_yticklabels([CRIT_LABEL[c] for c in crit_ids]); ax1.invert_yaxis()
ax1.set_xlim(0, xmax); ax1.xaxis.set_major_formatter(lambda v, _: "%d%%" % round(v * 100))
ax1.set_xlabel("Weight given to the criterion (others keep their relative proportions)")
ax1.set_title("How far can each priority move before the answer changes?", fontsize=11)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax1.legend(handles=[Patch(color=BLUE_PALE, label="%s stays first" % SHORT[winner]), Patch(color=GREY, alpha=0.45, label="another site comes first"),
                    Line2D([0], [0], marker="D", color="w", markerfacecolor=BLUE, markersize=8, label="base case weight")],
           loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=8.5)

order_mc = list(mc.index)[::-1]
yy = np.arange(len(order_mc)); hh = 0.36
ax2.barh(yy + hh / 2, mc.loc[order_mc, "Share first: random weights"] * 100, height=hh, color=BLUE, label="Random weights", edgecolor="white", linewidth=1)
ax2.barh(yy - hh / 2, mc.loc[order_mc, "Share first: random weights and scores within 10%"] * 100, height=hh, color=GREY_DARK, label="Random weights and scores within 10%", edgecolor="white", linewidth=1)
for k, s in enumerate(order_mc):
    for off, col in ((hh / 2, "Share first: random weights"), (-hh / 2, "Share first: random weights and scores within 10%")):
        v = mc.loc[s, col] * 100
        ax2.text(v + 1, k + off, "%.0f%%" % v, va="center", fontsize=8)
ax2.set_yticks(yy); ax2.set_yticklabels([SHORT[s] for s in order_mc]); ax2.set_xlim(0, 112)
ax2.xaxis.set_major_formatter(lambda v, _: "%d%%" % v)
ax2.set_xlabel("Share of 10,000 random trials in which the site ranks first")
ax2.set_title("How often does each site come first?", fontsize=11); ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False, fontsize=8.5)
fig.suptitle("Sensitivity of the recommendation (main method: TOPSIS)", x=0.01, ha="left", fontsize=13, fontweight="bold")
plt.tight_layout(rect=(0, 0, 1, 0.95)); plt.savefig(FIGS / "task2_sensitivity.png", dpi=200, bbox_inches="tight"); plt.show()

winner_changes = (scen["TOPSIS winner"] != SHORT[winner]).any() or (scen["WSM winner"] != SHORT[winner]).any() or (scen["VIKOR winner"] != SHORT[winner]).any()
min_gap = scen["TOPSIS gap"].min()
if winner_changes:
    verdict = "FRAGILE"
elif min_gap < 0.05:
    verdict = "CONDITIONAL"
else:
    verdict = "ROBUST"
print("Winner changes in any scenario or method: %s" % winner_changes)
print("Smallest TOPSIS gap between first and second across scenarios: %.3f (in: %s)" % (min_gap, scen.loc[scen["TOPSIS gap"].idxmin(), "Scenario"]))
print("Share of random weightings won: %.0f%% | with score errors as well: %.0f%%" % (100 * mc.loc[winner, "Share first: random weights"], 100 * mc.loc[winner, "Share first: random weights and scores within 10%"]))
print("\nVERDICT for %s: %s" % (SHORT[winner], verdict))

# Business summary of what drives the result (printed so the numbers in the report can be checked)
best_n = [CRIT_LABEL[c] for c in crit_ids if scaled.loc[winner, c] == 1.0]
worst_n = [CRIT_LABEL[c] for c in crit_ids if scaled.loc[winner, c] == 0.0]
print("Recommended: %s" % SITE_NAMES[[k for k, v in SITE_NAMES.items() if v == winner][0]])
print("Best of the five on:", best_n if best_n else "none", "| worst of the five on:", worst_n if worst_n else "none")
print("Runner-up: %s (TOPSIS %.3f against %.3f)" % (runner_up, results.loc[runner_up, "TOPSIS closeness (main)"], results.loc[winner, "TOPSIS closeness (main)"]))
print("\nPortview's position against the runner-up, criterion by criterion (actual values):")
cmp = perf.loc[[winner, runner_up]].T.rename(index=CRIT_LABEL)
cmp.columns = [SHORT[c] for c in cmp.columns]
print(cmp.to_string())
