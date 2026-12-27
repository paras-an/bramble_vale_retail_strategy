"""Launch budget for the Bramble & Vale retail case."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linprog

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)

ROOT = Path(__file__).resolve().parents[1]
LAUNCH_FILE = ROOT / "data_original" / "bramble_launch.csv"
TABLES = ROOT / "outputs" / "tables"
FIGS = ROOT / "outputs" / "figures"
for folder in (TABLES, FIGS):
    folder.mkdir(parents=True, exist_ok=True)

# Colour system shared by the analysis scripts: one accent colour for the point being made, grey for context.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
RED, GREY, GREY_DARK = "#ec4647", "#c4c4c4", "#7a7a7a"
INK, INK_SOFT = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#cfcfcf", "text.color": INK, "axes.labelcolor": INK_SOFT,
                     "xtick.color": INK_SOFT, "ytick.color": INK_SOFT, "figure.dpi": 100})
SEED = 42
AREAS = ["Refit and fit-out", "Marketing", "Stock depth", "Staff training"]
AREA_COLOURS = [BLUE, ORANGE, AQUA, YELLOW]  # fixed order: the same area keeps the same colour in every chart
print("Reading:", LAUNCH_FILE.name)

launch = pd.read_csv(LAUNCH_FILE).set_index("parameter")
print(launch[["value", "unit", "description"]].to_string())
print("\nMissing values:", int(launch["value"].isna().sum()), "| numeric:", pd.api.types.is_numeric_dtype(launch["value"]))
P = launch["value"].astype(float)

BUDGET = P["launch_budget"]
REV = np.array([P["revenue_per_pound_refit"], P["revenue_per_pound_marketing"], P["revenue_per_pound_stock"], P["revenue_per_pound_training"]])
WASTE_PER_POUND = P["food_waste_per_pound_stock"]
SUST_PER_POUND = P["sustainability_points_per_pound_refit"]
TARGETS = {"revenue": P["target_revenue_year1"], "waste_cap": P["target_waste_cost_max"],
           "sustainability": P["target_sustainability_points"], "training_min": P["target_training_spend_min"]}
print("\nBudget £%s | revenue per £: %s" % (format(BUDGET, ",.0f"), dict(zip(AREAS, REV.round(2).tolist()))))

TOL = 0.5      # a goal counts as met if it is within 50p of its target (the solver works in floating point)

def goals_met(achieved, targets):
    """Say which of the four board targets an allocation meets.

    Revenue, sustainability points and training spend are MINIMUMS (we want at least the target). Food waste cost is a
    CAP (we want at most the target). TOL allows for tiny floating point differences, so a plan that hits a target
    exactly is not wrongly reported as missing it.

    Parameters
    ----------
    achieved : what the allocation delivers, in the order [revenue, waste cost, sustainability points, training spend].
    targets  : the board targets in the same order.

    Returns
    -------
    List of four True/False values.
    """
    return [achieved[0] >= targets[0] - TOL, achieved[1] <= targets[1] + TOL, achieved[2] >= targets[2] - TOL, achieved[3] >= targets[3] - TOL]

# Variables: spend on [refit, marketing, stock, training]
def max_revenue_with_three_targets(budget):
    """Best revenue possible if we insist on meeting the other three targets.

    A quick linear programme used before the goal programme: if even the best plan cannot reach the revenue target,
    then the targets genuinely conflict and a compromise is unavoidable.

    Parameters
    ----------
    budget : total launch budget in GBP.

    Returns
    -------
    (spend on [refit, marketing, stock, training], maximum year 1 revenue).
    """
    A_ub = [[1, 1, 1, 1], [0, 0, WASTE_PER_POUND, 0], [-SUST_PER_POUND, 0, 0, 0], [0, 0, 0, -1]]
    b_ub = [budget, TARGETS["waste_cap"], -TARGETS["sustainability"], -TARGETS["training_min"]]
    res = linprog(-REV, A_ub=A_ub, b_ub=b_ub, bounds=[(0, None)] * 4, method="highs")
    return res.x, -res.fun

x_check, best_rev = max_revenue_with_three_targets(BUDGET)
print("Best revenue while meeting the other three targets: £%s (target £%s)" % (format(best_rev, ",.0f"), format(TARGETS["revenue"], ",.0f")))
print("Revenue shortfall at best: £%s (%.1f%% of target)" % (format(TARGETS["revenue"] - best_rev, ",.0f"), 100 * (TARGETS["revenue"] - best_rev) / TARGETS["revenue"]))

res_budget = linprog([1, 1, 1, 1], A_ub=[[0, 0, WASTE_PER_POUND, 0], [-SUST_PER_POUND, 0, 0, 0], [0, 0, 0, -1], [-REV[0], -REV[1], -REV[2], -REV[3]]],
                     b_ub=[TARGETS["waste_cap"], -TARGETS["sustainability"], -TARGETS["training_min"], -TARGETS["revenue"]],
                     bounds=[(0, None)] * 4, method="highs")
MIN_BUDGET_ALL = res_budget.fun
print("Smallest budget that meets all four targets: £%s (£%s more than the ring fenced budget)" % (format(MIN_BUDGET_ALL, ",.0f"), format(MIN_BUDGET_ALL - BUDGET, ",.0f")))
print("\nConclusion: the targets conflict inside this budget, so a compromise is unavoidable. That is a goal programming problem.")

def goal_program(A_goal, targets, penalty, budget_row=None, budget=None, second_stage=None, tol=1e-9):
    """Solve a goal programme with linprog (a linear programming solver).

    In plain English: a goal programme does not demand that every target is met. It allows each target to be missed by
    a "deviation" and finds the spending plan that makes the weighted total of the UNWANTED deviations as small as
    possible. Every goal is written as   (what the plan delivers) + d_minus - d_plus = target,   where d_minus is the
    amount by which the plan falls short and d_plus the amount by which it overshoots. Only the unwanted one is
    penalised (for example a shortfall in revenue, or an excess of waste).

    Parameters
    ----------
    A_goal : (m, n) coefficients of the goals, written as  A x + d_minus - d_plus = target
    penalty: (m, 2) cost per unit of [d_minus, d_plus]; np.inf forbids that deviation
    budget_row, budget : optional hard constraint  budget_row . x <= budget
    second_stage : optional coefficient vector; if given, it is maximised among allocations that are optimal in stage 1
    Returns x, d_minus, d_plus and the stage 1 objective.
    """
    A_goal = np.asarray(A_goal, float); m, n = A_goal.shape
    penalty = np.asarray(penalty, float)
    cost = np.concatenate([np.zeros(n), np.where(np.isinf(penalty[:, 0]), 0, penalty[:, 0]), np.where(np.isinf(penalty[:, 1]), 0, penalty[:, 1])])
    A_eq = np.hstack([A_goal, np.eye(m), -np.eye(m)])
    bounds = [(0, None)] * n
    bounds += [(0, 0) if np.isinf(penalty[k, 0]) else (0, None) for k in range(m)]
    bounds += [(0, 0) if np.isinf(penalty[k, 1]) else (0, None) for k in range(m)]
    A_ub = b_ub = None
    if budget_row is not None:
        A_ub = np.concatenate([np.asarray(budget_row, float), np.zeros(2 * m)])[None, :]; b_ub = [budget]
    res = linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.asarray(targets, float), bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError("Solver failed: " + res.message)
    z = res.fun
    if second_stage is not None:
        A_ub2 = np.vstack([A_ub, cost[None, :]]) if A_ub is not None else cost[None, :]
        b_ub2 = list(b_ub or []) + [z + tol]
        res = linprog(np.concatenate([-np.asarray(second_stage, float), np.zeros(2 * m)]), A_ub=A_ub2, b_ub=b_ub2, A_eq=A_eq, b_eq=np.asarray(targets, float),
                      bounds=bounds, method="highs")
        if res.status != 0:
            raise RuntimeError("Second stage failed: " + res.message)
    return res.x[:n], res.x[n:n + m], res.x[n + m:], z

GOAL_NAMES = ["Year 1 revenue (£)", "Food waste cost (£)", "Sustainability points", "Training spend (£)"]
A_GOAL = np.array([REV, [0, 0, WASTE_PER_POUND, 0], [SUST_PER_POUND, 0, 0, 0], [0, 0, 0, 1]])
T_VEC = np.array([TARGETS["revenue"], TARGETS["waste_cap"], TARGETS["sustainability"], TARGETS["training_min"]])
BASE_WEIGHTS = np.array([0.40, 0.25, 0.25, 0.10])        # revenue, waste, sustainability, training

def solve(weights, rev=REV, waste=WASTE_PER_POUND, sust=SUST_PER_POUND, targets=T_VEC, budget=BUDGET):
    """The goal programme used in the report: weighted, normalised deviations plus a "spend every pound" second stage.

    * Each unwanted deviation is divided by its own target, so a shortfall of 1% in revenue counts the same as a
      shortfall of 1% in training, even though one is in pounds of revenue and the other in pounds of spend.
    * The budget is a hard limit: total spend cannot exceed it.
    * Stage 2: among all plans that are equally good on the goals, choose the one that earns the most revenue. This
      stops the solver leaving money unspent just because it makes no difference to the goals.

    Parameters
    ----------
    weights : importance of [revenue, waste, sustainability, training] goals (add to 1).
    rev, waste, sust, targets, budget : the supplied estimates and targets (default values come from the launch file).
              They can be changed to run the sensitivity checks.

    Returns
    -------
    x (spend on each of the four areas), what the plan achieves on each goal, d_minus, d_plus and the objective value.
    """
    A = np.array([rev, [0, 0, waste, 0], [sust, 0, 0, 0], [0, 0, 0, 1]])
    penalty = np.array([[weights[0] / targets[0], 0], [0, weights[1] / targets[1]], [weights[2] / targets[2], 0], [weights[3] / targets[3], 0]])
    x, dm, dp, z = goal_program(A, targets, penalty, budget_row=[1, 1, 1, 1], budget=budget, second_stage=rev)
    return x, A @ x, dm, dp, z

x_base, achieved, d_minus, d_plus, objective = solve(BASE_WEIGHTS)

alloc = pd.DataFrame({"Spend (£)": x_base, "Share of budget (%)": 100 * x_base / BUDGET,
                      "Revenue it earns (£)": x_base * REV}, index=AREAS)
alloc.loc["Total"] = [x_base.sum(), 100 * x_base.sum() / BUDGET, (x_base * REV).sum()]
alloc.round(1).to_csv(TABLES / "task3_allocation.csv")
print("Recommended allocation (status: optimal, weighted deviation = %.4f)" % objective)
print(alloc.round(1).to_string())

status = []
met_base = goals_met(achieved, T_VEC)
for k in range(4):
    gap = max(achieved[k] - T_VEC[k], 0) if k == 1 else max(T_VEC[k] - achieved[k], 0)
    gap = 0.0 if gap < TOL else gap
    status.append({"Goal": GOAL_NAMES[k], "Target": T_VEC[k], "Achieved": achieved[k], "Unwanted deviation": gap,
                   "Deviation as % of target": 100 * gap / T_VEC[k], "Target met": "Yes" if met_base[k] else "No"})
goals = pd.DataFrame(status).set_index("Goal")
goals.round(2).to_csv(TABLES / "task3_goal_achievement.csv")
print("\nGoal achievement:")
print(goals.round(2).to_string())

# Independent check: with three binding goals the allocation can be worked out by hand.
hand = np.array([TARGETS["sustainability"] / SUST_PER_POUND, 0, TARGETS["waste_cap"] / WASTE_PER_POUND, TARGETS["training_min"]])
hand[1] = BUDGET - hand.sum()
assert np.allclose(x_base, hand, atol=1.0), (x_base, hand)
print("\nCheck by hand: refit = sustainability target / points per £, stock = waste cap / waste cost per £, training = minimum, marketing = what is left.")
print("Hand calculation:", dict(zip(AREAS, hand.round(0))), "| solver agrees to within £1.")

# Figure: the recommended allocation and what it delivers against each target
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.8), gridspec_kw={"width_ratios": [1, 1.15]})
order = np.argsort(x_base)
ax1.barh([AREAS[i] for i in order], x_base[order], color=[AREA_COLOURS[i] for i in order], height=0.6, edgecolor="white", linewidth=1.5)
for pos, i in enumerate(order):
    ax1.text(x_base[i] + 800, pos, "£%s  (%.0f%%)" % (format(x_base[i], ",.0f"), 100 * x_base[i] / BUDGET), va="center", fontsize=9.5, color=INK)
ax1.set_xlim(0, x_base.max() * 1.45); ax1.xaxis.set_major_formatter(lambda v, _: "£%dk" % (v / 1000))
ax1.set_xlabel("Spend (£)"); ax1.set_title("Where the £%s goes" % format(BUDGET, ",.0f"), loc="left")

labels = ["Year 1 revenue\n(target: at least)", "Food waste cost\n(cap: at most)", "Sustainability points\n(target: at least)", "Training spend\n(target: at least)"]
ratio = 100 * achieved / T_VEC
colours = [(BLUE if row["Target met"] == "Yes" else RED) for _, row in goals.iterrows()]
yy = np.arange(4)[::-1]
ax2.barh(yy, ratio, color=colours, height=0.55, edgecolor="white", linewidth=1.5)
ax2.axvline(100, color=INK, lw=1.2, ls="--")
ax2.text(100.4, 0.02, "board target", transform=ax2.get_xaxis_transform(), ha="left", va="bottom", fontsize=8.5, color=INK_SOFT)
notes = ["£%s of £%s: %.1f%% short" % (format(achieved[0], ",.0f"), format(T_VEC[0], ",.0f"), goals.iloc[0]["Deviation as % of target"]),
         "£%s against a cap of £%s: at the cap" % (format(achieved[1], ",.0f"), format(T_VEC[1], ",.0f")),
         "%.0f points against %.0f: met" % (achieved[2], T_VEC[2]),
         "£%s against £%s: met" % (format(achieved[3], ",.0f"), format(T_VEC[3], ",.0f"))]
for y_pos, r, n in zip(yy, ratio, notes):
    ax2.text(80.8, y_pos + 0.40, n, va="center", ha="left", color=INK, fontsize=9)
ax2.set_yticks(yy); ax2.set_yticklabels(labels); ax2.set_xlim(80, 106); ax2.xaxis.set_major_formatter(lambda v, _: "%d%%" % v)
ax2.set_xlabel("Share of board target delivered (axis starts at 80%). Blue = met, red = missed.")
ax2.set_title("Three targets met, revenue %.1f%% short" % goals.iloc[0]["Deviation as % of target"], loc="left")
fig.suptitle("Recommended launch budget allocation", x=0.01, ha="left", fontsize=13, fontweight="bold")
plt.tight_layout(rect=(0, 0, 1, 0.94)); plt.savefig(FIGS / "task3_allocation_and_goals.png", dpi=200, bbox_inches="tight"); plt.show()

def outcome(x):
    """Report what any spending plan x would deliver on each target (used to compare with the simple baselines)."""
    a = A_GOAL @ x
    return {"Revenue (£)": a[0], "Revenue vs target (%)": 100 * a[0] / T_VEC[0], "Waste cost (£)": a[1], "Waste vs cap (%)": 100 * a[1] / T_VEC[1],
            "Sustainability points": a[2], "Points vs target (%)": 100 * a[2] / T_VEC[2], "Training (£)": a[3],
            "Targets met (of 4)": sum(goals_met(a, T_VEC))}

equal_split = np.full(4, BUDGET / 4)
revenue_first = np.array([0, 0, BUDGET, 0])
baselines = pd.DataFrame({"Recommended (goal programming)": outcome(x_base), "Equal split (25% each)": outcome(equal_split),
                          "Revenue first (all in stock)": outcome(revenue_first)}).T
baselines.round(1).to_csv(TABLES / "task3_baseline_comparison.csv")
print(baselines.round(1).to_string())

# (1) Weight on revenue from 5% to 95%, other weights keeping their proportions (waste 25 : sustainability 25 : training 10)
def weights_for_revenue(wr):
    """Make a weight set in which revenue has weight wr and the other three goals share the rest in their usual proportions."""
    others = np.array([0.25, 0.25, 0.10]); others = others / others.sum() * (1 - wr)
    return np.array([wr, *others])

grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
sweep = np.array([solve(weights_for_revenue(w))[0] for w in grid])
sweep_rev = np.array([A_GOAL[0] @ s for s in sweep])
changed = np.abs(sweep - x_base).max(axis=1) > 100

# find the switch point more precisely by bisection
lo, hi = BASE_WEIGHTS[0], 0.95
for _ in range(40):
    mid = (lo + hi) / 2
    if np.abs(solve(weights_for_revenue(mid))[0] - x_base).max() > 100: hi = mid
    else: lo = mid
SWITCH = hi
x_after = solve(weights_for_revenue(SWITCH + 0.02))[0]
print("The allocation stays the same for any weight on revenue up to %.1f%% (base case: %.0f%%)." % (100 * SWITCH, 100 * BASE_WEIGHTS[0]))
print("Above that, training is cut and the money moves to marketing so that the revenue target is met:")
print(pd.DataFrame({"Base": x_base, "Revenue weight %.0f%%" % (100 * (SWITCH + 0.02)): x_after}, index=AREAS).round(0).to_string())

# (2) Random weights: how often does the allocation match the recommendation?
rng = np.random.default_rng(SEED)
draws = rng.dirichlet(np.ones(4), size=2000)
same = []
for w in draws:
    same.append(np.abs(solve(w)[0] - x_base).max() <= 100)
same = np.array(same)
print("2,000 random weightings (any weight on any goal): allocation identical to the recommendation in %.0f%% of them." % (100 * same.mean()))
print("Average weight on revenue where the allocation is unchanged: %.0f%%; where it changes: %.0f%% (so it changes only when revenue dominates)."
      % (100 * draws[same, 0].mean(), 100 * draws[~same, 0].mean()))

# (3) Assumption checks, one at a time
tests = {"Recommended (base)": dict(),
         "Revenue per £ 10% lower": dict(rev=REV * 0.9), "Revenue per £ 10% higher": dict(rev=REV * 1.1),
         "Waste cost per £ of stock 10% lower": dict(waste=WASTE_PER_POUND * 0.9), "Waste cost per £ of stock 10% higher": dict(waste=WASTE_PER_POUND * 1.1),
         "Sustainability points per £ 10% lower": dict(sust=SUST_PER_POUND * 0.9), "Sustainability points per £ 10% higher": dict(sust=SUST_PER_POUND * 1.1),
         "Revenue target 5% lower": dict(targets=T_VEC * np.array([0.95, 1, 1, 1])), "Revenue target 5% higher": dict(targets=T_VEC * np.array([1.05, 1, 1, 1])),
         "Budget 5% lower": dict(budget=BUDGET * 0.95), "Budget 5% higher": dict(budget=BUDGET * 1.05)}
rows = []
for name, kw in tests.items():
    xs, ach, dm_, dp_, z_ = solve(BASE_WEIGHTS, **kw)
    tg = kw.get("targets", T_VEC)
    met = goals_met(ach, tg)
    rows.append({"Test": name, **{a: v for a, v in zip(AREAS, xs)}, "Largest change in any line (£)": np.abs(xs - x_base).max(),
                 "Largest change (% of budget)": 100 * np.abs(xs - x_base).max() / BUDGET, "Revenue (£)": ach[0],
                 "Revenue % of target": 100 * ach[0] / tg[0], "Targets met (of 4)": sum(met)})
assump = pd.DataFrame(rows).set_index("Test")
assump.round(1).to_csv(TABLES / "task3_assumption_sensitivity.csv")
print("\nOne at a time changes to the supplied estimates, targets and budget:")
print(assump.round(1).to_string())

MARKETING_SUPPLIED = REV[1]
mscales = np.round(np.arange(1.00, 0.1999, -0.05), 2)
rows = []
for m in mscales:
    r = REV.copy(); r[1] = MARKETING_SUPPLIED * m
    xs, ach, *_ = solve(BASE_WEIGHTS, rev=r)
    rows.append({"Marketing return as % of supplied": 100 * m, "Marketing return per £": r[1], **{a: v for a, v in zip(AREAS, xs)},
                 "Revenue (£)": ach[0], "Revenue % of target": 100 * ach[0] / T_VEC[0],
                 "Largest change in any line (% of budget)": 100 * np.abs(xs - x_base).max() / BUDGET,
                 "Targets met (of 4)": sum(goals_met(ach, T_VEC))})
mk = pd.DataFrame(rows).set_index("Marketing return as % of supplied")
mk.round(2).to_csv(TABLES / "task3_marketing_stress_test.csv")
print("Supplied marketing return: £%.2f of year 1 revenue per £1 spent." % MARKETING_SUPPLIED)
print(mk[AREAS + ["Revenue (£)", "Revenue % of target", "Largest change in any line (% of budget)", "Targets met (of 4)"]].round(1).iloc[::2].to_string())
def marketing_alloc(m):
    """Recommended allocation if marketing earned only a fraction m of the supplied revenue per pound (m = 1 is the supplied value)."""
    r = REV.copy(); r[1] = MARKETING_SUPPLIED * m
    return solve(BASE_WEIGHTS, rev=r)[0]
lo_m, hi_m = 0.5, 1.0            # allocation changes at lo_m, is unchanged at hi_m
for _ in range(40):
    mid_m = (lo_m + hi_m) / 2
    if np.abs(marketing_alloc(mid_m) - x_base).max() > 100: lo_m = mid_m
    else: hi_m = mid_m
MK_SWITCH = hi_m
print("\nThe allocation stays the same while marketing returns at least %.0f%% of the supplied £%.2f per £ (that is £%.2f per £)." % (100 * MK_SWITCH, MARKETING_SUPPLIED, MK_SWITCH * MARKETING_SUPPLIED))
print("Below that, marketing money moves into refit, because refit is the only area that earns sustainability points and then looks better value than marketing.")
low = mk.iloc[-1]
print("At only %.0f%% of the supplied return, revenue falls to £%s (%.0f%% of target) and %d of 4 targets are met." %
      (low.name, format(low["Revenue (£)"], ",.0f"), low["Revenue % of target"], low["Targets met (of 4)"]))

# Figure: what happens to the plan if marketing works less well than supplied
# A finer grid (1% steps) for the picture, so the switch near 75% shows as a sharp step and not a slope between two coarse points
fine_m = np.round(np.arange(1.00, 0.1999, -0.01), 2)
fine_x = np.array([marketing_alloc(m) for m in fine_m])
fine_rev_pct = np.array([100 * (np.r_[REV[0], MARKETING_SUPPLIED * m, REV[2], REV[3]] @ xv) / T_VEC[0] for m, xv in zip(fine_m, fine_x)])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.6))
ax1.stackplot(100 * fine_m, fine_x.T / 1000, labels=AREAS, colors=AREA_COLOURS, alpha=1.0, edgecolor="white", linewidth=1.2)
ax1.set_xlim(100, 20); ax1.set_ylim(0, BUDGET / 1000)
ax1.xaxis.set_major_formatter(lambda v, _: "%d%%" % v)
ax1.set_xlabel("Marketing return as % of the supplied figure"); ax1.set_ylabel("Spend (£ thousand)")
ax1.set_title("Where the money would go", loc="left", fontsize=11)
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False, fontsize=9)
ax2.plot(100 * fine_m, fine_rev_pct, color=BLUE, lw=2.2)
ax2.axhline(100, color=INK, ls="--", lw=1.2); ax2.text(20, 100.5, "board target", fontsize=8.5, ha="right", color=INK_SOFT)
ax2.set_xlim(100, 20); ax2.xaxis.set_major_formatter(lambda v, _: "%d%%" % v); ax2.yaxis.set_major_formatter(lambda v, _: "%d%%" % v)
ax2.set_xlabel("Marketing return as % of the supplied figure"); ax2.set_ylabel("Year 1 revenue, as % of target")
ax2.set_title("Revenue against the board target", loc="left", fontsize=11)
fig.suptitle("How much does the plan rely on the supplied marketing return?", x=0.01, ha="left", fontsize=13, fontweight="bold")
plt.tight_layout(rect=(0, 0, 1, 0.94)); plt.savefig(FIGS / "task3_marketing_stress_test.png", dpi=200, bbox_inches="tight"); plt.show()

# Revenue estimates scaled 80% to 120%: when does the revenue target stop being missed?
scales = np.round(np.arange(0.80, 1.2001, 0.01), 2)
scale_rev = []
for s in scales:
    xs, ach, *_ = solve(BASE_WEIGHTS, rev=REV * s)
    scale_rev.append(100 * ach[0] / T_VEC[0])
scale_rev = np.array(scale_rev)
BREAK_EVEN = 100 * (T_VEC[0] / best_rev - 1)
print("The revenue target is reached if the supplied revenue per £ figures are %.1f%% higher than estimated." % BREAK_EVEN)

# Figure: how stable is the recommendation?
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
ax1.stackplot(100 * grid, sweep.T / 1000, labels=AREAS, colors=AREA_COLOURS, alpha=1.0, edgecolor="white", linewidth=1.2)
ax1.axvline(100 * BASE_WEIGHTS[0], color=INK, ls="--", lw=1.2); ax1.text(100 * BASE_WEIGHTS[0], BUDGET / 1000 + 2, "base case (40%)", fontsize=8.5, ha="center", color=INK_SOFT, clip_on=False)
ax1.axvline(100 * SWITCH, color=INK, ls="--", lw=1.2); ax1.text(100 * SWITCH, BUDGET / 1000 + 2, "allocation changes (%.0f%%)" % (100 * SWITCH), fontsize=8.5, ha="center", color=INK, fontweight="bold", clip_on=False)
ax1.set_xlim(5, 95); ax1.set_ylim(0, BUDGET / 1000); ax1.xaxis.set_major_formatter(lambda v, _: "%d%%" % v)
ax1.set_xlabel("Weight on the revenue target")
ax1.set_ylabel("Spend (£ thousand)"); ax1.set_title("The split does not move until revenue dominates", loc="left", fontsize=11, pad=22)
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False, fontsize=9)

ax2.plot(100 * scales, scale_rev, color=BLUE, lw=2.2)
ax2.axhline(100, color=INK, ls="--", lw=1.2); ax2.text(80.5, 100.4, "board target", fontsize=8.5, color=INK_SOFT)
ax2.plot(100, 100 * achieved[0] / T_VEC[0], "D", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=1.2)
ax2.annotate("supplied estimates:\n%.1f%% of target" % (100 * achieved[0] / T_VEC[0]), (100, 100 * achieved[0] / T_VEC[0]), xytext=(81.5, 96.5), fontsize=9, color=INK,
             arrowprops=dict(arrowstyle="-", color=GREY_DARK))
ax2.axvline(100 + BREAK_EVEN, color=GREY_DARK, ls=":", lw=1.6); ax2.text(100 + BREAK_EVEN + 0.6, 88, "target reached if\nestimates are %.1f%% higher" % BREAK_EVEN, fontsize=8.5, color=INK)
ax2.set_xlim(80, 120); ax2.set_ylim(80, 103); ax2.xaxis.set_major_formatter(lambda v, _: "%d%%" % v); ax2.yaxis.set_major_formatter(lambda v, _: "%d%%" % v)
ax2.set_xlabel("Revenue per £ spent, as % of the supplied estimates"); ax2.set_ylabel("Year 1 revenue, as % of target")
ax2.set_title("A small improvement in the revenue estimates closes the gap", loc="left", fontsize=11, pad=22)
fig.suptitle("How sensitive is the recommended allocation?", x=0.01, ha="left", fontsize=13, fontweight="bold")
plt.tight_layout(rect=(0, 0, 1, 0.94)); plt.savefig(FIGS / "task3_sensitivity.png", dpi=200, bbox_inches="tight"); plt.show()

plausible = grid[(grid >= 0.10) & (grid <= 0.60)]
weight_moves, deteriorations = [], []
for w in plausible:
    xs, ach, *_ = solve(weights_for_revenue(w))
    met = goals_met(ach, T_VEC)
    weight_moves.append(np.abs(xs - x_base).max())
    deteriorations.append(any(b and not m for b, m in zip(met_base, met)))       # a target that was met is now missed

assump_tests = assump.drop(index=["Recommended (base)", "Budget 5% lower", "Budget 5% higher"])
for name in assump_tests.index:
    tg = T_VEC * np.array([0.95, 1, 1, 1]) if name == "Revenue target 5% lower" else (T_VEC * np.array([1.05, 1, 1, 1]) if name == "Revenue target 5% higher" else T_VEC)
    kw = tests[name]
    xs, ach, *_ = solve(BASE_WEIGHTS, **kw)
    deteriorations.append(any(b and not m for b, m in zip(met_base, goals_met(ach, kw.get("targets", T_VEC)))))

max_move_pct = max(max(weight_moves) / BUDGET, assump_tests["Largest change in any line (£)"].max() / BUDGET) * 100
if any(deteriorations):
    verdict = "FRAGILE"
elif max_move_pct > 5:
    verdict = "CONDITIONAL"
else:
    verdict = "ROBUST"
print("Plausible weight tests: revenue weight from %.0f%% to %.0f%%; largest move in any line: £%.0f" % (100 * plausible.min(), 100 * plausible.max(), max(weight_moves)))
print("Largest move in any weight or assumption test: %.1f%% of the budget (limit for 'robust': 5%%)" % max_move_pct)
print("A target that was met becomes missed in any plausible test: %s" % any(deteriorations))
more_met = assump_tests.index[assump_tests["Targets met (of 4)"] == 4].tolist()
print("Tests in which all four targets are met: %s" % more_met)
print("\nVERDICT on weights and on one at a time estimate errors of 10%%: %s" % verdict)
MK_DROP = 100 * (1 - MK_SWITCH)
print("Extra test, marketing return: the allocation survives a fall of only %.0f%% in the supplied marketing return." % MK_DROP)
if verdict == "ROBUST" and MK_DROP < 30:
    verdict = "CONDITIONAL"
    print("A fall of that size is well within what the Store analysis panel suggests could happen, so the overall verdict is lowered to CONDITIONAL.")
print("\nOVERALL VERDICT: %s (on the marketing return holding above about %.0f%% of the supplied figure)" % (verdict, 100 * MK_SWITCH))

# Business summary printed so the numbers in the report can be checked
print("RECOMMENDED ALLOCATION")
for a, v in zip(AREAS, x_base):
    print("  %-18s £%s (%.1f%% of budget)" % (a, format(v, ",.0f"), 100 * v / BUDGET))
print("\nWHAT IS MET AND MISSED")
print("  Revenue: £%s against £%s, short by £%s (%.1f%%), about £%s a week over a year" %
      (format(achieved[0], ",.0f"), format(T_VEC[0], ",.0f"), format(goals.iloc[0]["Unwanted deviation"], ",.0f"), goals.iloc[0]["Deviation as % of target"], format(goals.iloc[0]["Unwanted deviation"] / 52, ",.0f")))
print("  Waste cost, sustainability points and training minimum are met exactly (each sits right at its limit).")
print("\nTHE PRICE OF THE BRAND COMMITMENTS")
revenue_max = A_GOAL[0] @ revenue_first
print("  Putting every pound in stock would earn £%s but cost £%s in waste (%.1fx the cap), with %.0f sustainability points and no training."
      % (format(revenue_max, ",.0f"), format(A_GOAL[1] @ revenue_first, ",.0f"), (A_GOAL[1] @ revenue_first) / T_VEC[1], A_GOAL[2] @ revenue_first))
print("\nCLOSING THE REVENUE GAP")
print("  Extra budget needed to meet all four targets: £%s (%.1f%% more)." % (format(MIN_BUDGET_ALL - BUDGET, ",.0f"), 100 * (MIN_BUDGET_ALL - BUDGET) / BUDGET))
print("  Or: the revenue per £ estimates would need to be %.1f%% higher." % BREAK_EVEN)
