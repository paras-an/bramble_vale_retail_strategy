"""Bundle selected model outputs for offline viewing."""
from pathlib import Path
import csv
import json
import shutil
import sys

root = Path(__file__).resolve().parent
results = root / "results"
tables = root / "outputs" / "tables"
files = {
    "sites": "task2_base_case_scores",
    "trials": "task2_monte_carlo",
    "budget": "task3_marketing_stress_test",
    "effects": "task1_standardised_effects",
    "models": "task1_cv_comparison",
    "goals": "task3_goal_achievement",
    "weights": "task2_weights",
}
data = {}
for key, filename in files.items():
    target = results / (key + ".csv")
    if "--refresh" in sys.argv:
        shutil.copyfile(tables / (filename + ".csv"), target)
    with target.open(encoding="utf-8") as source:
        reader = csv.reader(source)
        next(reader)
        data[key] = list(reader)

assert len(data["sites"]) == 5
assert all(abs(sum(map(float, row[2:6])) - 162000) < 0.05 for row in data["budget"])
template = (root / "src/dashboard.html").read_text()
payload = json.dumps(data, ensure_ascii=False).replace("<", r"\u003c")
(root / "docs/index.html").write_text(template.replace("RESULTS_HERE", payload))
