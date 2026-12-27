# Bramble & Vale | Retail expansion

Which of five sites should a fictional retailer lease, and how should it spend £162,000? The model favours **Portview Square, Bristol**. Its proposed launch plan meets three of four board targets and projects £438,309 in first-year revenue, £20,191 below target.

[Open interactive dashboard](https://paras-an.github.io/bramble_vale_retail_strategy/) · [Decision brief](docs/Expansion_Brief.pdf)

**Analysis** · Python, pandas, NumPy, SciPy, scikit-learn and Matplotlib  
**Dashboard** · HTML, CSS and JavaScript

![Bramble and Vale site rankings and launch budget](docs/preview.png)

## Decision

1. **Store performance.** Analyse 80 stores over 52 weeks. Exclude three refit weeks and use store averages to avoid treating weekly observations as independent stores. Omit footfall from the main model because 25 stores lacked sensors. In repeated five-fold validation, the full regression reduced weekly revenue RMSE from £1,799 to £1,179. Staffing had the largest estimated standardised association. The population interval included zero.
2. **Location.** Combine six criteria using management preferences and store evidence. Portview led TOPSIS, weighted sum and VIKOR. It ranked first in 87.2% of 10,000 random weight trials and 82.8% when scores varied too. These shares measure sensitivity to assumptions. They do not estimate the probability of a successful opening.
3. **Budget.** Minimise weighted deviations from revenue, food waste cost, sustainability and training goals using linear programming. Then maximise revenue among tied solutions. The base case allocates £59,119.50 to refit, £54,395.73 to marketing, £28,984.77 to stock and £19,500 to training.

## Try the stress test

Drag the marketing slider from 80% to 75%. At 75%, the assumed return is £2.235 per pound, slightly below the £2.24 refit return. The model reallocates marketing to refit, and projected revenue falls to £398,056. The recommendation is to stage marketing spend and measure incremental sales before releasing the second half. The historical same-week marketing association cannot validate a first-year return.

## Reproduce the results

Open `docs/index.html` directly. Run `python3 build_dashboard.py` to embed the included aggregate tables again. The case narrative and target labels are specific to this scenario.

To rerun the analysis, the original private case inputs are required. Place local copies in `data_original/` named `bramble_store_panel.csv`, `bramble_site_options.csv` and `bramble_launch.csv`. Keep the original column names, row order and input blocks. From the project root run

```sh
python3 -m pip install -r requirements.txt
python3 src/store_performance.py
python3 src/site_selection.py
python3 src/launch_budget.py
python3 build_dashboard.py --refresh
```

The analysis scripts generate local tables and charts. The dashboard uses seven selected output tables. The source files, individual store records and original submission are private.

Analysis and dashboard by Paras Yadav.
