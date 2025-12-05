import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

# ======================================================
# 1. LOAD & COMBINE ALL SHEETS
# ======================================================

FILE = "/Users/aya/Desktop/Expriment in cognitive science/Survey responses  (1).xlsx"

# Load ALL sheets in the Excel file
all_sheets = pd.read_excel(FILE, sheet_name=None)

df_list = []

for sheet_name, sheet_df in all_sheets.items():

    # If Participant column missing, use sheet name
    if "Participant" not in sheet_df.columns:
        sheet_df["Participant"] = sheet_name

    # Ensure every participant has a unique ID
    sheet_df["Participant"] = sheet_df["Participant"].fillna(sheet_name)

    df_list.append(sheet_df)

# Combine all sheets into one dataframe
df = pd.concat(df_list, ignore_index=True)

print("Loaded sheets:", list(all_sheets.keys()))
print("Combined dataset rows:", len(df))
print("Unique participants:", df["Participant"].nunique())
print("Participants:", df["Participant"].unique())
print("\nColumns:", df.columns)


# ======================================================
# 2. RENAME / STANDARDIZE COLUMNS
# ======================================================

df = df.rename(columns={
    "Rarity": "rarity",
    "Timed": "timed",
    "Choice": "choice",
    "OutcomeDelta": "outcomeDelta",
    "TotalScoreAfter": "totalScoreAfter",
})

PARTICIPANT_COL = "Participant"

if PARTICIPANT_COL not in df.columns:
    raise ValueError("Participant column missing after combining sheets.")


# ======================================================
# 3. BASIC CLEANING
# ======================================================

# Keep only real choices
df = df[df["choice"].isin(["safe", "risky"])]

# Clean rarity
df["rarity"] = df["rarity"].str.lower().str.strip()

# Clean timed
if df["timed"].dtype == "O":
    df["timed"] = df["timed"].str.lower().isin(["true", "1", "yes", "timed"])
else:
    df["timed"] = df["timed"].astype(bool)

# DV = binary risky choice
df["is_risky"] = (df["choice"] == "risky").astype(int)

# Condition name
df["condition"] = df["rarity"].str.capitalize() + "-" + np.where(df["timed"], "Timed", "Untimed")


print("\nUnique conditions:", df["condition"].unique())


# ======================================================
# 4. DESCRIPTIVE TRIAL-LEVEL STATS
# ======================================================

cond_descriptives = (
    df.groupby("condition")["is_risky"]
    .agg(["mean", "std", "count"])
    .reset_index()
    .rename(columns={"mean": "risky_mean", "std": "risky_sd", "count": "n_trials"})
)

print("\n=== Trial-level descriptive statistics ===")
print(cond_descriptives)


# ======================================================
# 5. SUBJECT-LEVEL AGGREGATION
# ======================================================

subj_cond = (
    df.groupby([PARTICIPANT_COL, "rarity", "timed"])["is_risky"]
    .mean()
    .reset_index()
)

subj_cond["condition"] = subj_cond["rarity"].str.capitalize() + "-" + np.where(subj_cond["timed"], "Timed", "Untimed")

print("\nFirst rows of subject-level means:")
print(subj_cond.head())


# ======================================================
# 6. LOGISTIC GEE (GLMM-TYPE ANALYSIS)
# ======================================================

df["rarity"] = df["rarity"].astype("category")

gee_logit = smf.gee(
    "is_risky ~ rarity * timed",
    groups=PARTICIPANT_COL,
    data=df,
    family=sm.families.Binomial()
)
gee_logit_res = gee_logit.fit()

print("\n=== Logistic GEE (risky ~ rarity * timed) ===")
print(gee_logit_res.summary())


# ======================================================
# 7. POISSON GEE (COUNTS) — OPTIONAL
# ======================================================

counts = (
    df.groupby([PARTICIPANT_COL, "rarity", "timed"])
    .agg(
        n_risky=("is_risky", "sum"),
        n_trials=("is_risky", "size")
    )
    .reset_index()
)

counts = counts[counts["n_trials"] > 0]
counts["rarity"] = counts["rarity"].astype("category")
counts["offset"] = np.log(counts["n_trials"])

gee_pois = smf.gee(
    "n_risky ~ rarity * timed",
    groups=PARTICIPANT_COL,
    data=counts,
    family=sm.families.Poisson(),
    offset=counts["offset"]
)
gee_pois_res = gee_pois.fit()

print("\n=== Poisson GEE (risky counts ~ rarity * timed) ===")
print(gee_pois_res.summary())


# ======================================================
# 8. SUBJECT-LEVEL T-TESTS
# ======================================================

pivot = subj_cond.pivot(
    index=PARTICIPANT_COL,
    columns="condition",
    values="is_risky"
)
print("\nPivot table (participants × conditions):")
print(pivot.head())

# Timed vs Untimed
timed_means = (
    subj_cond.groupby([PARTICIPANT_COL, "timed"])["is_risky"]
    .mean()
    .unstack()
)

if timed_means.shape[1] == 2:
    tstat, pval = stats.ttest_rel(timed_means[True], timed_means[False])
    print("\n=== T-test: Timed vs Untimed ===")
    print(f"t = {tstat:.3f}, p = {pval:.4f}")
else:
    print("\nT-test skipped: some participants missing conditions.")

# Rare vs Common
rarity_means = (
    subj_cond.groupby([PARTICIPANT_COL, "rarity"])["is_risky"]
    .mean()
    .unstack()
)

if rarity_means.shape[1] == 2:
    tstat2, pval2 = stats.ttest_rel(rarity_means["rare"], rarity_means["common"])
    print("\n=== T-test: Rare vs Common ===")
    print(f"t = {tstat2:.3f}, p = {pval2:.4f}")
else:
    print("\nT-test skipped: missing rare/common for some participants.")


# ======================================================
# 9. BOXPLOTS WITH INDIVIDUAL DATA
# ======================================================

conditions_order = [
    "Common-Untimed",
    "Common-Timed",
    "Rare-Untimed",
    "Rare-Timed",
]

data_for_box = [
    subj_cond.loc[subj_cond["condition"] == c, "is_risky"].values
    for c in conditions_order
]

fig, ax = plt.subplots(figsize=(8, 5))

# Boxplots
ax.boxplot(data_for_box, positions=range(1, len(conditions_order) + 1))

# Individual points (jittered)
for i, c in enumerate(conditions_order, start=1):
    y = subj_cond.loc[subj_cond["condition"] == c, "is_risky"].values
    x = np.random.normal(i, 0.05, size=len(y))
    ax.scatter(x, y, alpha=0.7)

ax.set_xticks(range(1, len(conditions_order) + 1))
ax.set_xticklabels(conditions_order, rotation=20)
ax.set_ylabel("Proportion risky choices")
ax.set_title("Risky choice by condition (boxplots + individual participants)")

plt.tight_layout()
plt.show()

print("\nAnalysis finished")
