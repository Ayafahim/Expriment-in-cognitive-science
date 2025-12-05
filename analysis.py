import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from scipy import stats

# ============================================================
# 1. LOAD RAW EXCEL FILES
# ============================================================

file1 = 'Survey responses .xlsx'        # Survey 1
file2 = 'Survey nr 2 responses .xlsx'   # Survey 2

def build_long_df(file_path, survey_label, base_id):
    """
    Reads one Excel workbook where each sheet is 'Participant X'
    and returns a long dataframe with Participant ID and Survey label.
    
    base_id is used so Survey 1 and Survey 2 don't overlap:
      - Survey 1: 101–116
      - Survey 2: 201–228
    """
    xls = pd.ExcelFile(file_path)
    dfs = []
    for sheet in xls.sheet_names:
        if not sheet.lower().startswith('participant'):
            continue
        df = pd.read_excel(xls, sheet_name=sheet)
        pid = int(sheet.split()[-1])
        df['Participant'] = base_id + pid
        df['Survey'] = survey_label
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

df1 = build_long_df(file1, survey_label=1, base_id=100)
df2 = build_long_df(file2, survey_label=2, base_id=200)

# Merge both surveys
combined = pd.concat([df1, df2], ignore_index=True)

# ============================================================
# 2. DEFINE RISKY vs SAFE ANSWERS PER QUESTION
# ============================================================

# Map each Question -> set of all observed answers
qmap = {}
for q, a in zip(combined['Question'], combined['Answer']):
    qmap.setdefault(q, set()).add(a)

def get_pct(text):
    """Extract the first 'XX%' pattern as an integer, or None."""
    m = re.search(r'(\d+)\s*%', str(text))
    return int(m.group(1)) if m else None

risky_answer_map = {}
safe_answer_map = {}

for q, ans_set in qmap.items():
    # Remove timeouts from the answer set
    real = [a for a in ans_set if a != "No answer (timed out)"]
    
    # 1) Prefer classification by "chance" keyword (usually risky)
    chance_flags = [("chance" in str(a)) for a in real]
    if sum(chance_flags) == 1:
        risky_answer_map[q] = real[chance_flags.index(True)]
        safe_answer_map[q] = real[1 - chance_flags.index(True)]
    else:
        # 2) Fallback: classify by presence of %
        pct_flags = [('%' in str(a)) for a in real]
        if sum(pct_flags) == 1:
            risky_answer_map[q] = real[pct_flags.index(True)]
            safe_answer_map[q] = real[1 - pct_flags.index(True)]
        else:
            # 3) Extreme fallback: just take first as risky, second as safe
            # (shouldn't really happen with your data)
            risky_answer_map[q] = real[0]
            safe_answer_map[q] = real[1]

# Add columns with the mapped risky & safe answers
combined['RiskyAnswer'] = combined['Question'].map(risky_answer_map)
combined['SafeAnswer'] = combined['Question'].map(safe_answer_map)

# ============================================================
# 3. CODE TIMEOUTS + RISKY CHOICE + RARITY
# ============================================================

# Timeouts
combined['timeout'] = combined['Answer'] == "No answer (timed out)"

# Risky choice: 1 if they chose the risky answer, 0 if safe, NaN if timeout
combined['risky_choice'] = np.where(
    combined['timeout'],
    np.nan,
    (combined['Answer'] == combined['RiskyAnswer']).astype(float)
)

# Probability of the desirable outcome in the risky option
prob_map = {q: get_pct(risky_answer_map[q]) for q in risky_answer_map}

# Rarity: "rare" if p <= 10%, "common" otherwise
rarity_map = {
    q: ("rare" if (p is not None and p <= 10) else "common")
    for q, p in prob_map.items()
}

combined['p_desirable'] = combined['Question'].map(prob_map)
combined['rarity'] = combined['Question'].map(rarity_map)

print("Number of participants:", combined['Participant'].nunique())
print("Timeout rate:", combined['timeout'].mean())

# ============================================================
# 4. SAVE CLEANED TRIAL-LEVEL DATASET
# ============================================================

combined.to_csv('all_trials_with_coding_44.csv', index=False)
print("Saved cleaned trial-level data to all_trials_with_coding_44.csv")

# ============================================================
# 5. PARTICIPANT × CONDITION SUMMARY (for plots & t-tests)
# ============================================================

# Remove timeouts for main analysis
analysis = combined[~combined['timeout']].copy()

cond = (
    analysis
    .groupby(['Participant', 'rarity', 'Timed'])['risky_choice']
    .agg(['mean', 'count'])
    .reset_index()
    .rename(columns={'mean': 'prop_risky', 'count': 'n_trials'})
)

cond.to_csv('participant_condition_props_44.csv', index=False)
print("Saved participant × condition summary to participant_condition_props_44.csv")

summary = (
    cond.groupby(['rarity', 'Timed'])['prop_risky']
    .agg(['mean', 'std', 'count'])
    .reset_index()
)
summary.to_csv('condition_summary_overall_44.csv', index=False)
print("Saved condition summary to condition_summary_overall_44.csv")
print(summary)

# ============================================================
# 6. BOXPLOT OF RISKY CHOICES BY CONDITION
# ============================================================

cond['label'] = cond.apply(
    lambda r: f"{r['rarity']}\n{'Timed' if r['Timed'] else 'No time'}", axis=1
)

labels = cond['label'].unique()
data = [cond[cond['label'] == lab]['prop_risky'] for lab in labels]

fig, ax = plt.subplots()
ax.boxplot(data, labels=labels)
ax.set_ylabel('Proportion risky choices')
ax.set_title('Risky choices by outcome rarity and time pressure (N=44)')
fig.tight_layout()
plt.savefig('risky_choices_boxplot_44.png', dpi=300)
plt.show()
print("Saved boxplot to risky_choices_boxplot_44.png")

# ============================================================
# 7. BASIC PAIRED T-TESTS
# ============================================================

pivot = cond.pivot_table(
    index='Participant',
    columns=['rarity', 'Timed'],
    values='prop_risky'
)

def paired_stats(a, b, label):
    diff = a - b
    diff= diff.dropna()
    t, p = stats.ttest_rel(a, b, nan_policy='omit')
    print(f"\n{label}")
    print("N =", len(diff))
    print("Mean diff =", diff.mean())
    print("t =", t, "p =", p)

paired_stats(
    pivot[('common', False)],
    pivot[('rare', False)],
    "Common vs rare (No time)"
)

paired_stats(
    pivot[('common', True)],
    pivot[('rare', True)],
    "Common vs rare (Timed)"
)

paired_stats(
    pivot[('rare', False)],
    pivot[('rare', True)],
    "No time vs Timed (rare)"
)

paired_stats(
    pivot[('common', False)],
    pivot[('common', True)],
    "No time vs Timed (common)"
)

# ============================================================
# 8. OPTIONAL: LOGISTIC REGRESSION (statsmodels)
# ============================================================

try:
    import statsmodels.formula.api as smf
    
    analysis_for_logit = analysis.dropna(subset=['risky_choice']).copy()
    analysis_for_logit['Timed_bool'] = analysis_for_logit['Timed'].astype(int)
    
    # rare is reference level for rarity
    logit_model = smf.logit(
        'risky_choice ~ C(rarity) * Timed_bool',
        data=analysis_for_logit
    ).fit(disp=False)
    
    print("\nLogistic regression results:")
    print(logit_model.summary2())
except Exception as e:
    print("\nCould not run logistic regression:", e)
