import warnings
import numpy as np
import pandas as pd

GRADE_ORDER = ['A', 'B', 'C', 'D', 'E', 'F', 'G']

AGE_MAX = 100
CREDIT_HISTORY_MIN_AGE = 18

AGE_BINS = [0, 25, 35, 45, 55, np.inf]
AGE_LABELS = ['Young', 'Early_Career', 'Mid_Career', 'Senior', 'Older']

EMPLOYMENT_BINS = [-1, 2, 5, 10, np.inf]
EMPLOYMENT_LABELS = ['Entry_Level', 'Junior', 'Experienced', 'Highly_Experienced']

INTEREST_BINS = [0, 8, 12, 16, np.inf]
INTEREST_LABELS = ['Very_Low', 'Low', 'Medium', 'High']

CREDIT_BINS = [0, 2, 5, 10, np.inf]
CREDIT_LABELS = ['Very_Short', 'Short', 'Medium', 'Long']


def cut_with_missing(series, bins, labels):
    binned = pd.cut(series, bins=bins, labels=labels, include_lowest=True)
    outside_bins = series.notna() & binned.isna()

    if outside_bins.any():
        warnings.warn(
            f"{int(outside_bins.sum())} non-missing values fall outside the bins of {series.name}"
        )

    return binned.cat.add_categories("Missing").fillna("Missing")


def add_features(df_in):
    out = df_in.copy()

    # Same preprocessing logic as Notebook 02
    age_invalid_mask = out["person_age"] > AGE_MAX
    out["age_invalid"] = age_invalid_mask.astype(int)
    out.loc[age_invalid_mask, "person_age"] = np.nan

    out["cred_hist_inconsistent"] = (
        out["cb_person_cred_hist_length"]
        > (out["person_age"] - CREDIT_HISTORY_MIN_AGE)
    ).astype(int)

    out["emp_length_missing"] = (
        out["person_emp_length"].isna().astype(int)
    )

    out["int_rate_missing"] = (
        out["loan_int_rate"].isna().astype(int)
    )

    # Same feature engineering logic as Notebook 03
    out["age_group"] = cut_with_missing(
        out["person_age"], AGE_BINS, AGE_LABELS
    )
    out["employment_group"] = cut_with_missing(
        out["person_emp_length"], EMPLOYMENT_BINS, EMPLOYMENT_LABELS
    )
    out["interest_rate_group"] = cut_with_missing(
        out["loan_int_rate"], INTEREST_BINS, INTEREST_LABELS
    )
    out["credit_history_group"] = cut_with_missing(
        out["cb_person_cred_hist_length"], CREDIT_BINS, CREDIT_LABELS
    )

    out["financial_burden"] = (
        out["loan_percent_income"] * out["loan_int_rate"]
    )
    out["credit_hist_to_age"] = (
        out["cb_person_cred_hist_length"] / out["person_age"]
    )
    out["emp_length_to_age"] = (
        out["person_emp_length"] / out["person_age"]
    )

    out["loan_grade_ordinal"] = out["loan_grade"].map(
        {g: i + 1 for i, g in enumerate(GRADE_ORDER)}
    )

    out["prior_default_flag"] = (
        out["cb_person_default_on_file"] == "Y"
    ).astype(int)

    ratio_cols = ["credit_hist_to_age", "emp_length_to_age"]
    out[ratio_cols] = out[ratio_cols].replace(
        [np.inf, -np.inf], np.nan
    )

    return out
