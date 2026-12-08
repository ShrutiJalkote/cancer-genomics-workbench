"""Cohort validation, synthetic data and reproducible statistics."""

import csv
from io import StringIO
import re

import numpy as np
import pandas as pd
from scipy.stats import chi2, fisher_exact

MODALITIES = {
    "rna": "RNA expression", "cna": "Copy number", "meth": "DNA methylation",
    "mirna": "microRNA", "protein": "Protein", "phospho": "Phosphoprotein",
    "mut": "Mutation",
}
SURVIVAL = ["survival_months", "event"]


def feature_columns(frame):
    return [column for column in frame if column.partition("_")[0] in MODALITIES
            and "_" in column]


def csv_frame(content):
    if len(content) > 20 * 1024 * 1024:
        raise ValueError("Choose a CSV under 20 MiB.")
    try:
        reader = csv.reader(StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
        header = [column.strip() for column in next(reader)]
        if "" in header or len(set(header)) != len(header):
            raise ValueError("Column names must be unique and nonempty.")
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"CSV line {reader.line_num} has the wrong number of fields.")
            rows.append(row)
    except (UnicodeError, csv.Error, StopIteration) as error:
        raise ValueError("Use a nonempty UTF-8 CSV with a header.") from error

    if not rows:
        raise ValueError("The CSV contains no samples.")
    return pd.DataFrame(rows, columns=header)


def infer_types(frame):
    """Convert columns that are entirely numeric while preserving categorical text."""
    result = frame.copy()
    for column in result.columns:
        values = result[column].astype(str).str.strip()
        missing = values.str.lower().isin({"", "na", "nan", "n/a"})
        numeric = pd.to_numeric(values.mask(missing), errors="coerce")
        if numeric.notna().sum() == values[~missing].size:
            result[column] = numeric
    return result


def read_any_csv(content):
    """Read a headed or headerless CSV for generic research classification."""
    if len(content) > 20 * 1024 * 1024:
        raise ValueError("Choose a CSV under 20 MiB.")
    try:
        text = content.decode("utf-8-sig")
        frame = pd.read_csv(StringIO(text))
        names = [str(column).strip() for column in frame.columns]
        headerless = all(not name or name.lower().startswith("unnamed")
                         or re.fullmatch(r"[-+]?\d+(?:\.\d+)?", name) for name in names)
        if headerless:
            frame = pd.read_csv(StringIO(text), header=None)
            frame.columns = [f"column_{index + 1}" for index in range(frame.shape[1])]
        if frame.empty or frame.shape[1] == 0:
            raise ValueError("The CSV contains no data columns.")
        if frame.columns.duplicated().any():
            raise ValueError("Column names must be unique.")
        return infer_types(frame)
    except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError("Use a readable UTF-8 CSV file.") from error


def read_cohort(content, *, labeled=True, required_features=()):
    """Read one row per sample, retaining original string identifiers."""
    frame = csv_frame(content)
    required = {"sample_id", *required_features}
    if labeled:
        required.add("cancer_type")
    if missing := required.difference(frame.columns):
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    validate_identifiers(frame, labeled=labeled)
    if labeled and any(column in frame for column in SURVIVAL) and not all(
        column in frame for column in SURVIVAL
    ):
        raise ValueError("Include both survival_months and event to enable survival analysis.")

    features = feature_columns(frame) if labeled else list(required_features)
    columns = features + [column for column in SURVIVAL if labeled and column in frame]
    numeric = numeric_columns(frame, columns)
    return pd.concat([frame.drop(columns=columns), numeric], axis=1)


def validate_identifiers(frame, *, labeled):
    identifiers = ("sample_id", "cancer_type") if labeled else ("sample_id",)
    for column in identifiers:
        if column not in frame:
            raise ValueError(f"Missing column: {column}.")
        frame[column] = frame[column].str.strip()
        if frame[column].eq("").any():
            raise ValueError(f"{column} cannot be empty.")
    if frame.sample_id.duplicated().any():
        raise ValueError("sample_id must be unique.")


def numeric_columns(frame, columns):
    numeric = {}
    for column in columns:
        if column.endswith("_"):
            raise ValueError(f"Provide a feature name after the underscore in {column}.")
        strings = frame[column].str.strip()
        strings = strings.mask(strings.str.lower().isin({"", "na", "nan", "n/a"}))
        values = pd.to_numeric(strings, errors="coerce")
        if (strings.notna() & values.isna()).any() or np.isinf(values).any():
            raise ValueError(f"{column} must contain finite numbers or missing values.")
        if column == "event" or column.startswith("mut_"):
            if not values.dropna().isin([0, 1]).all():
                raise ValueError(f"{column} accepts only 0, 1, or a missing value.")
        if column == "survival_months" and values.lt(0).any():
            raise ValueError("survival_months must be nonnegative.")
        numeric[column] = values.astype(float)
    return pd.DataFrame(numeric, index=frame.index)


def demo_cohort(size=360, seed=2026):
    """Generate fictional measurements with injected class structure and missingness."""
    rng = np.random.default_rng(seed)
    labels = rng.permutation(np.resize(["BRCA", "COAD", "LUAD"], size))
    genes = ["ERBB2", "ESR1", "APC", "KRAS", "EGFR", "NKX2-1",
             "TP53", "PIK3CA", "PTEN", "BRAF", "RB1", "BRCA1"]
    groups = {label: index for index, label in enumerate(["BRCA", "COAD", "LUAD"])}
    code = np.array([groups[label] for label in labels])
    rates = np.array([[0.26, 0.10, 0.11], [0.62, 0.34, 0.09], [0.37, 0.28, 0.42]])
    mutations = rng.binomial(1, rates[code])
    event_time = rng.exponential(scale=np.array([67, 53, 46])[code] / (1 + 0.4 * mutations[:, 0]))
    censor_time = rng.uniform(8, 100, size)
    data = {
        "sample_id": [f"DEMO-{i:04d}" for i in range(1, size + 1)],
        "cancer_type": labels,
        "survival_months": np.minimum(event_time, censor_time).round(2),
        "event": (event_time <= censor_time).astype(int),
    }
    for prefix, mean, noise, shift in [("rna", 5, 1, 1.55), ("cna", 0, 0.45, 0.40),
                                       ("meth", 0.5, 0.16, -0.13)]:
        for i, gene in enumerate(genes):
            values = rng.normal(mean, noise, size)
            if i < 6:
                values += shift * (code == i // 2)
            if prefix == "meth":
                values = np.clip(values, 0, 1)
            values[rng.random(size) < 0.035] = np.nan
            data[f"{prefix}_{gene}"] = values.round(4)
    for i, gene in enumerate(["TP53", "KRAS", "EGFR"]):
        data[f"mut_{gene}"] = mutations[:, i]
    return pd.DataFrame(data)


def survival_data(frame):
    if not set(SURVIVAL).issubset(frame.columns):
        raise ValueError("Add survival_months and event columns for survival analysis.")
    data = frame.dropna(subset=SURVIVAL)
    if data.empty:
        raise ValueError("No samples have both follow-up time and event status.")
    return data


def kaplan_meier(frame):
    data = survival_data(frame)
    counts = data.groupby("survival_months", sort=True).event.agg(["count", "sum"])
    risk = counts["count"][::-1].cumsum()[::-1]
    event = counts["sum"]
    estimate = (1 - event / risk).cumprod()
    points = pd.DataFrame({
        "Months": counts.index.to_numpy(), "Survival": estimate.to_numpy(),
        "At risk": risk.to_numpy(), "Events": event.astype(int).to_numpy(),
        "Censored": (counts["count"] - event).astype(int).to_numpy(),
    })
    return pd.concat([pd.DataFrame([{
        "Months": 0.0, "Survival": 1.0, "At risk": len(data), "Events": 0, "Censored": 0,
    }]), points], ignore_index=True)


def log_rank(first, second):
    """Two-sided, unadjusted log-rank test with tied failures handled together."""
    groups = [survival_data(group) for group in (first, second)]
    timed = [group.groupby("survival_months").event.agg(["count", "sum"]) for group in groups]
    times = timed[0].index.union(timed[1].index)
    a, b = (group.reindex(times, fill_value=0) for group in timed)
    n_a = a["count"][::-1].cumsum()[::-1].to_numpy(float)
    n_b = b["count"][::-1].cumsum()[::-1].to_numpy(float)
    total = n_a + n_b
    failures = (a["sum"] + b["sum"]).to_numpy(float)
    expected = np.sum(failures * n_a / total)
    mask = total > 1
    n = total[mask]
    d = failures[mask]
    variance = np.sum(n_a[mask] * n_b[mask] * d * (n - d) / (n**2 * (n - 1)))
    if variance <= 0:
        raise ValueError("There are too few informative events for a log-rank comparison.")
    return float(chi2.sf((a["sum"].sum() - expected) ** 2 / variance, df=1))


def mutation_association(frame, feature, first, second):
    if feature not in frame or not feature.startswith("mut_") or first == second:
        raise ValueError("Choose one mutation feature and two distinct cohort labels.")
    counts = []
    for label in (first, second):
        observed = frame.loc[frame.cancer_type.eq(label), feature].dropna()
        if observed.empty:
            raise ValueError(f"{label} has no observed values for {feature}.")
        altered = int(observed.sum())
        counts.append([altered, len(observed) - altered])
    table = pd.DataFrame(counts, index=[first, second], columns=["Altered", "Unaltered"])
    odds, p_value = fisher_exact(table.to_numpy(), alternative="two-sided")
    return table, float(odds), float(p_value)


def find_label(label, frame):
    label = label.strip()
    names = frame.cancer_type.unique()
    if label in names:
        return label
    matches = [name for name in names if name.casefold() == label.casefold()]
    if len(matches) != 1:
        raise ValueError("Use an exact cancer-type label from the active cohort.")
    return matches[0]


def cohort_question(question, frame):
    """Map supported plain-English cohort requests to fixed operations."""
    if re.fullmatch(r"(?:count samples by cancer type|show cohort counts)[?.]?",
                    question, re.IGNORECASE):
        return "Samples by cancer type", frame.cancer_type.value_counts().rename("Samples")
    count = re.fullmatch(
        r"(?:how many (?:samples|tumou?rs)(?: are(?: there)?)?|count(?: the)? samples)"
        r"(?: (?:in|for) (?P<label>.+?))?[?.]?", question, re.IGNORECASE,
    )
    if count:
        if count["label"]:
            label = find_label(count["label"], frame)
            return f"{label}: {int(frame.cancer_type.eq(label).sum())} samples.", None
        return f"{len(frame):,} samples across {frame.cancer_type.nunique()} cancer types.", None
    survival = re.fullmatch(r"compare survival (?:in|for) (.+?) vs\.? (.+?)[?.]?",
                            question, re.IGNORECASE)
    mutation = re.fullmatch(r"compare (mut_\w+) (?:in|for) (.+?) vs\.? (.+?)[?.]?",
                            question, re.IGNORECASE)
    if survival:
        first, second = (find_label(label, frame) for label in survival.groups())
        if first == second:
            raise ValueError("Choose two distinct cancer types.")
        groups = [frame.loc[frame.cancer_type.eq(label)] for label in (first, second)]
        value = log_rank(*groups)
        return f"{first} vs. {second}: unadjusted log-rank p = {value:.4g}.", None
    if mutation:
        feature = next((name for name in frame if name.casefold() == mutation[1].casefold()), "")
        first, second = (find_label(label, frame) for label in mutation.groups()[1:])
        table, odds, p_value = mutation_association(frame, feature, first, second)
        return f"{feature}: odds ratio = {odds:.4g}, Fisher’s exact p = {p_value:.4g}.", table
    return None


def tabular_question(question, frame, label="Uploaded CSV"):
    """Answer deterministic questions about any active tabular dataset."""
    normalized = question.casefold().strip().rstrip("?.")
    if re.search(r"\b(how many|count).*(row|sample|record)", normalized):
        return f"{label} contains {len(frame):,} rows.", None
    if re.search(r"\b(how many|number of).*(column|feature)", normalized):
        return f"{label} contains {len(frame.columns):,} columns: {', '.join(map(str, frame.columns))}.", None
    if "missing" in normalized or "null" in normalized or "empty" in normalized:
        missing = frame.isna().sum().rename("Missing values")
        missing = missing[missing > 0].sort_values(ascending=False)
        if missing.empty:
            return "No missing values were detected in the active CSV.", None
        return "Missing values by column", missing.to_frame()
    match = re.search(r"(?:distribution|counts?|classes?).*(?:of|for)\s+([\w ()%.-]+)", normalized)
    if match:
        candidate = next((column for column in frame.columns
                          if str(column).casefold() == match.group(1).strip().casefold()), None)
        if candidate is not None:
            counts = frame[candidate].value_counts(dropna=False).rename("Rows")
            return f"Value distribution for {candidate}", counts.to_frame()
    return None
