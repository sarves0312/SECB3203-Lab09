"""Weeks 9-10 - cleaning, validating, merging and summarising expression tables (pandas 3)."""

from __future__ import annotations

import pandas as pd

VALID_CONDITIONS = frozenset({"treated", "control"})


def _gene_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if str(c).startswith("gene_")]


def _normalise_sample_ids(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper()


def _normalise_conditions(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower()


def load_expression(path) -> pd.DataFrame:
    """Read an expression CSV. The file on disk is never modified."""
    return pd.read_csv(path)


def validate_table(df: pd.DataFrame) -> list[str]:
    """Return human-readable problems; an empty list means the table is clean."""
    problems: list[str] = []

    missing_cols = [col for col in ("sample", "condition") if col not in df.columns]
    if missing_cols:
        for col in missing_cols:
            problems.append(f"missing column: {col}")
        return problems

    norm_samples = _normalise_sample_ids(df["sample"])
    counts = norm_samples.value_counts()
    dup_ids = sorted(counts[counts > 1].index.tolist())
    if dup_ids:
        problems.append(f"duplicate sample ids: {', '.join(dup_ids)}")

    for gene in _gene_columns(df):
        numeric = pd.to_numeric(df[gene], errors="coerce")
        neg_count = int((numeric < 0).sum())
        na_count = int(numeric.isna().sum())
        if neg_count > 0:
            problems.append(f"{gene}: {neg_count} negative values")
        if na_count > 0:
            problems.append(f"{gene}: {na_count} missing values")

    raw_cond = df["condition"].astype(str)
    norm_cond = _normalise_conditions(df["condition"])
    needs_norm_count = int((raw_cond != norm_cond).sum())
    if needs_norm_count > 0:
        problems.append(f"condition: {needs_norm_count} labels need normalising")

    unknown_labels = sorted(
        {val for val in norm_cond.dropna().unique() if val not in VALID_CONDITIONS}
    )
    if unknown_labels:
        problems.append(f"condition: unknown labels {unknown_labels}")

    return problems


def clean_expression(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return (cleaned copy, log). The input is never modified.

    Order matters: normalise ids and labels, convert numbers, resolve
    duplicates (keep the most complete row, first on a tie), drop impossible
    rows (negative expression, unknown condition), then fill remaining gaps
    with the column median.
    """
    orig_cols = list(df.columns)
    work = df.copy()
    rows_in = len(work)

    gene_cols = _gene_columns(work)

    # 1. Normalise sample IDs and condition labels
    work["sample"] = _normalise_sample_ids(work["sample"])
    work["condition"] = _normalise_conditions(work["condition"])

    # 2. Convert gene columns to numeric
    for col in gene_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    # 3. Resolve duplicates: keep row with fewest missing genes (first on a tie)
    if gene_cols:
        na_counts = work[gene_cols].isna().sum(axis=1)
    else:
        na_counts = pd.Series(0, index=work.index)

    work = work.assign(_na_count=na_counts, _orig_order=range(len(work)))
    work = work.sort_values(
        by=["_na_count", "_orig_order"],
        ascending=[True, True],
        kind="mergesort",
    )
    before_dedup = len(work)
    work = work.drop_duplicates(subset=["sample"], keep="first")
    duplicates_removed = before_dedup - len(work)

    # Restore original relative order of kept rows
    work = work.sort_values(by="_orig_order", ascending=True, kind="mergesort")
    work = work.drop(columns=["_na_count", "_orig_order"])

    # 4. Drop rows with negative gene values or invalid condition
    valid_cond_mask = work["condition"].isin(VALID_CONDITIONS)
    if gene_cols:
        non_neg_mask = (work[gene_cols].ge(0) | work[gene_cols].isna()).all(axis=1)
        keep_mask = valid_cond_mask & non_neg_mask
    else:
        keep_mask = valid_cond_mask

    before_filter = len(work)
    work = work.loc[keep_mask].copy()
    invalid_removed = before_filter - len(work)

    # 5. Fill remaining missing gene values with column median of remaining rows
    missing_filled = 0
    for col in gene_cols:
        na_mask = work[col].isna()
        count_na = int(na_mask.sum())
        if count_na > 0:
            median_val = work[col].median()
            if pd.notna(median_val):
                work.loc[na_mask, col] = median_val
                missing_filled += count_na

    work = work[orig_cols].reset_index(drop=True)

    log = {
        "rows_in": int(rows_in),
        "rows_out": len(work),
        "duplicates_removed": int(duplicates_removed),
        "invalid_removed": int(invalid_removed),
        "missing_filled": int(missing_filled),
    }
    return work, log


def merge_metadata(expr: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Attach metadata to expression rows (one row per sample on both sides).

    Raises:
        ValueError: if an expression sample has no metadata row.
    """
    expr_copy = expr.copy()
    meta_copy = meta.copy()

    missing = sorted(set(expr_copy["sample"]) - set(meta_copy["sample"]))
    if missing:
        raise ValueError(f"Missing metadata for samples: {', '.join(map(str, missing))}")

    return expr_copy.merge(
        meta_copy,
        on="sample",
        how="left",
        validate="one_to_one",
    )


def group_summary(df: pd.DataFrame, by: str, cols: list[str]) -> pd.DataFrame:
    """Mean, standard deviation and count of each column per group."""
    grouped = df.groupby(by, observed=False)[cols].agg(["mean", "std", "count"])
    grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]
    return grouped.reset_index()


def to_long(df: pd.DataFrame, id_cols: list[str], value_name: str = "expression") -> pd.DataFrame:
    """Wide gene columns to a long table with columns gene and value_name."""
    gene_cols = _gene_columns(df)
    return df.melt(
        id_vars=list(id_cols),
        value_vars=gene_cols,
        var_name="gene",
        value_name=value_name,
    )