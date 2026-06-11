"""
Data Quality Validation Framework
=====================================
Provides composable quality checks (missing values, duplicates, date
continuity, outliers) and a unified :func:`validate_dataset` entry
point that produces a structured :class:`QualityReport`.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ======================================================================
# Quality Report Container
# ======================================================================


@dataclass
class QualityReport:
    """Container for the results of all quality checks on a dataset.

    Attributes:
        dataset_name: Human-readable name for the dataset.
        total_rows: Total number of rows in the DataFrame.
        missing_values: Per-column count and fraction of missing values.
        duplicate_rows: Number of fully-duplicated rows.
        date_gaps: List of missing dates (as strings).
        outliers: Per-column outlier counts detected via the IQR method.
        passed: ``True`` if **no** critical issues were found.
        issues: Free-form list of issue descriptions.
    """

    dataset_name: str
    total_rows: int
    missing_values: dict[str, dict[str, Any]]
    duplicate_rows: int
    date_gaps: list[str]
    outliers: dict[str, int]
    passed: bool
    issues: list[str] = field(default_factory=list)


# ======================================================================
# Individual Checks
# ======================================================================


def check_missing_values(
    df: pd.DataFrame,
    threshold: float = 0.1,
) -> dict[str, dict[str, Any]]:
    """Check missing values per column and flag those above *threshold*.

    Args:
        df: DataFrame to inspect.
        threshold: Maximum acceptable fraction of missing values per
            column (0.0–1.0).

    Returns:
        A dict mapping column names to
        ``{"count": int, "fraction": float, "flagged": bool}``.
    """
    result: dict[str, dict[str, Any]] = {}
    n_rows = len(df)

    for col in df.columns:
        n_missing = int(df[col].isnull().sum())
        frac = n_missing / n_rows if n_rows else 0.0
        flagged = frac > threshold
        result[col] = {
            "count": n_missing,
            "fraction": round(frac, 4),
            "flagged": flagged,
        }
        if flagged:
            logger.warning(
                "Column '%s': %.1f%% missing (threshold=%.0f%%)",
                col,
                frac * 100,
                threshold * 100,
            )

    return result


def check_duplicates(
    df: pd.DataFrame,
    subset: list[str] | None = None,
) -> int:
    """Count and report duplicate rows.

    Args:
        df: DataFrame to inspect.
        subset: Optional list of column names to consider for
            duplicate detection.  ``None`` uses all columns.

    Returns:
        Number of duplicate rows.
    """
    n_dupes = int(df.duplicated(subset=subset).sum())

    if n_dupes > 0:
        logger.warning("Found %d duplicate rows (subset=%s).", n_dupes, subset)
    else:
        logger.info("No duplicate rows found.")

    return n_dupes


def check_date_continuity(
    df: pd.DataFrame,
    date_col: str = "date",
    freq: str = "D",
) -> list[str]:
    """Find gaps in the date index.

    Compares the actual dates present in the DataFrame against a
    complete date range at the given frequency.

    Args:
        df: DataFrame to inspect.
        date_col: Name of the date column (ignored if the index is
            already a ``DatetimeIndex``).
        freq: Expected frequency string, e.g. ``"D"`` for daily.

    Returns:
        A list of missing date strings (``YYYY-MM-DD``).
    """
    if isinstance(df.index, pd.DatetimeIndex):
        dates = df.index
    elif date_col in df.columns:
        dates = pd.to_datetime(df[date_col])
    else:
        logger.warning(
            "Cannot check date continuity — no DatetimeIndex or '%s' column.",
            date_col,
        )
        return []

    full_range = pd.date_range(start=dates.min(), end=dates.max(), freq=freq)
    missing = full_range.difference(dates)
    missing_strs = [d.strftime("%Y-%m-%d") for d in missing]

    if missing_strs:
        logger.warning(
            "%d date gaps detected (first 5: %s).",
            len(missing_strs),
            missing_strs[:5],
        )
    else:
        logger.info("Date continuity check passed — no gaps.")

    return missing_strs


def detect_outliers_iqr(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    multiplier: float = 1.5,
) -> dict[str, int]:
    """Detect outliers using the inter-quartile range (IQR) method.

    A value is considered an outlier if it falls below
    ``Q1 - multiplier * IQR`` or above ``Q3 + multiplier * IQR``.

    Args:
        df: DataFrame to inspect.
        columns: Numeric columns to check.  ``None`` auto-selects all
            numeric columns.
        multiplier: IQR multiplier (default 1.5).

    Returns:
        A dict mapping column names to the count of outliers detected.
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()

    outlier_counts: dict[str, int] = {}

    for col in columns:
        if col not in df.columns:
            continue

        series = df[col].dropna()
        if series.empty:
            outlier_counts[col] = 0
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr

        n_outliers = int(((series < lower) | (series > upper)).sum())
        outlier_counts[col] = n_outliers

        if n_outliers > 0:
            logger.info(
                "Column '%s': %d outliers (IQR bounds [%.4f, %.4f]).",
                col,
                n_outliers,
                lower,
                upper,
            )

    return outlier_counts


# ======================================================================
# Unified Validation
# ======================================================================


def validate_dataset(
    df: pd.DataFrame,
    dataset_name: str,
    date_col: str = "date",
    missing_threshold: float = 0.1,
    iqr_multiplier: float = 1.5,
) -> QualityReport:
    """Run all quality checks and produce a :class:`QualityReport`.

    Args:
        df: The DataFrame to validate.
        dataset_name: Human-readable name (used in logs and the report).
        date_col: Name of the date column.
        missing_threshold: Maximum acceptable fraction of missing values.
        iqr_multiplier: IQR multiplier for outlier detection.

    Returns:
        A populated :class:`QualityReport`.
    """
    logger.info("=" * 50)
    logger.info("Validating dataset: %s (%d rows)", dataset_name, len(df))
    logger.info("=" * 50)

    issues: list[str] = []

    # 1. Missing values
    missing = check_missing_values(df, threshold=missing_threshold)
    flagged_cols = [c for c, v in missing.items() if v["flagged"]]
    if flagged_cols:
        issues.append(
            f"High missing-value fraction in columns: {flagged_cols}"
        )

    # 2. Duplicates
    n_dupes = check_duplicates(df)
    if n_dupes > 0:
        issues.append(f"{n_dupes} duplicate rows detected.")

    # 3. Date continuity
    gaps = check_date_continuity(df, date_col=date_col)
    if gaps:
        issues.append(f"{len(gaps)} date gaps detected.")

    # 4. Outliers
    outliers = detect_outliers_iqr(df, multiplier=iqr_multiplier)
    outlier_cols = {c: n for c, n in outliers.items() if n > 0}
    if outlier_cols:
        issues.append(f"Outliers detected in columns: {outlier_cols}")

    passed = len(issues) == 0

    report = QualityReport(
        dataset_name=dataset_name,
        total_rows=len(df),
        missing_values=missing,
        duplicate_rows=n_dupes,
        date_gaps=gaps,
        outliers=outliers,
        passed=passed,
        issues=issues,
    )

    if passed:
        logger.info("✓ Dataset '%s' PASSED all quality checks.", dataset_name)
    else:
        logger.warning(
            "⚠ Dataset '%s' has %d issue(s): %s",
            dataset_name,
            len(issues),
            issues,
        )

    return report
