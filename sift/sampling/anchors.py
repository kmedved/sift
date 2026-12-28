import numpy as np
import pandas as pd
from typing import List, Optional, Union

from sift.sampling.smart import SmartSamplerConfig


def no_anchors(df: pd.DataFrame, group_col: str, time_col: str) -> np.ndarray:
    """No anchor points."""
    return np.zeros(len(df), dtype=bool)


def first_per_group(df: pd.DataFrame, group_col: str, time_col: str) -> np.ndarray:
    """Anchor the first observation per group (by time if available)."""
    if group_col is None:
        return np.zeros(len(df), dtype=bool)

    if time_col and time_col in df.columns:
        df_sorted = df.sort_values([group_col, time_col], kind="mergesort")
        mask = ~df_sorted.duplicated(subset=[group_col], keep='first')
        return mask.reindex(df.index).values
    else:
        return (~df.duplicated(subset=[group_col], keep='first')).values


def first_and_last_per_group(df: pd.DataFrame, group_col: str, time_col: str) -> np.ndarray:
    """Anchor first and last observation per group (by time if available)."""
    if group_col is None:
        return np.zeros(len(df), dtype=bool)

    if time_col and time_col in df.columns:
        df_sorted = df.sort_values([group_col, time_col], kind="mergesort")
        first = ~df_sorted.duplicated(subset=[group_col], keep='first')
        last = ~df_sorted.duplicated(subset=[group_col], keep='last')
        mask = first | last
        return mask.reindex(df.index).values
    else:
        first = ~df.duplicated(subset=[group_col], keep='first')
        last = ~df.duplicated(subset=[group_col], keep='last')
        return (first | last).values


def periodic_anchors(period_cols: Union[str, List[str]], keep_first: bool = True):
    """
    Factory for anchoring first observation per (group, period).

    Parameters
    ----------
    period_cols : str or list of str
        Column(s) defining the period. Can be a single column like 'month'
        or multiple columns like ['month', 'year'].
    keep_first : bool
        If True, keep first observation per period. If False, keep last.

    Examples
    --------
    periodic_anchors('month')  # First row per group per month
    periodic_anchors(['season', 'month'])  # First row per group per season-month
    """
    # Normalize to list
    if isinstance(period_cols, str):
        period_cols = [period_cols]

    def anchor_fn(df: pd.DataFrame, group_col: str, time_col: str) -> np.ndarray:
        if group_col is None:
            return np.zeros(len(df), dtype=bool)

        # Check all period columns exist
        missing = [c for c in period_cols if c not in df.columns]
        if missing:
            return np.zeros(len(df), dtype=bool)

        subset = [group_col] + period_cols
        if time_col and time_col in df.columns:
            sort_cols = subset + [time_col]
            df_sorted = df.sort_values(sort_cols, kind="mergesort")
            mask = ~df_sorted.duplicated(subset=subset, keep='first' if keep_first else 'last')
            return mask.reindex(df.index).values

        return (~df.duplicated(subset=subset, keep='first' if keep_first else 'last')).values

    return anchor_fn


def quantile_anchors(
    value_col: str,
    quantile: float = 0.95,
    per_group: bool = True,
    subgroup_cols: Optional[List[str]] = None
):
    """
    Factory for anchoring rows above a quantile threshold.

    Parameters
    ----------
    value_col : str
        Column containing values to compute quantile on.
    quantile : float
        Quantile threshold (0-1). Rows at or above this quantile are anchored.
    per_group : bool
        If True, compute quantile within each group. If False, global quantile.
    subgroup_cols : list of str, optional
        Additional columns to group by when computing quantiles.
        E.g., ['season'] computes quantile per (group, season).

    Examples
    --------
    quantile_anchors('usage', 0.95)  # Top 5% usage per group
    quantile_anchors('poss_pct', 0.90, subgroup_cols=['season'])  # Top 10% per group-season
    """
    def anchor_fn(df: pd.DataFrame, group_col: str, time_col: str) -> np.ndarray:
        if value_col not in df.columns:
            return np.zeros(len(df), dtype=bool)

        if per_group and group_col:
            # Build groupby columns
            groupby_cols = [group_col]
            if subgroup_cols:
                # Filter to columns that exist
                valid_subgroups = [c for c in subgroup_cols if c in df.columns]
                groupby_cols.extend(valid_subgroups)

            threshold = df.groupby(groupby_cols)[value_col].transform(
                "quantile", quantile
            )
        else:
            threshold = df[value_col].quantile(quantile)

        return (df[value_col] >= threshold).values

    return anchor_fn




def event_window_anchors(event_col: str, window: int = 3):
    """
    Factory for anchoring rows within a window of an event.

    Example: event_window_anchors('team_change', 3) anchors ±3 rows around changes.
    """
    def anchor_fn(df: pd.DataFrame, group_col: str, time_col: str) -> np.ndarray:
        if event_col not in df.columns:
            return np.zeros(len(df), dtype=bool)

        mask = np.zeros(len(df), dtype=bool)

        if group_col is None:
            event_idx = np.where(df[event_col].values == 1)[0]
            for idx in event_idx:
                lo = max(0, idx - window)
                hi = min(len(df), idx + window + 1)
                mask[lo:hi] = True
        else:
            groups = list(df.groupby(group_col, sort=False).indices.values())
            if not groups:
                return mask

            if time_col and time_col in df.columns:
                # Keep the original per-group argsort tie order.
                times = df[time_col].values
                groups = [idx[np.argsort(times[idx])] for idx in groups]

            positions = np.concatenate(groups)
            events = np.flatnonzero(df[event_col].values[positions] == 1)
            if not events.size:
                return mask

            # Clip each interval to its group before accumulating coverage.
            ends = np.cumsum([len(idx) for idx in groups])
            starts = np.r_[0, ends[:-1]]
            group = np.searchsorted(ends, events, side="right")
            lo = np.maximum(starts[group], events - window)
            hi = np.minimum(ends[group], events + window + 1)
            if window < 0:
                # Preserve Python slice semantics for negative local stops.
                hi = np.where(hi < starts[group], hi + ends[group] - starts[group], hi)
                lo = np.minimum(lo, ends[group])
                hi = np.maximum(lo, hi)

            delta = np.zeros(len(positions) + 1, dtype=np.intp)
            np.add.at(delta, lo, 1)
            np.add.at(delta, hi, -1)
            mask[positions] = np.cumsum(delta[:-1]) > 0

        return mask

    return anchor_fn


def combine_anchors(*anchor_fns):
    """Combine multiple anchor functions with OR logic."""
    def combined(df: pd.DataFrame, group_col: str, time_col: str) -> np.ndarray:
        mask = np.zeros(len(df), dtype=bool)
        for fn in anchor_fns:
            mask |= fn(df, group_col, time_col)
        return mask
    return combined


# =============================================================================
# Presets
# =============================================================================


def panel_config(
    group_col: str,
    time_col: Optional[str] = None,
    size: float | int = 0.2,
    strata_col: Optional[str] = None,
) -> SmartSamplerConfig:
    """Preset for a chronological draw from panel (entity-over-time) data.

    Builds a ``sift.SmartSamplerConfig`` with ``method="chronological"``:
    every row has the same probability, each entity in ``group_col`` (inside
    each stratum in ``strata_col``, such as a season) gets its proportional
    share rounded up or down, and the draw is spread along each entity's
    timeline in ``time_col``.  If an ``anchor_fn`` is added, its rows are
    kept outside these quotas and the weights are no longer all 1.  For a
    residual draw along the same timelines, change the method:
    ``dataclasses.replace(config, method="residual")``.

    Parameters
    ----------
    group_col : str
        Column naming the entity each row belongs to.
    time_col : str, optional
        Column ordering rows inside an entity; input order when omitted.
    size : float or int, default=0.2
        Rows to keep: a fraction in ``(0, 1]`` or a row count.
    strata_col : str, optional
        Outer level whose shares are allocated first, such as a season.

    Returns
    -------
    SmartSamplerConfig
        A config with ``method="chronological"``, ``size``, ``group_col``,
        ``time_col`` and ``strata_col`` set and every other field at its
        default. Add ``anchor_fn=first_per_group`` (or any anchor rule) to
        guarantee that each entity keeps at least one row.

    See Also
    --------
    sift.smart_sample : Consumer of this config.
    sift.sample_rows : Array-level sampler.

    Examples
    --------
    >>> from sift import panel_config
    >>> config = panel_config("entity_id", "date", size=0.25, strata_col="season")
    >>> config.method, config.size, config.group_col, config.time_col, config.strata_col
    ('chronological', 0.25, 'entity_id', 'date', 'season')
    """
    return SmartSamplerConfig(
        size=size, method="chronological", group_col=group_col, time_col=time_col,
        strata_col=strata_col,
    )
