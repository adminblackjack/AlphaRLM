"""Qlib factor validity and grouped-return rewards for verl."""

import logging
import re
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd
import qlib
from qlib.data import D
from qlib.data.data import ExpressionD
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.loader import QlibDataLoader
from qlib.data.dataset.processor import Fillna, RobustZScoreNorm


LABEL = "Ref($close,-2)/Ref($close,-1)-1"
# Qlib's configured provider and expression caches are process-global.
_LOCK = Lock()


def extract_field(text):
    """Take the final assignment, including the quoted Python blocks used in training."""
    matches = re.findall(r"(?m)^[ \t]*field[ \t]*=[ \t]*([^\r\n]*)", text)
    if not matches:
        return ""
    field = matches[-1].strip()
    if len(field) >= 2 and field[0] in ('"', "'") and field[-1] == field[0]:
        return field[1:-1].strip()
    return field


@lru_cache(maxsize=1)
def _init_market(provider_uri):
    root = Path(provider_uri).resolve()
    for name in ("calendars/day.txt", "instruments/all.txt", "features"):
        if not (root / name).exists():
            raise FileNotFoundError(root / name)
    qlib.init(provider_uri=str(root), kernels=1, logging_level=logging.WARNING)
    dates = D.calendar(freq="day")
    if len(dates) < 504:
        raise ValueError("Supply at least 504 training sessions")
    instruments = D.list_instruments(D.instruments("all"), as_list=False)
    for symbol, spans in instruments.items():
        if any(start <= dates[0] and end >= dates[503] for start, end in spans):
            # Reserve the last two closes for the forward return label.
            return symbol, dates[252], dates[-3]
    raise ValueError("Need one instrument covering the first 504 sessions for validation")


def passes_fcv(expr, symbol):
    """Check historical values after adding a trading day, week, month and year."""
    if expr.get_extended_window_size()[1] > 0:
        return False
    history = expr.load(symbol, 0, 251, "day")
    if len(history) != 252 or not np.isfinite(history.iloc[-1]):
        return False
    for extension in (1, 5, 21, 252):
        longer = expr.load(symbol, 0, 251 + extension, "day")
        prefix = longer.iloc[:len(history)]
        # Rolling skewness and kurtosis can change at floating-point precision.
        if not prefix.index.equals(history.index) or not np.allclose(
            prefix, history, rtol=0, atol=1e-9, equal_nan=True
        ):
            return False
    return True


def factor_frame(expr, start, end):
    loader = QlibDataLoader(config={
        "feature": ([str(expr)], ["alpha0"]),
        "label": ([LABEL], ["LABEL0"]),
    })
    handler = DataHandlerLP(
        instruments="all", start_time=start, end_time=end, data_loader=loader,
        infer_processors=[
            RobustZScoreNorm(start, end, fields_group="feature", clip_outlier=True),
            Fillna(fields_group="feature"),
        ],
    )
    return handler.fetch(data_key=DataHandlerLP.DK_I, col_set=["feature", "label"]).fillna(0)


def tmb(frame, groups=100):
    """Rank daily and pool individual returns across dates for each group."""
    ranks = frame[("feature", "alpha0")].groupby(level="datetime").rank(ascending=False)
    group = ranks.groupby(level="datetime").transform(
        lambda x: pd.qcut(x, groups, labels=False, duplicates="drop")
    )
    means = frame[("label", "LABEL0")].groupby(group).mean()
    if len(means) < 2:
        return 0.0
    spread = float(means.max() - means.min())
    return 100.0 * spread if np.isfinite(spread) else 0.0


def compute_score(data_source=None, solution_str=None, ground_truth=None, extra_info=None,
                  provider_uri=None, **kwargs):
    """Return FCV and raw TMB. The DAPO manager applies the length penalty."""
    if not provider_uri:
        raise ValueError("Pass a training-only Qlib directory as provider_uri")
    valid, spread = 0.0, 0.0
    with _LOCK, np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        symbol, start, end = _init_market(provider_uri)
        try:
            expr = ExpressionD.get_expression_instance(extract_field(solution_str or ""))
            if passes_fcv(expr, symbol):
                valid = 1.0
                spread = tmb(factor_frame(expr, start, end))
        except (SyntaxError, NameError, ValueError, TypeError, AttributeError, LookupError,
                RecursionError, ArithmeticError, AssertionError) as exc:
            logging.debug("Factor rejected by Qlib: %s", exc)
    return {"score": valid + 4.0 * spread, "fcv_reward": valid, "tmb_reward": spread}
