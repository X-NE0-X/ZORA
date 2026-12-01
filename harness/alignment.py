"""Optional deterministic annotations for admitted hypotheses.

D2 warns when an input field is unexplained by the hypothesis.
D3 warns when the declared sign contradicts causal in-sample rank IC.
Neither certifies an economic cause or changes mathematical admission.
The compiler owns the mandatory construction and dimensional checks."""
from __future__ import annotations

import ast
import re

import numpy as np
import pandas as pd

from .factor.evaluate import evaluate
from .factor.operators import FIELDS as _PANEL_FIELDS


# --- D1: single-monomial structure (hard) ----------------------------------


def _fields_in(node: ast.AST) -> frozenset[str]:
    """The input fields referenced anywhere in ``node``'s subtree."""
    return frozenset(
        n.id for n in ast.walk(node)
        if isinstance(n, ast.Name) and n.id in _PANEL_FIELDS
    )


# --- D2: field <-> story mention (warn) -------------------------------------
# For each input field, the word STEMS that count as "mentioning" it. Matching is
# generous (prefix at a word boundary, so "move" matches "moves"/"movement") and
# the check is a non-fatal warning, so a missed mention is a soft miss, not an
# error --- the aim is only to catch a story that never once alludes to a field
# the maths depends on. Overlap between close/returns stems is intentional.
_FIELD_STEMS: dict[str, tuple[str, ...]] = {
    "open":    ("open",),
    "high":    ("high", "range", "intraday"),
    "low":     ("low", "range", "intraday"),
    "close":   ("clos", "price", "level", "move", "gain", "loss", "rally",
                "drop", "momentum", "trend", "winner", "loser"),
    "volume":  ("volume", "liquid", "turnover", "traded", "trade", "flow",
                "particip", "activ", "interest"),
    # (high+low+close)/3 --- an unweighted intraday average. Deliberately NO
    # volume vocabulary: this field has no volume term in it.
    "typical_price": ("typical price", "hlc", "midpoint", "mid-price",
                      "intraday average", "bar average", "fair value"),
    "vwap":    ("vwap", "volume-weight", "volume weight", "average price",
                "execution price"),
    "returns": ("return", "rever", "moment", "drift", "trend", "perform",
                "gain", "loss", "move", "winner", "loser", "volatil"),
}

# Phrases that claim the field carries a VOLUME term. Legitimate for a real
# source VWAP; a lie about the (high+low+close)/3 proxy, which is what the harness
# substitutes whenever the data source ships no VWAP of its own (see
# harness.data._panel_from_ohlcv). Kept narrow --- explicit volume-weighting or
# execution-benchmark claims only --- so an ordinary price story is not nagged.
_VOLUME_WEIGHT_CLAIMS: tuple[str, ...] = (
    "volume-weight", "volume weight", "weighted by volume", "volume weighted",
    "turnover-weight", "turnover weight", "dollar volume", "traded value",
    "execution price", "execution benchmark", "institutional flow",
)


def _mentions(stem: str, text: str) -> bool:
    if " " in stem or "-" in stem:            # multi-word phrase: plain substring
        return stem in text
    return re.search(r"\b" + re.escape(stem), text) is not None


def check_field_mentions(formula: str, rationale: str, mechanism: str,
                         panel=None) -> list[str]:
    """Warn for each formula field the rationale/mechanism never mentions.

    ``panel`` (optional) makes the ``vwap`` vocabulary honest. The panel's ``vwap``
    is a genuine volume-weighted price only when the data source supplied one
    (``panel.vwap_source == 'source'``); otherwise it is the (high+low+close)/3
    typical-price proxy, and a rationale that sells it as volume-weighted
    execution or institutional flow is describing an input that does not exist.
    That earns its own warning instead of being waved through by a stem match.
    """
    text = f"{rationale} {mechanism}".lower()
    proxy_vwap = getattr(panel, "vwap_source", "hlc3") != "source"
    out: list[str] = []
    field_names = (_fields_in(ast.parse(getattr(formula, "formula", formula), mode="eval").body))
    for fld in sorted(field_names):
        stems = _FIELD_STEMS.get(fld, (fld,))
        if fld == "vwap" and proxy_vwap:
            # the field is really typical price here, so judge the story against
            # typical-price vocabulary, not volume-weighted vocabulary
            stems = _FIELD_STEMS["typical_price"] + ("vwap",)
        if not any(_mentions(s, text) for s in stems):
            out.append(
                f"field '{fld}' drives the formula but is not mentioned or "
                "explained in the rationale/mechanism"
            )
    if "vwap" in field_names and proxy_vwap:
        claimed = [c for c in _VOLUME_WEIGHT_CLAIMS if c in text]
        if claimed:
            out.append(
                f"the story explains 'vwap' as a volume-weighted quantity "
                f"({', '.join(sorted(claimed))}), but this panel's vwap is the "
                "(high+low+close)/3 typical-price proxy --- it contains no volume "
                "term, so that mechanism is not in the data (supply a Vwap column "
                "via data_source='ctx', or tell a typical-price story)"
            )
    return out


# --- D3: expected_sign vs realised in-sample IC (warn) ----------------------
_IC_MIN_NAMES = 3        # need >=3 cross-sectional names to form a rank correlation
_IC_EPS = 0.02           # |IC| below this is "no reliable signal", not a contradiction


def in_sample_ic(formula, panel, config, holding_period=None) -> float | None:
    """Mean raw RankIC from next open to exit open, with both fills in sample."""
    start, end = config.is_window()
    prefix = panel.slice(end=end)
    signal = evaluate(formula, prefix)
    horizon = config.hold_every if holding_period is None else holding_period
    return trade_rank_ic(signal, prefix, start, end, horizon)["open_to_open"]


def check_sign(formula, panel, config, expected_sign: int, holding_period=None) -> list[str]:
    return _sign_warning(in_sample_ic(formula, panel, config, holding_period), expected_sign)


def _sign_warning(ic, expected_sign: int) -> list[str]:
    if ic is None or abs(ic) < _IC_EPS:
        return []                                   # can't tell / no reliable signal
    if (ic > 0) != (int(expected_sign) > 0):
        return [
            f"expected_sign={int(expected_sign):+d} but in-sample open-to-open RankIC={ic:.4f}: the "
            "data's factor->forward-return direction contradicts the stated sign "
            "(possible post-hoc story)"
        ]
    return []


def trade_rank_ic(signal, panel, start, end, holding_period: int) -> dict:
    """Raw formula ranks against three returns with a common, fully observed exit clock."""
    close = panel.fields["close"].loc[:end]
    open_ = panel.fields["open"].loc[:end]
    labels = ("close_to_close", "pre_entry_overnight", "open_to_open")
    counts = dict.fromkeys(labels, 0)
    result = {**dict.fromkeys(labels), "n_dates": 0, "valid_dates": counts}
    if holding_period >= len(open_) - 1:
        return result
    entry = open_.shift(-1)
    exit_open = open_.shift(-(holding_period + 1))
    exit_close = close.shift(-holding_period)
    s = signal.loc[start:open_.index[-holding_period-2]]
    prices = [frame.reindex(s.index) for frame in (close, entry, exit_close, exit_open)]
    c, e, xc, xo = prices
    valid = np.isfinite(s)
    for price in prices:
        valid &= np.isfinite(price) & price.gt(0)
    s_rank = s.where(valid).rank(axis=1)
    enough = valid.sum(axis=1).ge(_IC_MIN_NAMES)
    for name, returns in zip(labels, (xc / c - 1, e / c - 1, xo / e - 1)):
        ranked = returns.where(valid).rank(axis=1)
        daily = s_rank.corrwith(ranked, axis=1).where(enough).dropna()
        counts[name] = len(daily)
        result[name] = float(daily.mean()) if len(daily) else None
    result["n_dates"] = counts["open_to_open"]
    return result


# --- orchestration ----------------------------------------------------------
def soft_warnings(proposal, panel, config, diagnostics=None) -> list[str]:
    """All non-fatal (warn) alignment findings for a computable candidate: D2 + D3."""
    factor = proposal.checked(panel)
    out = check_field_mentions(factor, proposal.rationale,
                               proposal.mechanism, panel)
    if diagnostics is None:
        start, end = config.is_window()
        prefix = panel.slice(end=end)
        diagnostics = trade_rank_ic(evaluate(factor, prefix), prefix, start, end, proposal.holding_period)
    out += _sign_warning(diagnostics["open_to_open"], proposal.expected_sign)
    return out
