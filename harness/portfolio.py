"""Frozen trade instructions and equal-weight factor-library comparisons."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math

import numpy as np
import pandas as pd

from .backtest import target_weights
from .alignment import trade_rank_ic
from .factor.contract import CheckedFactor, ContractError, compile_factor
from .factor.evaluate import FactorEvalError, evaluate


@dataclass(frozen=True)
class Trade:
    factor: CheckedFactor
    direction: int
    holding_period: int

    @classmethod
    def from_record(cls, row, panel):
        if (row["entry"] != "next_open" or type(row["expected_sign"]) is not int
                or row["expected_sign"] not in (-1, 1)
                or type(row["holding_period"]) is not int or row["holding_period"] < 1):
            raise ValueError("invalid recorded trade instructions")
        return cls(compile_factor(row["formula"], row["parameters"], panel=panel),
                   row["expected_sign"], row["holding_period"])

    def record(self):
        return {"formula": self.factor.formula, "parameters": self.factor.bindings(),
                "expected_sign": self.direction, "entry": "next_open", "holding_period": self.holding_period}

    def weights(self, signal, panel, config):
        settings = dict(config.backtest_weight_config(), hold_every=self.holding_period)
        return target_weights(signal, panel, config.gross, settings, self.direction)


def target_hash(weights):
    """Exact float64 targets on the shared panel axes, including all pre-roll rows."""
    values = weights.to_numpy(dtype="<f8", copy=True)
    values[values == 0] = 0.0  # positive and negative zero produce identical orders
    digest = hashlib.sha256()
    for axis in (weights.index, weights.columns):
        digest.update(pd.util.hash_pandas_object(axis, index=False).to_numpy(dtype="<u8").tobytes())
    digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def net_gain(combined, baseline):
    before, after = baseline.get("cagr"), combined.get("cagr")
    if before is None or after is None or not all(map(math.isfinite, (before, after))):
        return None
    return float(after - before)


def known_members(rows, panel, config):
    """Rebuild only already admitted, closed trades in this execution universe."""
    cutoff = min(pd.Timestamp(config.research_date), config.is_window()[1])
    members = {}
    settings = config.backtest_weight_config()
    for row in rows:
        if not row.get("library_admitted") or not row.get("oos_end") or pd.Timestamp(row["oos_end"]) > cutoff:
            continue
        context = row.get("experiment_context") or {}
        if (context.get("symbols") != list(panel.symbols) or context.get("data_source") != panel.source
                or any(context.get(k) != getattr(config, k) for k in
                       ("asset_class", "cost_bps", "gross", "initial_cash", "annualization", "close_delisted_at_last"))
                or any((context.get("weight_config") or {}).get(k) != v
                       for k, v in settings.items() if k != "hold_every")):
            continue
        trade = Trade.from_record(row, panel)
        key = (trade.factor.record()["expression_hash"], trade.direction, trade.holding_period)
        members.setdefault(key, trade)
    return [members[key] for key in sorted(members)]


class LibraryBook:
    """A fixed set of sleeves. The engine executes their combined targets once."""

    def __init__(self, members, panel, config, scope, *, deduplicate=False):
        self.members = []
        self.total = None
        self.origins = {}
        for trade in members:
            signal = evaluate(trade.factor, panel, scope=scope)
            weights = trade.weights(signal, panel, config)
            key = target_hash(weights)
            if deduplicate and key in self.origins:
                continue
            self.members.append(trade)
            self.origins[key] = f"library: {trade.record()}"
            self.total = weights.copy() if self.total is None else self.total + weights
        self.count = len(self.members)
        self.baseline = None if self.total is None else self.total / self.count

    def with_candidate(self, weights):
        return weights if self.total is None else (self.total + weights) / (self.count + 1)


class CandidateScoring:
    """One IS cutoff, one price panel and one execution policy per cache."""

    def __init__(self, members, panel, config, scope):
        self.panel, self.config, self.scope = panel, config, scope
        self.library = LibraryBook(members, panel, config, scope, deduplicate=True)
        self.seen = {}
        self.cache = {}

    def round(self, proposals, iteration, score_batch):
        pending, prepared = {}, []

        def stage(weights):
            key = target_hash(weights)
            if key not in self.cache:
                pending.setdefault(key, weights)
            return key

        baseline = None if self.library.baseline is None else stage(self.library.baseline)
        for ci, proposal in enumerate(proposals):
            try:
                checked = proposal.checked(self.panel)
                trade = Trade(checked, proposal.expected_sign, proposal.holding_period)
                signal = evaluate(checked, self.panel, scope=self.scope)
                weights = trade.weights(signal, self.panel, self.config)
                ic = trade_rank_ic(signal, self.panel, self.scope.start, self.scope.end, trade.holding_period)
            except ContractError as exc:
                prepared.append(("structure", str(exc)))
                continue
            except FactorEvalError as exc:
                prepared.append(("uncomputable", str(exc)))
                continue
            key = stage(weights)
            existing = self.library.origins.get(key)
            duplicate = existing or self.seen.get(key)
            self.seen.setdefault(key, f"iteration {iteration}, candidate {ci}")
            combined = key
            if existing:
                combined = baseline
            elif baseline is not None:
                combined = stage(self.library.with_candidate(weights))
            prepared.append(("ok", (checked, key, combined, ic, duplicate)))

        if pending:
            self.cache.update(zip(pending, score_batch(list(pending.values())), strict=True))
        base = {"cagr": 0.0}
        if baseline is not None:
            ok, base = self.cache[baseline]
            if not ok:
                raise FactorEvalError(f"incumbent portfolio could not be scored: {base}")
        for kind, item in prepared:
            if kind != "ok":
                yield kind, item
                continue
            checked, key, combined, ic, duplicate = item
            ok, single = self.cache[key]
            combo_ok, expanded = self.cache[combined]
            if not ok or not combo_ok:
                yield "uncomputable", single if not ok else expanded
                continue
            comparison = {"members": self.library.count, "target_hash": key, "duplicate_of": duplicate,
                          "combined_metrics": expanded,
                          "baseline_cagr": base.get("cagr"), "combined_cagr": expanded.get("cagr"),
                          "delta_cagr": net_gain(expanded, base)}
            yield "ok", (checked, single, ic, comparison)
