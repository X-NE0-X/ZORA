import json

import numpy as np
import pandas as pd
import pytest

from harness import runner
from harness.alignment import trade_rank_ic
from harness.config import RunConfig
from harness.data import _panel_from_ohlcv
from harness.portfolio import Trade, known_members
from harness.proposer import ProposalError, _history_block, build_messages, journal_as_of, parse_proposal
from harness.providers.scripted import ScriptedProvider
from harness.validate import evaluate_windows
from tests.factor_fixtures import factor_object


def market():
    dates = pd.bdate_range("2019-01-01", "2022-12-30")
    symbols = list("ABCDEF")
    growth = np.linspace(-0.001, 0.001, len(symbols))
    close = pd.DataFrame(100 * (1 + growth) ** np.arange(len(dates))[:, None], index=dates, columns=symbols)
    opens = close.shift(1).fillna(100)
    volume = pd.DataFrame(np.broadcast_to(np.arange(1, 7), close.shape), index=dates, columns=symbols)
    return _panel_from_ohlcv(opens, np.maximum(opens, close), np.minimum(opens, close),
                             close, volume, symbols, "planted-sector")


def config(year=2020, **changes):
    options = dict(symbols=list("ABCDEF"), research_date=f"{year}-12-31",
                   is_start=f"{year}-01-01", is_end=f"{year}-12-31",
                   oos_start=f"{year+1}-01-01", oos_end=f"{year+1}-06-30",
                   data_start="2019-01-01", data_end="2022-12-30",
                   max_iters=1, objective="cagr", pass_line=0.0, tri_align=False)
    return RunConfig(**{**options, **changes})


def provider(*ideas):
    return ScriptedProvider([json.dumps(i) for i in ideas])


@pytest.mark.parametrize("field,value", [("entry", "same_close"), ("holding_period", 0),
                                          ("holding_period", True), ("holding_period", 1.5),
                                          ("mechanism", " ")])
def test_trade_fields_are_enforced(field, value):
    item = factor_object("rank(volume)")
    with pytest.raises(ProposalError):
        parse_proposal(json.dumps({**item, field: value}))
    del item[field]
    with pytest.raises(ProposalError):
        parse_proposal(json.dumps(item))


def test_all_ic_labels_match_pairwise_spearman_with_ties_missing_cells_and_closed_exit():
    panel = market().slice(end="2019-01-25")
    rng = np.random.default_rng(31)
    signal = panel.fields["close"].copy()
    signal.iloc[:] = rng.integers(0, 3, size=signal.shape)
    for key in ("open", "close"):
        panel.fields[key].iloc[:] = rng.uniform(80, 120, size=signal.shape)
    panel.fields["open"].iloc[4, 0] = np.nan
    signal.iloc[2, 1] = np.nan
    dates = panel.dates
    h = 3
    got = trade_rank_ic(signal, panel, dates[1], dates[12], h)
    expected = {k: [] for k in ("open_to_open", "pre_entry_overnight", "close_to_close")}
    op, cl = panel.fields["open"], panel.fields["close"]
    for i in range(1, 12-h):
        frame = pd.DataFrame({"s": signal.iloc[i], "c": cl.iloc[i], "e": op.iloc[i+1],
                              "xc": cl.iloc[i+h], "xo": op.iloc[i+h+1]}).dropna()
        for key, ret in (("open_to_open", frame.xo / frame.e), ("pre_entry_overnight", frame.e / frame.c),
                         ("close_to_close", frame.xc / frame.c)):
            expected[key].append(frame.s.corr(ret, method="spearman"))
    for key, values in expected.items():
        assert got[key] == pytest.approx(np.nanmean(values))
        assert got["valid_dates"][key] == np.isfinite(values).sum()
    op.loc[dates[13]:] = np.nan
    assert got == trade_rank_ic(signal, panel, dates[1], dates[12], h)


def test_different_formulas_reuse_one_target_replay_and_both_receive_ic(monkeypatch):
    panel = market()
    cfg = config(max_iters=2)
    ideas = [factor_object(f"rank(ts_{op}(returns,w5))") for op in ("mean", "sum")]
    calls = []
    score = runner._is_metrics

    def count(targets, training, cfg):
        calls.append(targets.shape)
        return score(targets, training, cfg)

    monkeypatch.setattr(runner, "_is_metrics", count)
    out = runner.optimize(provider(*ideas), cfg, panel)
    a, b = out["history"]
    assert a["checked_factor"].record()["expression_hash"] != b["checked_factor"].record()["expression_hash"]
    assert len(calls) == 1 and b["portfolio"]["duplicate_of"] == "iteration 0, candidate 0"
    assert a["portfolio"]["target_hash"] == b["portfolio"]["target_hash"]
    assert a["rank_ic"] == b["rank_ic"] and a["rank_ic"]["n_dates"] > 0
    feedback = _history_block(out["history"])
    assert "open_to_open=" in feedback and "pre_entry_overnight=" in feedback and "holding_period=1" in feedback


def test_merged_opposite_books_net_orders_before_costs():
    panel, cfg = market(), config()
    item = factor_object("rank(volume)")
    first = Trade.from_record(item, panel)
    opposite = Trade.from_record({**item, "expected_sign": -1}, panel)
    out = evaluate_windows(opposite.factor, panel, cfg, trade=opposite, members=[first])
    combined = out["portfolio"]["oos_metrics"]["combined"]
    assert out["oos_metrics"]["avg_turnover"] > 0
    assert combined["avg_turnover"] == 0 and combined["n_active"] == 0
    assert combined["cagr"] == 0


def test_scripted_declared_horizon_controls_actual_cohorts():
    from harness.backtest import target_weights
    from harness.factor.evaluate import evaluate
    from harness.proposer import propose_many

    panel, cfg = market(), config(hold_every=4)
    proposals, _, _ = propose_many(ScriptedProvider(), cfg)
    assert proposals[0].holding_period == 4
    close = panel.fields["close"]
    # Make the signal change ranking every day so overlapping cohorts are observable.
    rng = np.random.default_rng(19)
    panel.fields["volume"] = pd.DataFrame(rng.uniform(2, 10, close.shape), index=close.index, columns=close.columns)
    item = {**factor_object("rank(volume)"), "expected_sign": -1, "holding_period": 3}
    trade = Trade.from_record(item, panel)
    signal = evaluate(trade.factor, panel)
    day = target_weights(signal, panel, cfg.gross, dict(cfg.backtest_weight_config(), hold_every=1))
    held = trade.weights(signal, panel, cfg)
    np.testing.assert_allclose(held.iloc[20:].to_numpy(), -day.rolling(3).mean().iloc[20:].to_numpy(), atol=1e-12)


def test_oos_reversal_rejects_frozen_pick_without_trying_a_runner_up():
    panel = market()
    cut = pd.Timestamp("2020-12-31")
    c = panel.fields["close"]
    close = c.copy()
    close.loc[cut:] = c.loc[cut].pow(2) / c.loc[cut:]
    op = close.shift(1).fillna(100)
    panel = _panel_from_ohlcv(op, np.maximum(op, close), np.minimum(op, close), close,
                              panel.fields["volume"], panel.symbols, "regime-switch")
    high = factor_object("rank(volume)")
    model = provider(high, {**high, "expected_sign": -1})
    result = runner.run_once(config(max_iters=2), provider=model, panel=panel)
    decision = result["library_admission"]
    assert result["expected_sign"] == 1 and model._i == 2
    assert decision["in_sample"]["delta_cagr"] > 0
    assert decision["frozen_comparison"]["oos_metrics"]["delta_cagr"] < 0
    assert not decision["admitted"] and result["factor_ref"] is None


def test_admission_persists_only_closed_compatible_members_and_can_abstain():
    panel = market()
    item = factor_object("rank(volume)")
    first = runner.run_once(config(), provider=provider(item), panel=panel, register=False)
    assert first["library_admission"]["admitted"]
    prior = runner._win_summary(first)
    cfg = config(2021)
    assert "cash (no admitted factors)" in build_messages(cfg, None, library_members=[])[0]["content"]
    trades = [Trade.from_record(prior, panel).record()]
    assert json.dumps(trades[0], sort_keys=True) in build_messages(cfg, None, library_members=trades)[0]["content"]
    journal = {"observations": [{**prior, "passed": True, "identity": "v", "run_id": "r", "modes": []}],
               "max_wins": 0, "max_losses": 0}
    shown = journal_as_of(journal, cfg.research_date)
    assert not shown["wins"] and len(shown["library"]) == 1
    assert not known_members([{**prior, "oos_end": "2023-01-01"}], panel, cfg)
    assert not known_members([prior], panel, config(2021, cost_bps=50))
    repeat = runner.run_once(cfg, provider=provider(item), panel=panel, journal=journal)
    assert not repeat["library_admission"]["admitted"] and repeat["factor_ref"] is None
    assert repeat["library_admission"]["frozen_comparison"] is None
    assert repeat["library_admission"]["in_sample"]["duplicate_of"].startswith("library:")
    assert len(repeat["library_admission"]["members_before"]) == 1
    loser = runner.run_once(config(), provider=provider({**item, "expected_sign": -1}), panel=panel)
    assert not loser["library_admission"]["admitted"] and loser["factor_ref"] is None


def test_distinct_candidate_improves_the_frozen_nonempty_library():
    source = market()
    f = source.fields
    # A mildly misordered volume signal is profitable but weaker than the
    # persistent cross-sectional return ranks in this constructed market.
    volume = pd.DataFrame(np.broadcast_to([1, 5, 3, 4, 2, 6], f["close"].shape),
                          index=source.dates, columns=source.symbols)
    panel = _panel_from_ohlcv(f["open"], f["high"], f["low"], f["close"], volume,
                              source.symbols, source.source)
    first = runner.run_once(config(), provider=provider(factor_object("rank(volume)")),
                            panel=panel, register=False)
    assert first["library_admission"]["admitted"]
    result = runner.run_once(config(2021), provider=provider(factor_object("rank(returns)")),
                             panel=panel, incumbents=[runner._win_summary(first)], register=False)
    decision = result["library_admission"]
    assert decision["admitted"] and len(decision["members_before"]) == 1
    for window in ("is_metrics", "oos_metrics"):
        comp = decision["frozen_comparison"][window]
        assert 0 < comp["baseline_cagr"] < comp["combined"]["cagr"]
        assert comp["delta_cagr"] == pytest.approx(comp["combined"]["cagr"] - comp["baseline_cagr"])
