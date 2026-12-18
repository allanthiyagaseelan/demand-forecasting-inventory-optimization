import numpy as np
import pytest

from inventory_opt.optimize import Params, run_store, simulate, solve_plan, summarize, weekly


def test_weekly_buckets():
    M = np.arange(28).reshape(1, 28)
    assert weekly(M).tolist() == [[21, 70, 119, 168]]


def test_newsvendor_z_increases_with_stockout_cost():
    price = np.array([5.0])
    low = Params(stockout_mult=0.1).z(price)[0]
    high = Params(stockout_mult=1.5).z(price)[0]
    assert high > low > 0
    assert np.isclose(Params(service_level=0.95).z(price)[0], 1.6449, atol=1e-3)


def test_simulate_accounting():
    actual = np.array([[2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]])  # one week, 14 units of demand
    price = np.array([10.0])
    p = Params(order_cost=2.0)
    res = simulate(lambda week, inv: np.array([7.0]), actual, np.array([0.0]), price, p)
    assert res["orders_placed"] == 1 and res["order_cost"] == 2.0
    assert np.isclose(res["fill_rate"], 0.5)  # only 7 of 14 units available
    assert np.isclose(res["stockout_cost"], 7 * 0.5 * 10)
    assert res["trajectory"][0, -1] == 0


def test_mip_respects_budget_and_skips_unneeded_orders():
    fc_w = np.array([[10.0, 10.0], [0.0, 0.0]])  # item 2 has no demand
    ss_w = np.zeros_like(fc_w)
    price = np.array([4.0, 4.0])
    p = Params(time_limit_s=5)
    budget = 0.65 * 4.0 * 6  # money for 6 units a week
    q = solve_plan(fc_w, ss_w, np.zeros(2), price, cap=1000, budget=budget, p=p)
    assert (0.65 * price[:, None] * q).sum(0).max() <= budget + 1e-6
    assert q[1].sum() == 0


def test_mip_does_not_order_when_stock_covers_demand():
    q = solve_plan(np.array([[5.0]]), np.zeros((1, 1)), np.array([50.0]), np.array([3.0]),
                   cap=1000, budget=1000, p=Params(time_limit_s=5))
    assert q.sum() == 0


@pytest.fixture
def toy_store():
    rng = np.random.default_rng(0)
    n, h = 25, 28
    mu = rng.gamma(2, 2, n)
    actual = rng.poisson(mu[:, None], (n, h)).astype(float)
    return {
        "items": np.array([f"I{i}" for i in range(n)]),
        "forecast": np.repeat(mu[:, None], h, axis=1),
        "actual": actual,
        "price": rng.uniform(1, 15, n),
        "hist_avg": mu,
        "hist_std": np.sqrt(mu),
    }


def test_run_store_end_to_end(toy_store):
    opt, base, info = run_store(toy_store, Params(time_limit_s=5))
    s = summarize(opt, base)
    assert info["weeks"] == 4
    for res in (opt, base):
        assert 0 <= res["fill_rate"] <= 1
        assert np.isclose(res["total_cost"], res["holding_cost"] + res["stockout_cost"] + res["order_cost"])
    assert np.isfinite(s["cost_reduction_pct"])
