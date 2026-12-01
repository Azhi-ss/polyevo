"""Schedules, property constraints and built-in predictors (SI S5.2 / S5.3)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from polyevo import run_ga
from polyevo.config import validate
from polyevo.core.individual import Individual
from polyevo.core.registry import resolve
from polyevo.fitness.constraints import apply_property_constraints
from polyevo.operators.schedule import resolve_probability


def _ctx(generation=0, state=None, seed=0):
    return SimpleNamespace(generation=generation, state=state if state is not None else {},
                           rng=np.random.default_rng(seed), cfg={})


@pytest.mark.parametrize("g, expected", [(0, 0.25), (5, 0.25), (25, 0.165), (45, 0.08), (49, 0.08)])
def test_linear_schedule_matches_eq_s5(g, expected):
    spec = {"name": "linear", "p0": 0.25, "p1": 0.08, "g0": 5, "g1": 45}
    assert resolve_probability(_ctx(g), spec) == pytest.approx(expected)


def test_constant_and_sigma_offset_stay_in_unit_interval():
    assert resolve_probability(_ctx(), 0.3) == 0.3
    assert resolve_probability(_ctx(), {"name": "constant", "p": 0.3}) == 0.3
    draws = [resolve_probability(_ctx(seed=s), 0.9, sigma_offset=0.5) for s in range(200)]
    assert all(0.0 <= p <= 1.0 for p in draws) and len(set(draws)) > 1


def _pop(values):
    return [Individual(str(i), "e", None, "C", props={"eps_r": v}) for i, v in enumerate(values)]


def test_exp_penalty_freezes_gen0_percentile_and_multiplies_fitness():
    ctx = _ctx()
    ctx.cfg = {"property_constraints": [{"property": "eps_r", "max": {"percentile_gen0": 80},
                                         "mode": "penalty",
                                         "penalty": {"name": "exp_over_threshold", "lam": 0.1}}]}
    pop = _pop([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    apply_property_constraints(pop, ctx)
    thr = ctx.state["thresholds"][("eps_r", "max")]
    assert thr == pytest.approx(np.percentile(range(1, 11), 80))
    assert pop[0].penalties["eps_r"] == 1.0
    assert pop[-1].penalties["eps_r"] == pytest.approx(math.exp(-0.1 * (10 - thr)))
    # Threshold is frozen: a later, shifted population reuses the Gen0 value.
    apply_property_constraints(_pop([100, 200]), ctx)
    assert ctx.state["thresholds"][("eps_r", "max")] == thr


def test_dominance_and_drop_modes():
    ctx = _ctx()
    ctx.cfg = {"property_constraints": [{"property": "eps_r", "max": 3, "mode": "dominance"}]}
    pop = _pop([2, 5])
    apply_property_constraints(pop, ctx)
    assert (pop[0].violation, pop[1].violation) == (0.0, 2.0)
    ctx.cfg = {"property_constraints": [{"property": "eps_r", "max": 3, "mode": "drop"}]}
    pop = _pop([2, 5])
    apply_property_constraints(pop, ctx)
    assert "eps_r" not in pop[0].penalties and pop[1].penalties["eps_r"] == 0.0


def test_sascore_and_rdkit_descriptor_predictors():
    sa = resolve("predictor", {"name": "SAScore", "property": "SA"})()
    values = sa.predict(["CCO", "not_a_smiles"])
    assert 1.0 <= values[0] <= 10.0 and np.isnan(values[1])
    mw = resolve("predictor", {"name": "RDKitDescriptor", "property": "MW", "descriptor": "MolWt"})()
    assert mw.predict(["C"])[0] == pytest.approx(16.043, abs=1e-2)


def test_end_to_end_with_schedule_and_penalty(config, tmp_path):
    config["reproduce"]["sigma_offset"] = 0.15
    config["reproduce"]["mutations"] = [
        {"name": "substitute", "probability": {"name": "linear", "p0": 0.25, "p1": 0.08, "g0": 0, "g1": 2}}]
    config["property_constraints"] = [
        {"property": "mock_b", "max": {"percentile_gen0": 50}, "mode": "penalty",
         "penalty": {"name": "exp_over_threshold", "lam": 0.1}}]
    validate(config)
    state = run_ga(config, tmp_path / "run")
    assert state.generation == 2
    assert all(0.0 < i.penalties["mock_b"] <= 1.0 for i in state.population)
    summary = (state.out / "summary.csv").read_text()
    assert "p_substitute" in summary and "mock_b_max_threshold" in summary
