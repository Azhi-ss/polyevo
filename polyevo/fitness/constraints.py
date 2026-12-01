"""Property-level constraints applied after the oracle (PRD §7.2, SI S5.3 Eq. S7).

Each rule: {property, min|max, mode, penalty?}
  mode: penalty   -> multiplies fitness by a registered penalty in (0, 1]
        dominance -> adds the overshoot to individual.violation (feasible-first ordering)
        drop      -> fitness = -inf

Thresholds are numbers or {percentile_gen0: q}; the latter is frozen the first
time scoring runs and stored in ctx.state["thresholds"].
Penalty functions are registered under stage "penalty" and take (overshoot, **params).
"""
import math

import numpy as np

from polyevo.core.registry import register, resolve


@register("penalty", "exp_over_threshold")
def exp_over_threshold(overshoot, lam=0.1):
    return math.exp(-lam * overshoot)


@register("penalty", "linear_over_threshold")
def linear_over_threshold(overshoot, scale=1.0):
    return max(0.0, 1.0 - overshoot / scale) if scale > 0 else 0.0


def _threshold(rule, bound, population, ctx):
    spec = rule[bound]
    if isinstance(spec, (int, float)):
        return float(spec)
    key = (rule["property"], bound)
    frozen = ctx.state.setdefault("thresholds", {})
    if key not in frozen:
        values = np.array([i.props[rule["property"]] for i in population], dtype=float)
        values = values[np.isfinite(values)]
        if not len(values):
            raise ValueError(f"Cannot freeze {rule['property']} threshold: no finite values")
        frozen[key] = float(np.percentile(values, spec["percentile_gen0"]))
    return frozen[key]


def apply_property_constraints(population, ctx):
    """Fill penalties/violation on each individual; return nothing. Idempotent per call."""
    rules = ctx.cfg.get("property_constraints", ())
    for rule in rules:
        prop = rule["property"]
        bound = "max" if "max" in rule else "min"
        threshold = _threshold(rule, bound, population, ctx)
        mode = rule.get("mode", "penalty")
        penalty_fn = resolve("penalty", rule["penalty"]) if mode == "penalty" else None
        for individual in population:
            value = individual.props.get(prop, float("nan"))
            if not np.isfinite(value):
                continue
            overshoot = (value - threshold) if bound == "max" else (threshold - value)
            overshoot = max(0.0, overshoot)
            if mode == "penalty":
                individual.penalties[prop] = float(penalty_fn(overshoot))
            elif mode == "dominance":
                individual.violation += overshoot
            elif mode == "drop" and overshoot > 0:
                individual.penalties[prop] = 0.0
