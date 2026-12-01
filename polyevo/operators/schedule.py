"""Generation-dependent mutation probability schedules (SI S5.2, Eq. S5).

A schedule maps ``ctx`` to a probability in [0, 1]. ``resolve_probability`` is
the single entry point used by reproduction operators.
"""
from polyevo.core.registry import register, resolve


@register("schedule", "constant")
def constant(ctx, p):
    return float(p)


@register("schedule", "linear")
def linear(ctx, p0, p1, g0, g1):
    """p0 for g <= g0, p1 for g >= g1, linear interpolation between."""
    g = ctx.generation
    if g <= g0:
        return float(p0)
    if g >= g1:
        return float(p1)
    return float(p0 + (p1 - p0) * (g - g0) / (g1 - g0))


def resolve_probability(ctx, spec, sigma_offset=0.0):
    """Evaluate a schedule spec and apply the optional Gaussian offset.

    ``spec`` is a number (constant) or a registered schedule spec.
    sigma_offset: p <- clip(p + N(0, sigma * p), 0, 1), one draw per call.
    """
    if isinstance(spec, (int, float)):
        p = float(spec)
    else:
        p = resolve("schedule", spec)(ctx)
    if sigma_offset:
        p = p + ctx.rng.normal(0.0, sigma_offset * p)
    return min(1.0, max(0.0, p))
