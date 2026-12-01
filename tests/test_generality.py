"""Generality knobs: mutation granularity, per-op sigma, crossover schedule, dedupe."""
from types import SimpleNamespace

import numpy as np
import pytest

from polyevo.config import validate
from polyevo.core.individual import Individual
from polyevo.operators.builtin import _Deduper, family

LIBRARY = ["[16*]c1ccc([16*])cc1", "[16*]c1cc([16*])ccc1"]


def base_config():
    return {
        "seed": 1,
        "population_size": 4,
        "max_generations": 1,
        "budget": 10,
        "domain": {"name": "polymer_linear", "n_attachment": 2},
        "encoding": {"name": "fragment_seq", "n_fragments": [2, 3]},
        "library": LIBRARY,
        "predictors": [{"name": "Mock", "property": "x"}],
        "objectives": [{"property": "x", "direction": "maximize", "weight": 1.0}],
    }


def graph_config(**encoding):
    cfg = base_config()
    cfg["encoding"] = {"name": "fragment_graph", **encoding}
    cfg["reproduce"] = {"name": "family", "families": 2, "children": 2,
                        "crossover": "subgraph_swap", "crossover_probability": 1.0,
                        "mutations": [{"name": "substitute_fragment", "probability": 0.1}]}
    return cfg


def test_encoding_parameters_are_forwarded():
    cfg = validate(graph_config(max_instances=3, max_attempts=7))
    import polyevo.config as config_module

    library = config_module.load_library(cfg.get("library"))
    from polyevo.domain.connectivity import ConnectivitySpec

    encoding = config_module.build_encoding(cfg, library, ConnectivitySpec(**cfg["domain"]))
    assert encoding.max_instances == 3
    assert encoding.max_attempts == 7


def test_unknown_encoding_parameter_is_rejected():
    with pytest.raises(ValueError, match="unexpected keyword"):
        validate(graph_config(nonsense=1))


def test_mutation_granularity_and_sigma_are_accepted():
    cfg = base_config()
    cfg["reproduce"] = {"name": "family", "families": 2, "children": 2,
                        "crossover_probability": 1.0,
                        "sigma_offset": 0.1,
                        "mutations": [{"name": "substitute", "probability": 0.2,
                                       "sigma_offset": 0.3}]}
    assert validate(cfg)["reproduce"]["mutations"][0]["sigma_offset"] == 0.3


def test_per_fragment_requires_a_supporting_mutation():
    cfg = graph_config()
    cfg["reproduce"] = {"name": "family", "families": 2, "children": 2,
                        "crossover": "subgraph_swap", "crossover_probability": 1.0,
                        "mutations": [{"name": "insert_fragment", "probability": 0.1,
                                       "granularity": "per_fragment"}]}
    with pytest.raises(ValueError, match="does not support per_fragment"):
        validate(cfg)


def test_unknown_granularity_is_rejected():
    cfg = graph_config()
    cfg["reproduce"] = {"name": "family", "families": 2, "children": 2,
                        "crossover": "subgraph_swap", "crossover_probability": 1.0,
                        "mutations": [{"name": "substitute_fragment", "probability": 0.1,
                                       "granularity": "per_gene"}]}
    with pytest.raises(ValueError, match="granularity"):
        validate(cfg)


def test_crossover_probability_accepts_a_schedule():
    cfg = graph_config()
    cfg["reproduce"] = {"name": "family", "families": 2, "children": 2,
                        "crossover": "subgraph_swap",
                        "crossover_probability": {"name": "linear", "p0": 1.0, "p1": 0.5,
                                                  "g0": 0, "g1": 10},
                        "mutations": [{"name": "substitute_fragment", "probability": 0.1}]}
    check = validate(cfg)["reproduce"]["crossover_probability"]
    assert check["name"] == "linear"


def test_dedupe_configuration_is_validated():
    cfg = base_config()
    cfg["dedupe"] = {"scope": "generation", "key": "morgan", "threshold": 0.9}
    assert validate(cfg)["dedupe"]["key"] == "morgan"

    cfg["dedupe"] = {"scope": "gen", "key": "smiles"}
    with pytest.raises(ValueError, match="dedupe.scope"):
        validate(cfg)

    cfg["dedupe"] = {"scope": "population", "key": "smiles", "threshold": 0.5}
    with pytest.raises(ValueError, match="requires dedupe.key: morgan"):
        validate(cfg)


def test_deduper_smiles_and_morgan_modes():
    smiles = "CCCC"
    near = "CCCCC"
    far = "c1ccccc1"
    individual = Individual(smiles, "seq", (), smiles)

    smiles_deduper = _Deduper("smiles", None, [individual])
    assert smiles_deduper.seen(Individual(smiles, "seq", (), smiles))
    assert not smiles_deduper.seen(Individual(far, "seq", (), far))

    exact = _Deduper("morgan", None, [individual])
    assert exact.seen(Individual(smiles, "seq", (), smiles))
    assert not exact.seen(Individual(near, "seq", (), near))

    fuzzy = _Deduper("morgan", 0.5, [individual])
    assert fuzzy.seen(Individual(near, "seq", (), near))
    assert not fuzzy.seen(Individual(far, "seq", (), far))


class _StubGenotype:
    instances = ("a", "b", "c", "d")


def test_per_fragment_granularity_rolls_once_per_fragment():
    calls = []

    def mutate(genotype, ctx, target=None):
        calls.append(target)
        return genotype

    def make_candidate(name, genotype, parents, ops):
        return Individual(f"cand{len(calls)}-{len(ops)}", name, genotype, "CCCC")

    class StubEncoding:
        crossover_ops = {"x": lambda g, b, ctx: g}
        mutation_ops = {"sub": mutate}
        per_fragment_ops = frozenset({"sub"})

    ctx = SimpleNamespace(
        cfg={"max_attempts": 1, "dedupe": {"scope": "generation", "key": "smiles"}},
        rng=np.random.default_rng(0), generation=0, state={},
        encodings={"stub": StubEncoding()})
    population = [Individual("p1", "stub", _StubGenotype(), "CCCC")]
    family(population, ctx, lambda pop, c: pop[0], make_candidate,
           families=1, children=1, crossover="x", crossover_probability=0.0,
           mutations=[{"name": "sub", "probability": 1.0, "granularity": "per_fragment"}])
    assert calls == [0, 1, 2, 3]


def test_per_individual_granularity_rolls_once():
    calls = []

    def mutate(genotype, ctx, target=None):
        calls.append(target)
        return genotype

    def make_candidate(name, genotype, parents, ops):
        return Individual(f"cand{len(calls)}", name, genotype, "CCCC")

    class StubEncoding:
        crossover_ops = {}
        mutation_ops = {"sub": mutate}
        per_fragment_ops = frozenset({"sub"})

    ctx = SimpleNamespace(
        cfg={"max_attempts": 1, "dedupe": {"scope": "generation", "key": "smiles"}},
        rng=np.random.default_rng(0), generation=0, state={},
        encodings={"stub": StubEncoding()})
    population = [Individual("p1", "stub", _StubGenotype(), "CCCC")]
    family(population, ctx, lambda pop, c: pop[0], make_candidate,
           families=1, children=1, crossover_probability=0.0,
           mutations=[{"name": "sub", "probability": 1.0}])
    assert calls == [None]


def test_dedupe_scope_generation_allows_parent_duplicates():
    def make_candidate(name, genotype, parents, ops):
        return Individual("same", name, genotype, "CCCC")

    class StubEncoding:
        crossover_ops = {}
        mutation_ops = {"sub": lambda g, ctx, target=None: g}
        per_fragment_ops = frozenset()

    ctx = SimpleNamespace(
        cfg={"max_attempts": 1, "dedupe": {"scope": "generation", "key": "smiles"}},
        rng=np.random.default_rng(0), generation=0, state={},
        encodings={"stub": StubEncoding()})
    population = [Individual("same", "stub", _StubGenotype(), "CCCC")]
    offspring = family(population, ctx, lambda pop, c: pop[0], make_candidate,
                       families=2, children=1, crossover_probability=0.0,
                       mutations=[{"name": "sub", "probability": 1.0}])
    assert len(offspring) == 1  # parent duplicate admitted once, then deduped
