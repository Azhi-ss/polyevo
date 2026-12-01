import math

from polyevo.core.registry import register
from polyevo.operators.schedule import resolve_probability


def quality(individual):
    return -individual.violation, individual.fitness


@register("select", "tournament")
def tournament(population, ctx, k=3):
    if not population:
        raise ValueError("Cannot select from an empty population")
    choices = ctx.rng.integers(0, len(population), size=k)
    return max((population[int(i)] for i in choices), key=quality)


@register("init", "random_assemble")
def random_assemble(ctx, make_candidate):
    population, seen = [], set()
    encoding = next(iter(ctx.encodings.values()))
    for _ in range(ctx.cfg["population_size"] * ctx.cfg["max_attempts"]):
        individual = make_candidate(encoding.name, encoding.random(ctx), (), ["random"])
        if individual is not None and individual.id not in seen:
            population.append(individual)
            seen.add(individual.id)
        if len(population) == ctx.cfg["population_size"]:
            return population
    raise ValueError(f"Initialization produced only {len(population)} unique valid structures; "
                     "enlarge the library/search space or lower population_size")


def _morgan(smiles, radius=2, bits=2048):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=bits)


class _Deduper:
    """Duplicate test for offspring.

    key="smiles" compares canonical ids; key="morgan" compares Morgan bit
    vectors exactly, or by Tanimoto similarity when a threshold is set.
    """

    def __init__(self, key="smiles", threshold=None, individuals=()):
        self.key = key
        self.threshold = threshold
        self._exact = set()
        self._vectors = []
        for individual in individuals:
            self.add(individual)

    def _pack(self, individual):
        if self.key == "smiles":
            return individual.id, None
        vector = _morgan(individual.smiles)
        return (None, None) if vector is None else (vector.ToBitString(), vector)

    def seen(self, individual):
        text, vector = self._pack(individual)
        if text is None:
            return False
        if self.threshold is None:
            return text in self._exact
        from rdkit import DataStructs
        return any(DataStructs.TanimotoSimilarity(vector, other) >= self.threshold
                   for other in self._vectors)

    def add(self, individual):
        text, vector = self._pack(individual)
        if text is None:
            return
        self._exact.add(text)
        if vector is not None:
            self._vectors.append(vector)


@register("reproduce", "family")
def family(population, ctx, select, make_candidate, families=10, children=4,
           crossover="brics_single_point", crossover_probability=1.0,
           mutations=None, sigma_offset=0.0):
    mutations = mutations or []
    # Schedules are evaluated once per generation; the sigma offset draws once per op.
    rates = [(m["name"],
              resolve_probability(ctx, m["probability"], m.get("sigma_offset", sigma_offset)),
              m.get("granularity", "per_individual"))
             for m in mutations]
    ctx.state.setdefault("mutation_rates", {})[ctx.generation] = {
        name: probability for name, probability, _ in rates}
    crossover_rate = resolve_probability(ctx, crossover_probability)
    dedupe_cfg = ctx.cfg.get("dedupe") or {}
    scope = dedupe_cfg.get("scope", "population")
    seen = _Deduper(dedupe_cfg.get("key", "smiles"), dedupe_cfg.get("threshold"),
                    population if scope == "population" else ())
    offspring = []
    for _ in range(families):
        a = select(population, ctx)
        compatible = [i for i in population if i.encoding == a.encoding]
        b = select(compatible, ctx)
        encoding = ctx.encodings[a.encoding]
        per_fragment_ops = getattr(encoding, "per_fragment_ops", ())
        for _ in range(children):
            for _ in range(ctx.cfg["max_attempts"]):
                genotype, ops = a.genotype, []
                candidate = None
                if ctx.rng.random() < crossover_rate:
                    genotype = encoding.crossover_ops[crossover](genotype, b.genotype, ctx)
                    ops.append(crossover)
                    candidate = make_candidate(a.encoding, genotype, (a.id, b.id), ops.copy())
                    if candidate is None:
                        continue
                valid = True
                for name, probability, granularity in rates:
                    op = encoding.mutation_ops[name]
                    if granularity == "per_fragment" and name in per_fragment_ops:
                        indexes = tuple(range(len(getattr(genotype, "instances", ()))))
                    else:
                        indexes = (None,)
                    for index in indexes:
                        if ctx.rng.random() >= probability:
                            continue
                        genotype = op(genotype, ctx) if index is None else op(genotype, ctx, target=index)
                        ops.append(name)
                        candidate = make_candidate(a.encoding, genotype, (a.id, b.id), ops.copy())
                        if candidate is None:
                            valid = False
                            break
                    if not valid:
                        break
                if not valid:
                    continue
                if candidate is None:
                    candidate = make_candidate(a.encoding, genotype, (a.id, b.id), ops.copy())
                if candidate is not None and not seen.seen(candidate):
                    offspring.append(candidate)
                    seen.add(candidate)
                    break
    return offspring


@register("survive", "generational_elitist")
def generational_elitist(candidates, parents, ctx, ratio=0.1, mode="replace"):
    size = ctx.cfg["population_size"]
    parent_ids = {i.id for i in parents}
    ordered = sorted(candidates, key=quality, reverse=True)
    elites = [i for i in ordered if i.id in parent_ids][:math.ceil(size * ratio)]
    children = [i for i in ordered if i.id not in parent_ids]
    target = size + len(elites) if mode == "append" else size
    chosen = elites + children[:target - len(elites)]
    selected = {i.id for i in chosen}
    # Bounded search or a partial budget may yield fewer children: fill with parents.
    chosen.extend(i for i in ordered if i.id not in selected)
    chosen = sorted(chosen[:target], key=quality, reverse=True)
    ctx.archive.update(chosen, max(1, math.ceil(size * ratio)))
    return chosen, ctx.archive


@register("diversity", "none")
def no_diversity(population, ctx):
    return population


@register("stop", "max_generations")
def max_generations(ctx, population):
    return ctx.generation >= ctx.cfg["max_generations"]


@register("stop", "budget_exhausted")
def budget_exhausted(ctx, population):
    return ctx.budget.exhausted
