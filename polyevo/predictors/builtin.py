import hashlib
from importlib import import_module
import json
import subprocess

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

from polyevo.core.registry import register


def _check_batch(batch_size):
    if batch_size is not None and (not isinstance(batch_size, int) or batch_size < 1):
        raise ValueError("batch_size must be a positive integer")


class _Base:
    def __init__(self, property, unit=None, star_mode="keep", batch_size=None):
        if star_mode != "keep":
            raise ValueError("M1 only supports star_mode: keep")
        _check_batch(batch_size)
        self.name, self.unit = property, unit
        self.star_mode, self.batch_size = star_mode, batch_size


@register("predictor", "Mock")
class Mock(_Base):
    """Deterministic synthetic values, not a physical-property model."""

    def __init__(self, property="mock", **kw):
        super().__init__(property, **kw)

    def predict(self, smiles):
        return np.array([
            int.from_bytes(hashlib.sha256(f"{self.name}:{s}".encode()).digest()[:8], "big")
            / (2**64 - 1) for s in smiles
        ])


@register("predictor", "SAScore")
class SAScore(_Base):
    """Ertl & Schuffenhauer synthetic accessibility (RDKit contrib), 1 easy .. 10 hard."""

    def __init__(self, property="SA", **kw):
        super().__init__(property, **kw)
        from rdkit.Contrib.SA_Score import sascorer
        self._score = sascorer.calculateScore

    def predict(self, smiles):
        out = []
        for s in smiles:
            mol = Chem.MolFromSmiles(s)
            out.append(self._score(mol) if mol is not None else float("nan"))
        return np.array(out, dtype=float)


@register("predictor", "RDKitDescriptor")
class RDKitDescriptor(_Base):
    """Any descriptor in rdkit.Chem.Descriptors.descList, e.g. descriptor: MolWt."""

    def __init__(self, property, descriptor=None, **kw):
        super().__init__(property, **kw)
        table = dict(Descriptors.descList)
        key = descriptor or property
        if key not in table:
            raise ValueError(f"Unknown RDKit descriptor: {key}")
        self._fn = table[key]

    def predict(self, smiles):
        out = []
        for s in smiles:
            mol = Chem.MolFromSmiles(s)
            out.append(self._fn(mol) if mol is not None else float("nan"))
        return np.array(out, dtype=float)


@register("predictor", "Callable")
class Callable(_Base):
    """Wrap any Python callable ``fn(list[str]) -> array``; target: "module:attr"."""

    def __init__(self, property, target, params=None, **kw):
        super().__init__(property, **kw)
        module, attr = target.rsplit(":", 1)
        obj = getattr(import_module(module), attr)
        self._fn = obj(**(params or {})) if isinstance(obj, type) else obj

    def predict(self, smiles):
        return np.asarray(self._fn(list(smiles)), dtype=float)


@register("predictor", "Subprocess")
class Subprocess(_Base):
    """Run ``cmd``; write SMILES one per line to stdin, read one float per line from stdout."""

    def __init__(self, property, cmd, timeout=None, **kw):
        super().__init__(property, **kw)
        self.cmd, self.timeout = cmd, timeout

    def predict(self, smiles):
        result = subprocess.run(self.cmd, input="\n".join(smiles) + "\n", text=True,
                                capture_output=True, shell=isinstance(self.cmd, str),
                                timeout=self.timeout, check=True)
        values = [float(line) if line.strip() not in ("", "nan") else float("nan")
                  for line in result.stdout.strip().splitlines()]
        return np.array(values, dtype=float)


@register("predictor", "MMPolymer")
class MMPolymer(_Base):
    """Fine-tuned MMPolymer + AGMF surrogate (single model, k-fold, or stacking).

    Defaults to the built-in ``polyevo.surrogate.predictor`` module, keeping torch
    out of the GA core until this predictor is instantiated.
    """

    def __init__(self, property, checkpoint, module="polyevo.surrogate.predictor", device="cpu",
                 params=None, **kw):
        super().__init__(property, **kw)
        try:
            loader = import_module(module).load
        except (ImportError, AttributeError) as exc:
            raise ValueError(f"MMPolymer predictor needs importable '{module}.load'") from exc
        load_kw = dict(params or {})
        if self.batch_size is not None and "batch_size" not in load_kw:
            load_kw["batch_size"] = self.batch_size
        self._model = loader(checkpoint, device=device, property=property, **load_kw)

    def predict(self, smiles):
        return np.asarray(self._model.predict(list(smiles)), dtype=float)
