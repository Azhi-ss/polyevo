"""P-SMILES to 1D BPE token + 3D conformer featurization for MMPolymerModel."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import re
from typing import Optional

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.spatial.distance import cdist

from .model import AtomDictionary, DICT_PATH

RDLogger.DisableLog("rdApp.*")

_POLYMER_SMI_RE = re.compile(
    r"(\-?[0-9]+\.?[0-9]*|\[|\]|SELF|Li|Be|Na|Mg|Al|K|Ca|Co|Zn|Ga|Ge|As|Se|Sn|Te|"
    r"N|O|P|H|I|b|c|n|o|s|p|Br?|Cl?|Fe?|Ni?|Si?|\||\(|\)|\^|=|#|-|\+|\\|\/|@|\*|\.|\%|\$)"
)

_FALLBACK_TOKEN_RE = re.compile(
    r"(\[[^\]]+\]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])"
)


@lru_cache()
def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def _get_pairs(word: tuple[str, ...]) -> set[tuple[str, str]]:
    return {(word[i], word[i + 1]) for i in range(len(word) - 1)}


class PolymerSmilesTokenizer:
    """Byte-level BPE tokenizer with polymer SMILES regex matching pretrained MMPolymer (50265 vocab)."""

    def __init__(self, vocab_file: str | Path, merges_file: str | Path, max_len: int = 411, pad_to_max: bool = False):
        self.max_len = max_len
        self.pad_to_max = pad_to_max
        self.encoder: dict[str, int] = json.loads(Path(vocab_file).read_text(encoding="utf-8"))
        merges_lines = Path(merges_file).read_text(encoding="utf-8").split("\n")[1:-1]
        bpe_merges = [tuple(line.split()) for line in merges_lines if line.strip()]
        self.bpe_ranks = dict(zip(bpe_merges, range(len(bpe_merges))))
        self.byte_encoder = _bytes_to_unicode()
        self.cache: dict[str, str] = {}

        self.cls_id = self.encoder.get("<s>", 0)
        self.sep_id = self.encoder.get("</s>", 2)
        self.pad_id = self.encoder.get("<pad>", 1)
        self.unk_id = self.encoder.get("<unk>", 3)

    def _bpe(self, token: str) -> str:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token)
        pairs = _get_pairs(word)
        if not pairs:
            return token
        while True:
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                i = j
                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = _get_pairs(word)
        out = " ".join(word)
        self.cache[token] = out
        return out

    def __call__(self, smiles: str) -> tuple[np.ndarray, np.ndarray]:
        bpe_tokens: list[str] = []
        for tok in _POLYMER_SMI_RE.findall(str(smiles)):
            mapped = "".join(self.byte_encoder[b] for b in tok.encode("utf-8"))
            bpe_tokens.extend(self._bpe(mapped).split(" "))
        bpe_tokens = bpe_tokens[: self.max_len - 2]
        ids = [self.cls_id] + [self.encoder.get(t, self.unk_id) for t in bpe_tokens] + [self.sep_id]
        mask = [1] * len(ids)
        if self.pad_to_max and len(ids) < self.max_len:
            pad_n = self.max_len - len(ids)
            ids.extend([self.pad_id] * pad_n)
            mask.extend([0] * pad_n)
        return np.asarray(ids, dtype=np.int64), np.asarray(mask, dtype=np.int64)


class SimplePolymerTokenizer:
    """Lightweight fallback tokenizer for unit tests when no external BPE files are provided."""

    def __init__(self, max_len: int = 411):
        self.max_len = max_len
        base_tokens = [
            "<s>", "<pad>", "</s>", "<unk>", "*", "C", "c", "N", "n", "O", "o",
            "S", "s", "F", "Cl", "Br", "I", "P", "Si", "B", "(", ")", "[", "]",
            "=", "#", "-", "+", "/", "\\", "@", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        ]
        self.vocab = {tok: i for i, tok in enumerate(base_tokens)}

    def __call__(self, smiles: str) -> tuple[np.ndarray, np.ndarray]:
        tokens = _FALLBACK_TOKEN_RE.findall(smiles)[: self.max_len - 2]
        ids = [0] + [self.vocab.get(t, 3) for t in tokens] + [2]
        mask = [1] * len(ids)
        return np.asarray(ids, dtype=np.int64), np.asarray(mask, dtype=np.int64)


def _smi_to_coords(smiles: str, seed: int = 42, remove_hydrogen: bool = True):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    mol = AllChem.AddHs(mol)
    atoms = np.array([atom.GetSymbol() for atom in mol.GetAtoms()])

    # Star substitution: replace '*' atomic num with cross-end neighbor for realistic conformer geometry
    star_ids = [i for i, sym in enumerate(atoms) if sym == "*"]
    if len(star_ids) == 2:
        n0 = [n.GetIdx() for n in mol.GetAtomWithIdx(star_ids[0]).GetNeighbors()]
        n1 = [n.GetIdx() for n in mol.GetAtomWithIdx(star_ids[1]).GetNeighbors()]
        if n0 and n1:
            mol.GetAtomWithIdx(star_ids[0]).SetAtomicNum(mol.GetAtomWithIdx(n1[0]).GetAtomicNum())
            mol.GetAtomWithIdx(star_ids[1]).SetAtomicNum(mol.GetAtomWithIdx(n0[0]).GetAtomicNum())
            atoms[star_ids[0]] = "*"
            atoms[star_ids[1]] = "*"

    try:
        res = AllChem.EmbedMolecule(mol, randomSeed=seed)
        if res == 0:
            try:
                AllChem.MMFFOptimizeMolecule(mol)
            except Exception:
                pass
            coords = mol.GetConformer().GetPositions().astype(np.float32)
        else:
            AllChem.Compute2DCoords(mol)
            coords = mol.GetConformer().GetPositions().astype(np.float32)
    except Exception:
        try:
            AllChem.Compute2DCoords(mol)
            coords = mol.GetConformer().GetPositions().astype(np.float32)
        except Exception:
            coords = np.zeros((len(atoms), 3), dtype=np.float32)

    if remove_hydrogen:
        keep = atoms != "H"
        if keep.any():
            atoms = atoms[keep]
            coords = coords[keep]
    return atoms, coords


def _worker_coords(args: tuple[str, int, bool]):
    smi, seed, remove_h = args
    return _smi_to_coords(smi, seed=seed, remove_hydrogen=remove_h)


class PolymerFeaturizer:
    """Convert polymer repeat-unit P-SMILES into 3D + 1D inputs for MMPolymerModel."""

    def __init__(
        self,
        tokenizer_path: Optional[str | Path] = None,
        dict_path: str | Path = DICT_PATH,
        max_atoms: int = 256,
        max_len: int = 411,
        seed: int = 42,
        remove_hydrogen: bool = True,
    ):
        self.dictionary = AtomDictionary.load(dict_path)
        self.dictionary.add_symbol("[MASK]")
        self.max_atoms = max_atoms
        self.max_len = max_len
        self.seed = seed
        self.remove_hydrogen = remove_hydrogen
        self.tokenizer_path = str(tokenizer_path) if tokenizer_path is not None else None

        if tokenizer_path is not None:
            tpath = Path(tokenizer_path)
            vocab_f = tpath / "vocab.json" if tpath.is_dir() else tpath
            merges_f = tpath / "merges.txt" if tpath.is_dir() else tpath.with_name("merges.txt")
            if vocab_f.is_file() and merges_f.is_file():
                self._bpe_tokenizer = PolymerSmilesTokenizer(vocab_f, merges_f, max_len=max_len)
                self._hf_tokenizer = None
                self._fallback_tokenizer = None
            else:
                from transformers import AutoTokenizer

                self._hf_tokenizer = AutoTokenizer.from_pretrained(str(tpath))
                self._bpe_tokenizer = None
                self._fallback_tokenizer = None
        else:
            self._bpe_tokenizer = None
            self._hf_tokenizer = None
            self._fallback_tokenizer = SimplePolymerTokenizer(max_len=max_len)

    def _pack(self, smiles: str, atoms: np.ndarray, coords: np.ndarray) -> dict[str, np.ndarray]:
        if len(atoms) > self.max_atoms:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(len(atoms), self.max_atoms, replace=False)
            atoms = atoms[idx]
            coords = coords[idx]

        src_tokens = np.array(
            [self.dictionary.bos()] + [self.dictionary.index(a) for a in atoms] + [self.dictionary.eos()],
            dtype=np.int64,
        )
        centered = coords - coords.mean(axis=0, keepdims=True)
        src_coord = np.concatenate(
            [np.zeros((1, 3), dtype=np.float32), centered, np.zeros((1, 3), dtype=np.float32)],
            axis=0,
        )
        src_distance = cdist(src_coord, src_coord).astype(np.float32)
        src_edge_type = (src_tokens[:, None] * len(self.dictionary) + src_tokens[None, :]).astype(np.int64)

        if self._bpe_tokenizer is not None:
            src_input_ids, src_attention_mask = self._bpe_tokenizer(str(smiles))
        elif self._hf_tokenizer is not None:
            enc = self._hf_tokenizer(
                str(smiles),
                add_special_tokens=True,
                max_length=self.max_len,
                truncation=True,
                return_attention_mask=True,
                return_tensors="np",
            )
            src_input_ids = enc["input_ids"][0].astype(np.int64)
            src_attention_mask = enc["attention_mask"][0].astype(np.int64)
        else:
            src_input_ids, src_attention_mask = self._fallback_tokenizer(str(smiles))

        return {
            "src_tokens": src_tokens,
            "src_distance": src_distance,
            "src_coord": src_coord,
            "src_edge_type": src_edge_type,
            "src_input_ids": src_input_ids,
            "src_attention_mask": src_attention_mask,
        }

    def featurize_one(self, smiles: str) -> dict[str, np.ndarray]:
        atoms, coords = _smi_to_coords(smiles, seed=self.seed, remove_hydrogen=self.remove_hydrogen)
        return self._pack(smiles, atoms, coords)

    def transform(self, smiles_list: list[str], n_jobs: int = 1) -> list[dict[str, np.ndarray]]:
        if n_jobs == 1 or len(smiles_list) < 32:
            return [self.featurize_one(s) for s in smiles_list]
        workers = min(n_jobs if n_jobs > 0 else (os.cpu_count() or 4), 16)
        tasks = [(s, self.seed, self.remove_hydrogen) for s in smiles_list]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            geom = list(pool.map(_worker_coords, tasks, chunksize=32))
        return [self._pack(s, atoms, coords) for s, (atoms, coords) in zip(smiles_list, geom)]
