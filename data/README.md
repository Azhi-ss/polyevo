# PolyEvo Curated Datasets

Single canonical source of truth for the GA-MMPolymer training datasets and BRICS fragment library.

| File | Rows | Columns | SHA256 (prefix) | Description |
| --- | ---: | --- | --- | --- |
| `tg.csv` | 7,586 | `psmiles`, `Tg_C` | `6d07a7eb238d` | Clean linear homopolymer experimental $T_g$ (°C) from PoLyInfo; 100% RDKit-valid, canonicalized, exactly two monovalent `*` attachment points, 0 mixtures, 0 canonical duplicates (excluded 162 unverified Excel polyphosphazene rows and 1 disconnected mixture). |
| `eps_r.csv` | 1,075 | `psmiles`, `eps_r_300K` | `f59a9c7565f4` | Clean RadonPy-computed static relative permittivity $\varepsilon_r$ at 300 K (P1070 set); 100% RDKit-valid, canonicalized, exactly two monovalent `*` attachment points, 0 mixtures, 0 canonical duplicates. |
| `library.parquet` | 4,281 | BRICS fragment schema | `355c431c85f9` | Curated polymer BRICS fragment library used by `presets/ga_mmpolymer.yaml`. |

Notes:
- Stereoisomers (e.g., *cis*/*trans* double-bond isomers) are retained as distinct canonical isomeric P-SMILES entries because their physical $T_g$ and $\varepsilon_r$ differ substantially.
