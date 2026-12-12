# platonic-embedding

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tobbyte/platonic_rep_hypothesis/blob/main/notebooks/platonic_embedding_exploration.ipynb)

Do two independently trained sentence-embedding models arrive at the
same geometry, up to a rotation? And if so — can you hand one model's
query vector to the *other* model's vector store and still retrieve the
right documents?

The notebook [`notebooks/platonic_embedding_exploration.ipynb`](notebooks/platonic_embedding_exploration.ipynb)
tests this on two 768-dimensional models with unrelated coordinate systems, and on a second, related pair as contrast. The idea is borrowed from
[Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
(Hazy Research, Nov 2026), which fits a closed-form rotation plus one global scale between
LLM hidden states. Here it is applied to finished sentence embeddings and judged by document
retrieval. It is a smaller, separate question, not a reproduction.

## Setup of the experiment

| | |
|---|---|
| Model A | `sentence-transformers/all-mpnet-base-v2` (768-d, truncates at 384 word pieces) |
| Model B | `BAAI/bge-base-en-v1.5` (768-d, truncates at 512 word pieces, no query prefix) |
| Second pair | `all-MiniLM-L6-v2` and `bge-small-en-v1.5` (384-d), the contrast case with partly aligned axes |
| Fit data | 894 pairs from a seeded sample of BEIR `nfcorpus` (99 held out); short `nfcorpus` queries in one section |
| Eval data | BEIR `scifact`: 5,183 documents, 300 test claims |
| Development data | 809 `scifact` train claims, used only to choose the mean weight ρ and a ridge strength |
| Map | orthogonal Procrustes on mean-centred vectors; query transfer is `(q − μ_src) · R + ρ · μ_tgt`, then L2-normalised (ρ = 1 is the plain recipe) |
| Metric | Recall@10 and nDCG@10 against the target model's own store |

Fit and eval texts never overlap: checked by id, by a fingerprint that folds case, whitespace and
dashes, and by embedding similarity.

## Result

Recall@10 on the scifact test claims; brackets are 95% bootstrap intervals over queries.

| | native (ceiling) | rotated, plain (ρ = 1) | rotated, ρ chosen on development claims | raw (no map) | random / shuffled-pair fit |
|---|---|---|---|---|---|
| A → B | 0.866 [0.826, 0.901] | 0.672 [0.616, 0.725] (78%) | 0.675 (78%) | 0.000 | ≤ 0.007 |
| B → A | 0.790 [0.744, 0.834] | 0.538 [0.481, 0.595] (68%) | 0.654 (83%) | 0.003 | ≤ 0.001 |

A single fitted orthogonal map carries most of the retrieval signal from one model into the other's
store, although the two coordinate systems are unrelated before fitting (every control is at zero), and stays
clearly below the target's own ceiling. nDCG@10 falls further (70% / 61% of native with the plain recipe): relevant
documents are found but ranked lower. With all of `nfcorpus` as fit data (plain recipe) the figures are 79% and 80%,
with abstracts plus short queries 81% and 88%.

## How far the result carries

- **Shared axes are not needed.** The second pair (MiniLM-L6, bge-small) has partly aligned axes before any fitting:
  unmapped vectors already reach 39% / 28% of native, probably through a shared ancestor (untested). After the map it
  reaches 82% / 75% (86% / 85% fitted on all of `nfcorpus`), several points above the unrelated main pair (78% / 68%,
  79% / 80%). Shared axes and the smaller dimension (384 against 768 for the same fit pairs) are not separated.
- **Unrelated coordinates are not independent models.** All four models are English sentence encoders trained on public
  text pairs; the notebook cannot separate convergence from shared training material.
- **The recipe has a parameter besides the rotation.** The added target mean acts as a document prior; its weight ρ
  decides the result and wants a different value per direction (A → B falls from 0.67 to 0.58 without it, B → A improves).
  With ρ chosen on development claims the directions reach 78% and 83%; whether the asymmetry of the plain recipe comes
  from the recipe or the geometry is not separated.
- **"Same shape" is strong but not exact.** Shape-only (centred) cosine 0.56 on scifact (0.64 held-out, 0.81 on the fit
  pairs); nearest-neighbour agreement 0.56; per-document radii correlate at 0.67.
- **Checked on the second pair only:** equalising truncation length never raises the transferred fraction (68–81%; one
  drop, B → A at 512, is not settled by one fit); bge's query prefix lowers B's own score slightly.
- **Noise:** 894 fit pairs for 768 dimensions overfit, so the headline figures are on the low side (B → A 68% → 80% with the whole pool); one fit sample moves Recall@10 by about ±0.02 at 1,000 pairs.

## Repository layout

```
notebooks/platonic_embedding_exploration.ipynb   the experiment, run top to bottom
src/platonic_embedding/                          data + leak check, embedding cache, alignment, metrics + retrieval
data/cache/                                      embedding cache (in git, so the notebook runs without the models)
requirements.txt                                 dependencies of the notebook
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # developed on Python 3.15
jupyter lab notebooks/platonic_embedding_exploration.ipynb
```

The notebook reads embeddings from `data/cache/` and the BEIR datasets `scifact`, `scifact-qrels`, `nfcorpus`
(downloaded by `datasets`). It encodes nothing and does not need the models.

### Google Colab

The badge at the top of the notebook opens it in Colab. The first code cell under "Setup" clones this repo
(with `data/cache/`) into `/content`, so no model is downloaded and nothing is embedded; Colab's preinstalled
packages are enough. Expect small differences in the sampled-subset tables and in the sign of `det(R)` (the
fit is rank-deficient at small n, so the result depends on the LAPACK build).

### The embedding cache

`data/cache/manifest.json` (and one per regime folder) records, per model, the pinned revision, truncation
length and library versions the vectors were made with. The build script is not part of this repository.
