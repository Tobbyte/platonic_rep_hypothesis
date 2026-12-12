"""BEIR corpora, the fit/eval leak check and the registry of texts that get embedded.

Row-vector convention everywhere: an (n, d) array is n stacked vectors.
"""
import hashlib
import os
import random
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# Datasets that are not in the user's own HF cache are downloaded here, inside the project.
LOCAL_HF_DATASETS = ROOT / "data" / "hf_datasets"


def join_title_text(title, text):
    """BEIR stores title and text separately; join them with a blank line."""
    title, text = title.strip(), text.strip()
    return f"{title}\n\n{text}" if title else text


_DASHES = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2212"})


def fingerprint(text):
    """SHA-1 of the normalised text, to detect duplicate texts.

    Normalised means: Unicode NFKC, typographic dashes turned into "-", case-folded,
    whitespace collapsed. The same PubMed abstract appears as "Aims ... CI –6.2" in one
    corpus and "AIMS ... CI -6.2" in another.
    """
    folded = unicodedata.normalize("NFKC", text).translate(_DASHES).casefold()
    return hashlib.sha1(" ".join(folded.split()).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EvalCorpus:
    doc_ids: list
    doc_texts: list
    query_ids: list
    query_texts: list
    qrels: dict  # query id -> set of relevant document ids


@dataclass(frozen=True)
class FitCorpus:
    doc_ids: list
    doc_texts: list


def _load(*args, local=False):
    from datasets import load_dataset
    if local:
        LOCAL_HF_DATASETS.mkdir(parents=True, exist_ok=True)
        return load_dataset(*args, cache_dir=str(LOCAL_HF_DATASETS))
    return load_dataset(*args)


def load_scifact(split="test"):
    """scifact documents plus the claims judged in `split` ("test" or "train") and their qrels.

    The test claims are the evaluation; the train claims are a development split that
    is only used to choose recipe parameters.
    """
    corpus = _load("BeIR/scifact", "corpus")["corpus"]
    queries = _load("BeIR/scifact", "queries")["queries"]
    qrels = _load("BeIR/scifact-qrels")[split]
    doc_texts = [join_title_text(t, x) for t, x in zip(corpus["title"], corpus["text"])]
    qrels_map = {}
    for qid, did, score in zip(qrels["query-id"], qrels["corpus-id"], qrels["score"]):
        if score > 0:  # BEIR convention: score > 0 means relevant
            qrels_map.setdefault(str(qid), set()).add(str(did))
    query_text = {
        qid: join_title_text(t, x)
        for qid, t, x in zip(queries["_id"], queries["title"], queries["text"])
    }
    query_ids = list(qrels_map)
    return EvalCorpus(list(corpus["_id"]), doc_texts, query_ids,
                      [query_text[q] for q in query_ids], qrels_map)


def _nfcorpus_text_by_id():
    corpus = _load("BeIR/nfcorpus", "corpus")["corpus"]
    return {
        i: join_title_text(t, x)
        for i, t, x in zip(corpus["_id"], corpus["title"], corpus["text"])
    }


def load_nfcorpus_docs(n, seed, exclude_texts):
    """Up to n nfcorpus documents, sampled by seed, minus excluded and duplicate texts."""
    text_by_id = _nfcorpus_text_by_id()
    seen = {fingerprint(t) for t in exclude_texts}
    doc_ids, doc_texts = [], []
    for doc_id in random.Random(seed).sample(sorted(text_by_id), n):
        fp = fingerprint(text_by_id[doc_id])
        if fp in seen:
            continue
        seen.add(fp)
        doc_ids.append(doc_id)
        doc_texts.append(text_by_id[doc_id])
    return FitCorpus(doc_ids, doc_texts)


def load_nfcorpus_queries(exclude_texts=()):
    """nfcorpus queries (short texts), minus anything that also occurs in `exclude_texts`.

    nfcorpus queries are not in the default HF cache of this machine; they are downloaded
    into data/hf_datasets/ on first use.
    """
    queries = _load("BeIR/nfcorpus", "queries", local=True)["queries"]
    seen = {fingerprint(t) for t in exclude_texts}
    ids, texts = [], []
    for qid, t, x in zip(queries["_id"], queries["title"], queries["text"]):
        text = join_title_text(t, x)
        fp = fingerprint(text)
        if fp in seen:
            continue
        seen.add(fp)
        ids.append(qid)
        texts.append(text)
    return FitCorpus(ids, texts)


def assert_no_leak(fit, eval_corpus):
    """Raise if a fit document's id or text also occurs among the eval documents or queries."""
    shared_ids = set(fit.doc_ids) & (set(eval_corpus.doc_ids) | set(eval_corpus.query_ids))
    eval_prints = {fingerprint(t) for t in eval_corpus.doc_texts + eval_corpus.query_texts}
    shared_texts = {fingerprint(t) for t in fit.doc_texts} & eval_prints
    if shared_ids or shared_texts:
        raise ValueError(
            f"fit/eval leak: {len(shared_ids)} shared id(s), {len(shared_texts)} shared text(s)"
        )


def near_duplicates(fit_vectors, eval_vectors, threshold=0.98):
    """Indices (fit_i, eval_j, cosine) of fit/eval pairs whose unit vectors have cosine >= threshold.

    Catches what the exact-text check cannot: reformatted or lightly edited copies.
    """
    import numpy as np
    sim = fit_vectors @ eval_vectors.T
    rows, cols = np.nonzero(sim >= threshold)
    return [(int(i), int(j), float(sim[i, j])) for i, j in zip(rows, cols)]


# ---- registry of everything that gets embedded ---------------------------------------
# name -> (loader returning a list of texts, kind). kind decides where a query prefix applies.
def _eval_texts():
    sf = load_scifact("test")
    return sf.doc_texts + sf.query_texts


def text_set(name):
    """Return (texts, kind) for a named text set."""
    if name == "scifact_docs":
        return load_scifact("test").doc_texts, "doc"
    if name == "scifact_test_queries":
        return load_scifact("test").query_texts, "query"
    if name == "scifact_train_queries":
        return load_scifact("train").query_texts, "query"
    if name == "nfcorpus_docs":
        n = len(_nfcorpus_text_by_id())
        return load_nfcorpus_docs(n, 0, _eval_texts()).doc_texts, "doc"
    if name == "nfcorpus_queries":
        return load_nfcorpus_queries(_eval_texts()).doc_texts, "query"
    raise KeyError(name)


TEXT_SETS = ["scifact_docs", "scifact_test_queries", "scifact_train_queries",
             "nfcorpus_docs", "nfcorpus_queries"]


def train_test_split_indices(n, test_size, seed):
    """Sorted (train_idx, test_idx) of a seeded random split of range(n)."""
    if test_size >= n:
        raise ValueError(f"test_size ({test_size}) must be smaller than n ({n})")
    permutation = np.random.RandomState(seed).permutation(n)
    return np.sort(permutation[test_size:]), np.sort(permutation[:test_size])
