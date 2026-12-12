"""Retrieval metrics and measures of how similar two embedding clouds are."""
import numpy as np


# ---- retrieval ------------------------------------------------------------------
def search(queries, store, k):
    """queries (nq, d), store (nd, d), both unit-length rows -> (indices, scores), each (nq, k)."""
    k = min(k, store.shape[0])
    similarities = queries @ store.T  # dot product of unit vectors = cosine
    order = np.argsort(-similarities, axis=1, kind="stable")[:, :k]
    return order, np.take_along_axis(similarities, order, axis=1).astype(np.float32)


def recall_at_k(ranked_ids, qrels, query_ids, k):
    """Mean over queries of |top k ∩ relevant| / |relevant|; a query without judgments scores 0."""
    return float(np.mean(per_query_recall(ranked_ids, qrels, query_ids, k)))


def per_query_recall(ranked_ids, qrels, query_ids, k):
    out = []
    for ids, qid in zip(ranked_ids, query_ids):
        gold = qrels.get(qid)
        out.append(len(set(ids[:k]) & gold) / len(gold) if gold else 0.0)
    return np.array(out)


def ndcg_at_k(ranked_ids, qrels, query_ids, k):
    """Mean binary-relevance nDCG@k; the ideal ranking holds min(|relevant|, k) documents."""
    return float(np.mean(per_query_ndcg(ranked_ids, qrels, query_ids, k)))


def per_query_ndcg(ranked_ids, qrels, query_ids, k):
    out = []
    for ids, qid in zip(ranked_ids, query_ids):
        gold = qrels.get(qid)
        if not gold:
            out.append(0.0)
            continue
        dcg = sum(1 / np.log2(pos + 2) for pos, doc in enumerate(ids[:k]) if doc in gold)
        idcg = sum(1 / np.log2(pos + 2) for pos in range(min(len(gold), k)))
        out.append(dcg / idcg)
    return np.array(out)


def ranked_ids(query_vectors, store, doc_ids, k=10):
    """Top-k document ids per query."""
    idxs, _ = search(query_vectors, store, k)
    return [[doc_ids[i] for i in row] for row in idxs]


def evaluate(query_vectors, store, doc_ids, query_ids, qrels, k=10):
    """{"recall": ..., "ndcg": ...} at k for a set of query vectors against a document store."""
    ranked = ranked_ids(query_vectors, store, doc_ids, k)
    return {"recall": recall_at_k(ranked, qrels, query_ids, k),
            "ndcg": ndcg_at_k(ranked, qrels, query_ids, k)}


def gold_rank(query_vector, store, doc_ids, gold):
    """1-based rank of the best-ranked relevant document (None if the query has no gold)."""
    order = np.argsort(-(store @ query_vector), kind="stable")
    for rank, i in enumerate(order, start=1):
        if doc_ids[i] in gold:
            return rank
    return None


# ---- shape of a cloud ------------------------------------------------------------
def covariance_spectrum(vectors):
    """(n, d) -> (d,), descending, sums to 1: share of the spread on each principal axis."""
    centred = vectors - vectors.mean(axis=0)
    eigenvalues = np.clip(np.linalg.eigvalsh(centred.T @ centred / len(centred))[::-1], 0, None)
    return eigenvalues / eigenvalues.sum()


def effective_rank(spectrum):
    """Exponential of the spectrum's entropy: roughly how many axes carry weight."""
    p = spectrum[spectrum > 0]
    return float(np.exp(-np.sum(p * np.log(p))))


def spectrum_divergence(a, b):
    """Jensen-Shannon divergence (base 2) between two spectra: 0 identical, 1 no overlap."""
    m = 0.5 * (a + b)
    kl = lambda p: float(np.sum(p[p > 0] * np.log2(p[p > 0] / m[p > 0])))
    return 0.5 * kl(a) + 0.5 * kl(b)


def total_variance(vectors):
    """Mean squared distance to the centre: the overall size of the cloud (the spectrum hides it)."""
    c = vectors - vectors.mean(axis=0)
    return float((c ** 2).sum(axis=1).mean())


def centred_cosine(source, target, rotation, source_mean=None, target_mean=None):
    """Per-text cosine between the rotated, centred source vector and the centred target vector.

    No mean term: this is the part of the agreement that is about shape, not about the
    offset both clouds share.
    """
    p = (source - (rotation.source_mean if source_mean is None else source_mean)) @ rotation.matrix
    t = target - (rotation.target_mean if target_mean is None else target_mean)
    return (p * t).sum(1) / np.linalg.norm(p, axis=1) / np.linalg.norm(t, axis=1)


def radius_correlation(source, target):
    """Correlation, over texts, of the distance to the own centre in both clouds.

    An exact orthogonal map plus one global scale would give 1.0.
    """
    ra = np.linalg.norm(source - source.mean(0), axis=1)
    rb = np.linalg.norm(target - target.mean(0), axis=1)
    return float(np.corrcoef(ra, rb)[0, 1])


def mutual_knn(a, b, k=10):
    """Mean share of a text's k nearest neighbours (centred cosine) that both spaces agree on.

    a, b: (n, d), same texts in two spaces. Chance level is k / (n - 1).
    """
    def knn(x):
        x = x - x.mean(0)
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        s = x @ x.T
        np.fill_diagonal(s, -np.inf)
        return np.argsort(-s, axis=1)[:, :k]
    ka, kb = knn(a), knn(b)
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(ka, kb)]))


def pairwise_cosine(store, idx, centre):
    """Cosine table of store[idx]; with centre=True the store's own mean is subtracted first."""
    x = store[idx] - store.mean(axis=0) if centre else store[idx]
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    return x @ x.T


# ---- top-1 retrieval for the rotation notebook ----------------------------------
_MIN_NORM = 1e-12


def normalize_rows(matrix, name="matrix"):
    norms = np.linalg.norm(matrix, axis=1)
    bad_rows = np.flatnonzero(~(norms >= _MIN_NORM))
    if bad_rows.size:
        raise ValueError(f"{name} has near-zero or non-finite norm in row(s) {bad_rows.tolist()}")
    return matrix / norms[:, np.newaxis]


def top1_nearest(queries, store):
    similarities = normalize_rows(queries, name="queries") @ normalize_rows(store, name="store").T
    return similarities.argmax(axis=1)


def retrieval_accuracy(queries, store, true_indices):
    true_indices = np.asarray(true_indices)
    if len(true_indices) != len(queries):
        raise ValueError(f"true_indices has {len(true_indices)} entries but queries has {len(queries)} rows")
    return float(np.mean(top1_nearest(queries, store) == true_indices))
