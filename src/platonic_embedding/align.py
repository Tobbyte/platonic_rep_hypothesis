"""Orthogonal alignment between two embedding spaces (row-vector convention, vectors @ R)."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import ortho_group

from .data import train_test_split_indices
from .metrics import retrieval_accuracy


def l2_normalise(matrix):
    """(n, d) -> (n, d) float32, every row scaled to length 1."""
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1)
    if (norms < 1e-12).any():
        raise ValueError("zero vector cannot be normalised")
    return matrix / norms[:, None]


@dataclass(frozen=True)
class Rotation:
    """A map v -> scale * (v - source_mean) @ matrix + mean_weight * target_mean.

    matrix (d, d) is orthogonal (det +-1); source_mean, target_mean (d,) are the centres of
    the two clouds. With the defaults (scale 1, mean_weight 1) this is the plain recipe:
    centre, turn, move to the target centre.
    """
    matrix: np.ndarray
    source_mean: np.ndarray
    target_mean: np.ndarray
    scale: float = 1.0
    mean_weight: float = 1.0


def fit_rotation(source, target, proper=False):
    """source, target: (n, d), matched row for row.

    Centre both clouds on their own mean, then find the orthogonal map that best lays the
    source onto the target (orthogonal Procrustes, closed form, minimising
    ||source_centred @ R - target_centred||_F). With proper=True the map is restricted to
    determinant +1, i.e. a true rotation without reflection.
    """
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    a, b = source - source_mean, target - target_mean
    if not proper:
        matrix, _ = orthogonal_procrustes(a, b)
    else:
        u, _, vt = np.linalg.svd(a.T.astype(np.float64) @ b.astype(np.float64))
        flip = np.ones(len(u))
        flip[-1] = np.sign(np.linalg.det(u @ vt))
        matrix = ((u * flip) @ vt).astype(np.float32)
    return Rotation(matrix, source_mean, target_mean)


def procrustes_scale(source, target, rotation):
    """Least-squares global scale s minimising ||s * source_c @ R - target_c||_F."""
    a, b = source - rotation.source_mean, target - rotation.target_mean
    return float((a @ rotation.matrix * b).sum() / (a ** 2).sum())


def apply_rotation(vectors, rotation):
    """(n, d) -> (n, d) float32, unit-length rows.

    Subtract the source mean, turn by R (times `scale`), add `mean_weight` times the target
    mean, then rescale every row back to length 1.
    """
    out = rotation.scale * ((vectors - rotation.source_mean) @ rotation.matrix)
    return l2_normalise(out + rotation.mean_weight * rotation.target_mean)


def inverse(rotation):
    """The same recipe in the other direction: transpose, means swapped, scale inverted, mean weight kept.

    The exact way back only for mean_weight = 1; otherwise the weight applies to the new target mean.
    """
    return Rotation(rotation.matrix.T, rotation.target_mean, rotation.source_mean,
                    1.0 / rotation.scale, rotation.mean_weight)


def with_params(rotation, **kwargs):
    return replace(rotation, **kwargs)


def random_like(rotation, seed):
    """A random orthogonal map with the same centring, shift, scale and weight as `rotation`."""
    return replace(rotation, matrix=ortho_group.rvs(rotation.matrix.shape[0], random_state=seed))


def shift_only(rotation):
    """No rotation, only the same centring and shift as `rotation`."""
    return replace(rotation, matrix=np.eye(rotation.matrix.shape[0], dtype=np.float32))


def shuffled_pair_rotation(source, target, seed):
    """Fit on mismatched pairs: same freedom as a real fit, but no pair information."""
    perm = np.random.default_rng(seed).permutation(len(source))
    return fit_rotation(source, target[perm])


class SubspaceAligner:
    """Maps one embedding space into another through a shared k-dimensional detour.

    Each side is reduced to its k top principal directions (fit on the training rows only), the two
    k-dimensional point clouds are aligned with a proper rotation, and the result is lifted back into
    the target model's full space. The models may differ in dimensionality; k must be well below the
    number of training rows so the rotation is actually determined by the data.
    """

    def __init__(self, k):
        self.k = k

    @staticmethod
    def _top_directions(X, k):
        mean = X.mean(axis=0)
        _, _, Vt = np.linalg.svd(X - mean, full_matrices=False)
        return mean, Vt[:k]

    def fit(self, X, Y):
        if len(X) != len(Y):
            raise ValueError(f"X has {len(X)} rows but Y has {len(Y)}")
        if self.k >= len(X):
            raise ValueError(f"k ({self.k}) must be smaller than the number of training rows ({len(X)})")
        self.x_mean, self.x_dirs = self._top_directions(X, self.k)
        self.y_mean, self.y_dirs = self._top_directions(Y, self.k)
        Zx = (X - self.x_mean) @ self.x_dirs.T
        Zy = (Y - self.y_mean) @ self.y_dirs.T
        self.R = fit_rotation(Zx, Zy, proper=True).matrix
        rotated = Zx @ self.R
        # One global factor that gives the rotated cloud the target's overall spread. For display
        # only; cosine retrieval is blind to it. (A least-squares factor would shrink the cloud
        # towards the origin whenever the alignment is imperfect, which is not what we want to show.)
        self.scale = float(np.sqrt(np.sum(Zy**2) / np.sum(rotated**2)))
        return self

    def rotate_to_target_coords(self, X, scaled=False):
        """Rows of X (source space) -> k-dimensional coordinates in the target's own top-k basis.

        scaled=True also applies one global factor (fit on the training rows) so that the clouds have the
        same overall spread when plotted. Models differ in overall vector length, which a rotation
        cannot absorb; the factor changes no cosine, hence no retrieval result.
        """
        coords = (X - self.x_mean) @ self.x_dirs.T @ self.R
        return coords * self.scale if scaled else coords

    def target_coords(self, Y):
        """Rows of Y (target space) -> k-dimensional coordinates in the target's own top-k basis."""
        return (Y - self.y_mean) @ self.y_dirs.T

    def to_target(self, X):
        """Rows of X (source space) -> vectors in the target model's full space."""
        return self.rotate_to_target_coords(X) @ self.y_dirs + self.y_mean


def heldout_retrieval(src, dst, k, seed, store="full", shuffle_pairs=False, test_size=250):
    """Top-1 accuracy of finding a held-out word in the target store from the source model's vector.

    The aligner sees only the training words. store="full": candidates are the target model's real
    full-dimensional vectors (strict). store="reduced": candidates are those vectors seen through
    the target's top-k directions (lenient). In both cases vectors are centered with the target's
    training-word mean before the cosine is taken: without it, anisotropic models such as GloVe
    share a large common offset and the nearest neighbour collapses onto a single "hub" word.
    shuffle_pairs=True pairs the training words wrongly on purpose: the null that keeps both models'
    real structure but destroys the correspondence between them.
    """
    stores = ("full", "reduced")
    if store not in stores:
        raise ValueError(f"store must be one of {stores}, got {store!r}")
    train_idx, test_idx = train_test_split_indices(len(src), test_size=test_size, seed=seed)
    dst_train = dst[train_idx]
    if shuffle_pairs:
        dst_train = dst_train[np.random.default_rng(seed).permutation(len(train_idx))]
    aligner = SubspaceAligner(k).fit(src[train_idx], dst_train)
    truth = np.arange(len(test_idx))
    if store == "full":
        queries = aligner.rotate_to_target_coords(src[test_idx]) @ aligner.y_dirs
        return retrieval_accuracy(queries, dst[test_idx] - aligner.y_mean, truth)
    return retrieval_accuracy(
        aligner.rotate_to_target_coords(src[test_idx]), aligner.target_coords(dst[test_idx]), truth
    )
