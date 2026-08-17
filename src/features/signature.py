"""Truncated path signatures implemented from scratch with pure NumPy.

No iisignature dependency — Chen's identity drives the recursion.

For a time-augmented 2D path (d=2) with truncation level N=4 the total
signature length is:

    sum_{k=0}^{N} d^k = 1 + 2 + 4 + 8 + 16 = 31

The signature is stored as a list ``sig[0..N]`` where ``sig[k]`` is an
ndarray of shape ``(d^k,)``.  Level 0 is always the scalar 1 (stored as
``array([1.0])``).

Indexing convention (0-indexed dimensions):
    Level 1: [e_0, e_1]
    Level 2: [e_00, e_01, e_10, e_11]   (row-major / lexicographic)
    Level k: all words of length k in alphabet {0, 1, ..., d-1}

Algorithm — Chen's identity:
    S(path_1 · path_2)^k = sum_{j=0}^{k} S(path_1)^j ⊗ S(path_2)^{k-j}

where ⊗ denotes the (flattened) outer product.

For a straight segment with increment delta ∈ R^d:
    S^k = delta^{⊗k} / k!
"""

from __future__ import annotations

import math
import numpy as np


# ---------------------------------------------------------------------------
# Low-level building blocks
# ---------------------------------------------------------------------------

def siglength(d: int, N: int) -> int:
    """Return the number of non-trivial signature elements at levels 1..N.

    Equal to ``sum_{k=1}^{N} d^k``.  The level-0 term (always 1) is not
    counted; the total feature dimension including level-0 is
    ``siglength(d, N) + 1`` (e.g. 31 for d=2, N=4).

    Parameters
    ----------
    d:
        Dimension of the path increments.
    N:
        Truncation level.

    Returns
    -------
    int
        Count of signature terms at levels 1..N (e.g. 30 for d=2, N=4).
    """
    if d == 1:
        return N  # sum_{k=1}^{N} 1 = N
    return (d ** (N + 1) - d) // (d - 1)


def tensor_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Flattened outer product of two 1-D arrays.

    For shapes ``(d^j,)`` and ``(d^(k-j),)`` returns shape ``(d^k,)``
    in row-major (lexicographic) order.

    Parameters
    ----------
    a, b:
        1-D NumPy arrays.

    Returns
    -------
    np.ndarray of shape ``(len(a) * len(b),)``.
    """
    return np.outer(a, b).ravel()


# ---------------------------------------------------------------------------
# Segment signature
# ---------------------------------------------------------------------------

def sig_seg(delta: np.ndarray, N: int) -> list[np.ndarray]:
    """Compute the truncated signature of a single straight segment.

    For a path travelling from 0 to delta in a straight line the k-th
    iterated integral is ``delta^{⊗k} / k!``.

    Parameters
    ----------
    delta:
        Increment vector of shape ``(d,)``.
    N:
        Truncation level.

    Returns
    -------
    list of length N+1 where element k has shape ``(d^k,)``.
    """
    sig: list[np.ndarray] = [np.array([1.0])]  # level 0
    power = np.array([1.0])                     # delta^{⊗0}
    for k in range(1, N + 1):
        power = tensor_product(power, delta)    # delta^{⊗k}
        sig.append(power / math.factorial(k))
    return sig


# ---------------------------------------------------------------------------
# Chen's concatenation product
# ---------------------------------------------------------------------------

def sig_compose(
    sig1: list[np.ndarray],
    sig2: list[np.ndarray],
    N: int,
) -> list[np.ndarray]:
    """Combine two signatures via Chen's identity.

    Given signatures ``sig1`` and ``sig2`` for paths ``P1`` and ``P2``,
    return the signature of the concatenated path ``P1 · P2``:

        result[k] = sum_{j=0}^{k} sig1[j] ⊗ sig2[k-j]

    Parameters
    ----------
    sig1, sig2:
        Truncated signatures as lists of N+1 arrays.
    N:
        Truncation level (length of each list should be N+1).

    Returns
    -------
    list of length N+1.
    """
    result: list[np.ndarray] = []
    for k in range(N + 1):
        lvl_k = np.zeros_like(sig1[k])
        for j in range(k + 1):
            lvl_k = lvl_k + tensor_product(sig1[j], sig2[k - j])
        result.append(lvl_k)
    return result


# ---------------------------------------------------------------------------
# Full path signature
# ---------------------------------------------------------------------------

def path_signature(path: np.ndarray, N: int) -> list[np.ndarray]:
    """Compute the truncated signature of a piecewise-linear path.

    Parameters
    ----------
    path:
        Array of shape ``(n_pts, d)``.  Each row is a point on the path.
    N:
        Truncation level.

    Returns
    -------
    list of length N+1 where element k has shape ``(d^k,)``.
    """
    d = path.shape[1]
    # Identity element for Chen's product: level-0 = 1, rest = 0
    sig: list[np.ndarray] = [np.array([1.0])] + [
        np.zeros(d ** k) for k in range(1, N + 1)
    ]
    for i in range(len(path) - 1):
        delta = path[i + 1] - path[i]
        seg = sig_seg(delta, N)
        sig = sig_compose(sig, seg, N)
    return sig


# ---------------------------------------------------------------------------
# Flattening helper
# ---------------------------------------------------------------------------

def sig_flatten(sig_list: list[np.ndarray]) -> np.ndarray:
    """Flatten a signature list into a single 1-D vector (level 0 first).

    Parameters
    ----------
    sig_list:
        List of N+1 arrays, element k has shape ``(d^k,)``.

    Returns
    -------
    np.ndarray of shape ``(siglength(d, N),)``.
    """
    return np.concatenate(sig_list)


# ---------------------------------------------------------------------------
# Prefix signatures for a single path
# ---------------------------------------------------------------------------

def prefix_signatures(path: np.ndarray, N: int) -> np.ndarray:
    """Compute truncated signatures for every prefix of a piecewise-linear path.

    For a path with K+1 points (K segments), returns K signature vectors —
    one for each prefix ending at point k+1 (k = 0, …, K-1):

        prefix_sigs[k] = sig(path[0 : k+2])   # k+2 points, k+1 segments

    Parameters
    ----------
    path:
        Array of shape ``(K+1, d)`` — the time-augmented path.
    N:
        Truncation level (default 4 for d=2 gives 31-dim vectors).

    Returns
    -------
    np.ndarray of shape ``(K, siglength(d, N))``.
        Row ``k`` is the flattened signature of the first ``k+2`` path points.
    """
    d = path.shape[1]
    K = len(path) - 1
    total_dim = siglength(d, N) + 1  # levels 0..N

    result = np.empty((K, total_dim), dtype=float)

    # Start from the identity element (single-point signature)
    sig: list[np.ndarray] = [np.array([1.0])] + [
        np.zeros(d ** k) for k in range(1, N + 1)
    ]

    for k in range(K):
        delta = path[k + 1] - path[k]
        seg = sig_seg(delta, N)
        sig = sig_compose(sig, seg, N)
        result[k] = sig_flatten(sig)

    return result


# ---------------------------------------------------------------------------
# Batch prefix signatures
# ---------------------------------------------------------------------------

def compute_all_prefix_signatures(
    paths: np.ndarray,
    N: int = 4,
) -> np.ndarray:
    """Compute truncated prefix signatures for a batch of paths.

    Parameters
    ----------
    paths:
        Array of shape ``(M, K+1, d)`` — M time-augmented paths, each with
        K+1 grid points.  For d=2 the columns are (time, value).
    N:
        Truncation level.  Default 4 gives 31-element vectors for d=2.

    Returns
    -------
    np.ndarray of shape ``(M, K+1, siglength(d, N))``.

    The time axis ``k`` runs from 0 to K:
        * ``k = 0``: single-point signature — always ``[1, 0, …, 0]``.
        * ``k >= 1``: signature of ``paths[m, 0:k+1, :]`` (k segments).
    """
    M, Kp1, d = paths.shape
    K = Kp1 - 1
    total_dim = siglength(d, N) + 1  # levels 0..N; equals 31 for d=2, N=4

    output = np.zeros((M, K + 1, total_dim), dtype=float)
    # k=0: single-point signature — level-0 component (index 0) = 1
    output[:, 0, 0] = 1.0

    for m in range(M):
        psigs = prefix_signatures(paths[m], N)  # shape (K, total_dim)
        output[m, 1:, :] = psigs

    return output


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Signature self-test ===")

    # ------------------------------------------------------------------
    # 1. siglength
    # ------------------------------------------------------------------
    assert siglength(2, 4) == 30, f"Expected 30, got {siglength(2, 4)}"
    assert siglength(2, 0) == 0   # no terms at levels 1..0
    assert siglength(2, 1) == 2   # level 1 only: 2 terms
    print("siglength ... OK")

    # ------------------------------------------------------------------
    # 2. sig_seg — axis-aligned increment [1, 0]
    # ------------------------------------------------------------------
    delta_e0 = np.array([1.0, 0.0])
    s = sig_seg(delta_e0, 4)
    assert len(s) == 5
    assert np.allclose(s[0], [1.0])
    assert np.allclose(s[1], [1.0, 0.0])
    # level 2: [1, 0, 0, 0]^⊗2 / 2! but [1,0]^⊗2 = [1,0,0,0] → /2 = [0.5,0,0,0]
    assert np.allclose(s[2], [0.5, 0.0, 0.0, 0.0])
    # level 3: /6 → [1/6, 0, 0, 0, 0, 0, 0, 0]
    assert np.allclose(s[3][0], 1.0 / 6.0)
    assert np.allclose(s[3][1:], 0.0)
    print("sig_seg [1,0] ... OK")

    # sig_seg for [1, 1]
    delta_11 = np.array([1.0, 1.0])
    s11 = sig_seg(delta_11, 2)
    assert np.allclose(s11[1], [1.0, 1.0])
    # level 2: outer([1,1],[1,1]).flatten() / 2 = [1,1,1,1]/2
    assert np.allclose(s11[2], [0.5, 0.5, 0.5, 0.5])
    print("sig_seg [1,1] ... OK")

    # ------------------------------------------------------------------
    # 3. sig_compose — concatenating two copies of [1,0] gives [2,0] segment
    # ------------------------------------------------------------------
    s1 = sig_seg(np.array([1.0, 0.0]), 4)
    composed = sig_compose(s1, s1, 4)
    # Level 1 should be [2, 0]
    assert np.allclose(composed[1], [2.0, 0.0])
    # Level 2: s1[0]⊗s1[2] + s1[1]⊗s1[1] + s1[2]⊗s1[0]
    # = 1*[0.5,0,0,0] + [1,0]⊗[1,0] + [0.5,0,0,0]*1
    # = [0.5,0,0,0] + [1,0,0,0] + [0.5,0,0,0] = [2,0,0,0]
    assert np.allclose(composed[2][0], 2.0)
    assert np.allclose(composed[2][1:], 0.0)
    print("sig_compose ... OK")

    # ------------------------------------------------------------------
    # 4. path_signature of a 2-point path equals sig_seg
    # ------------------------------------------------------------------
    path2 = np.array([[0.0, 0.0], [1.0, 0.5]])
    delta = path2[1] - path2[0]
    ps = path_signature(path2, 4)
    ss = sig_seg(delta, 4)
    for k in range(5):
        assert np.allclose(ps[k], ss[k]), f"Mismatch at level {k}"
    print("path_signature 2-pt == sig_seg ... OK")

    # ------------------------------------------------------------------
    # 5. prefix_signatures shape
    # ------------------------------------------------------------------
    rng = np.random.default_rng(0)
    K, d = 50, 2
    path_test = rng.standard_normal((K + 1, d))
    psigs = prefix_signatures(path_test, 4)
    assert psigs.shape == (K, 31), f"Expected ({K}, 31), got {psigs.shape}"  # 30+1 = 31
    # First row = sig of path[0:2]
    expected_first = sig_flatten(path_signature(path_test[:2], 4))
    assert np.allclose(psigs[0], expected_first)
    # Last row = sig of full path
    expected_last = sig_flatten(path_signature(path_test, 4))
    assert np.allclose(psigs[-1], expected_last)
    print("prefix_signatures shape & values ... OK")

    # ------------------------------------------------------------------
    # 6. compute_all_prefix_signatures shape and k=0 row
    # ------------------------------------------------------------------
    M_t = 5
    paths_batch = rng.standard_normal((M_t, K + 1, d))
    all_sigs = compute_all_prefix_signatures(paths_batch, N=4)
    assert all_sigs.shape == (M_t, K + 1, 31)
    # k=0 row: [1, 0, ..., 0]
    for m in range(M_t):
        assert all_sigs[m, 0, 0] == 1.0
        assert np.allclose(all_sigs[m, 0, 1:], 0.0)
    # k=1 row matches 2-point path signature
    for m in range(M_t):
        expected = sig_flatten(path_signature(paths_batch[m, :2], 4))
        assert np.allclose(all_sigs[m, 1], expected), \
            f"Path {m}: row 1 mismatch"
    print("compute_all_prefix_signatures ... OK")

    print("\nAll tests passed.")
