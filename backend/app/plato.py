"""
plato.py — "Plato's Key": carry one model's representations into another's
with a single rotation plus one global scale, fit in closed form.

Reference: V. Cheng, J. Liu, M. Yau, C. Ré, "Plato's Key", Hazy Research blog,
2026-11-25 (hazyresearch.stanford.edu/blog/2026-11-25-platos-key). They show
that the residual-stream "key" at a subject token in one LLM, mapped by an
orthogonal Procrustes rotation + one scale, can stand in for the recipient
LLM's own key and transfer factual recall (12 base LLMs, 1.5B–27B params).

What this reproduces — and what it does not
-------------------------------------------
Factual recall barely exists at 70M–160M parameters, so the *functional*
key-swap is out of reach on these models. What IS testable here is the
geometric premise underneath it: is there one rigid map that carries model A's
word representations onto model B's, *generalising to text the map never
saw*? The test is nearest-neighbour word retrieval on the held-out text: map
each of A's words into B's space and ask which of B's words is closest. Two
controls (the ones Plato's Key uses): a random rotation, and a rotation fit on
shuffled pairs (same data, correspondence destroyed).

Map, per depth:   ẑ_B = μ_B + s · R (z_A − μ_A)
  R = U Vᵀ from the thin SVD of B̃ᵀ Ã — semi-orthogonal when d_A ≠ d_B.
  s = ‖B̃‖_F / ‖Ã Rᵀ‖_F, the scale that gives the mapped cloud the recipient's
      spread. (The blog's rendered formula is ambiguous about the direction of
      the norm ratio; this is the reading its prose describes.)

A word's representation is the residual stream at its last alphanumeric token
(Plato's Key uses the last subject token: in a causal model it is the first
position that has read the whole word).
"""

from dataclasses import dataclass

import numpy as np

from app.alignment import word_groups
from app.plato_corpus import FIT_SENTENCES
from app.projector import unit_scale

N_FRACTIONS = 7      # depth steps, same grid as /compare
N_RANDOM = 5         # random-rotation controls per depth
N_SHUFFLED = 3       # shuffled-pair controls per depth
MIN_WORDS = 4
DIM_STEPS = (2, 4, 8, 16, 32, 64, 128, 256)

# model name -> [(keys [L+1, W, d], words)] per fit sentence. Deterministic,
# so it is computed once per model per process.
_fit_cache: dict[str, list[tuple[np.ndarray, list[str]]]] = {}


def normalize_text(text: str) -> str:
    """Collapse whitespace so both tokenizers see single-spaced words."""
    return " ".join(text.split())


def norm_word(word: str) -> str:
    """Identity used for retrieval: lowercase letters/digits only."""
    return "".join(c for c in word.lower() if c.isalnum())


def word_keys(ext, text: str) -> tuple[np.ndarray, list[str]]:
    """
    One representation per whitespace word, at every residual layer.

    Returns keys [n_layers+1, n_words, d_model] and the words' display strings.
    Words with no letters or digits (a stand-alone dash) are skipped: there is
    nothing to retrieve them by.
    """
    raw = ext.extract(text)
    toks = raw["tokens"]
    idx, words = [], []
    for g in word_groups(toks, raw["has_bos"]):
        word = "".join(toks[i] for i in g).strip()
        if not norm_word(word):
            continue
        idx.append([i for i in g if any(c.isalnum() for c in toks[i])][-1])
        words.append(word.strip(".,;:!?\"'()[]") or word)
    return raw["residual_stream"][:, idx, :], words


def fit_corpus_keys(ext) -> list[tuple[np.ndarray, list[str]]]:
    if ext.model_name not in _fit_cache:
        _fit_cache[ext.model_name] = [word_keys(ext, s) for s in FIT_SENTENCES]
    return _fit_cache[ext.model_name]


@dataclass
class RotationKey:
    mu_a: np.ndarray
    mu_b: np.ndarray
    s: float
    R: np.ndarray  # [d_b, d_a]

    def apply(self, z_a: np.ndarray) -> np.ndarray:
        return self.mu_b + self.s * (z_a - self.mu_a) @ self.R.T


def _key_with(z_a: np.ndarray, z_b: np.ndarray, R: np.ndarray) -> RotationKey:
    """Means + spread-matching scale for a given rotation R."""
    mu_a, mu_b = z_a.mean(0), z_b.mean(0)
    spread_a = np.linalg.norm((z_a - mu_a) @ R.T)
    s = np.linalg.norm(z_b - mu_b) / max(float(spread_a), 1e-12)
    return RotationKey(mu_a, mu_b, float(s), R)


def fit_key(z_a: np.ndarray, z_b: np.ndarray) -> RotationKey:
    """Closed-form orthogonal Procrustes + global scale. z_a [n, d_a], z_b [n, d_b]."""
    a = z_a - z_a.mean(0)
    b = z_b - z_b.mean(0)
    u, _, vt = np.linalg.svd(b.T @ a, full_matrices=False)
    return _key_with(z_a, z_b, u @ vt)


def random_rotation(d_b: int, d_a: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-random semi-orthogonal [d_b, d_a] matrix."""
    q, _ = np.linalg.qr(rng.standard_normal((max(d_a, d_b), min(d_a, d_b))))
    return q if d_b >= d_a else q.T


def _distances(pred: np.ndarray, z_b: np.ndarray) -> np.ndarray:
    """Euclidean distance from every row of pred to every row of z_b."""
    d2 = (pred ** 2).sum(1)[:, None] - 2 * pred @ z_b.T + (z_b ** 2).sum(1)[None, :]
    return np.sqrt(np.maximum(d2, 0.0))


def retrieve(pred: np.ndarray, z_b: np.ndarray) -> np.ndarray:
    """Index of the nearest row of z_b (Euclidean) for every row of pred."""
    return _distances(pred, z_b).argmin(1)


def _heat(pred: np.ndarray, z_b: np.ndarray) -> list[list[int]]:
    """
    Retrieval matrix for display: row i = mapped donor word i, column j =
    recipient word j, 0 = the nearest recipient word in that row, 99 = the
    farthest. Full-dimensional distances — nothing projected.
    """
    d = _distances(pred, z_b)
    lo, hi = d.min(1, keepdims=True), d.max(1, keepdims=True)
    return np.rint(99 * (d - lo) / np.maximum(hi - lo, 1e-12)).astype(int).tolist()


def _accuracy(pred: np.ndarray, z_b: np.ndarray, ids: list[str]) -> tuple[float, np.ndarray, np.ndarray]:
    match = retrieve(pred, z_b)
    correct = np.array([ids[m] == ids[i] for i, m in enumerate(match)])
    return float(correct.mean()), correct, match


def _top_k_basis(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = z.mean(0)
    _, _, vt = np.linalg.svd(z - mu, full_matrices=False)
    return mu, vt


def compute_alignment(ext_a, ext_b, text: str) -> dict:
    """
    Fit a Plato's-Key rotation from model A (donor) into model B (recipient) at
    N_FRACTIONS matched depths, evaluate it on `text`, and lay the result out
    in 3D in B's frame.

    Raises ValueError when the text is too short or the two tokenizers do not
    split it into the same words.
    """
    text = normalize_text(text)
    held_a, words = word_keys(ext_a, text)
    held_b, words_b = word_keys(ext_b, text)
    ids = [norm_word(w) for w in words]
    if ids != [norm_word(w) for w in words_b]:
        raise ValueError(
            "The two models' tokenizers split this text into different words; "
            "try plainer text (no unusual symbols)."
        )
    n = len(words)
    if n < MIN_WORDS:
        raise ValueError(f"Need at least {MIN_WORDS} words to measure retrieval (got {n}).")

    # Fit set: corpus sentences whose words agree across tokenizers, minus any
    # sentence that occurs inside the held-out text (keeps evaluation out of sample).
    held_joined = f" {' '.join(ids)} "
    fa, fb, fit_vocab = [], [], set()
    for (ka, wa), (kb, wb) in zip(fit_corpus_keys(ext_a), fit_corpus_keys(ext_b)):
        line_ids = [norm_word(w) for w in wa]
        if line_ids != [norm_word(w) for w in wb]:
            continue
        if f" {' '.join(line_ids)} " in held_joined:
            continue
        fa.append(ka)
        fb.append(kb)
        fit_vocab.update(line_ids)
    FA = np.concatenate(fa, axis=1)  # [La+1, n_fit, d_a]
    FB = np.concatenate(fb, axis=1)  # [Lb+1, n_fit, d_b]
    n_fit = FA.shape[1]
    d_a, d_b = FA.shape[2], FB.shape[2]
    La, Lb = FA.shape[0] - 1, FB.shape[0] - 1

    novel = [i for i, w in enumerate(ids) if w not in fit_vocab]
    counts = {w: ids.count(w) for w in ids}
    chance = float(np.mean([counts[w] / n for w in ids]))

    rng = np.random.default_rng(0)
    steps, correct_by_step, match_by_step = [], [], []
    b_norm, aligned_norm, random_norm = [], [], []
    heat_aligned, heat_random = [], []

    for k in range(N_FRACTIONS):
        f = k / (N_FRACTIONS - 1)
        la, lb = round(f * La), round(f * Lb)
        za, zb, ha, hb = FA[la], FB[lb], held_a[la], held_b[lb]

        key = fit_key(za, zb)
        pred = key.apply(ha)
        acc, correct, match = _accuracy(pred, hb, ids)

        random_preds = [
            _key_with(za, zb, random_rotation(d_b, d_a, rng)).apply(ha)
            for _ in range(N_RANDOM)
        ]
        acc_random = float(np.mean([_accuracy(p, hb, ids)[0] for p in random_preds]))
        acc_shuffled = float(np.mean([
            _accuracy(fit_key(za[rng.permutation(n_fit)], zb).apply(ha), hb, ids)[0]
            for _ in range(N_SHUFFLED)
        ]))

        # Mean cosine between mapped and true word vectors, both measured from
        # B's held-out centroid.
        mb = hb.mean(0)
        u, v = pred - mb, hb - mb
        cos = float(np.mean((u * v).sum(1) / (
            np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-12)))

        steps.append({
            "fraction": f,
            "layer_a": la,
            "layer_b": lb,
            "acc": acc,
            "acc_novel": float(correct[novel].mean()) if novel else None,
            "acc_random": acc_random,
            "acc_shuffled": acc_shuffled,
            "cos": cos,
            "scale": key.s,
        })
        correct_by_step.append(correct)
        match_by_step.append(match)
        heat_aligned.append(_heat(pred, hb))
        heat_random.append(_heat(random_preds[0], hb))

        # For display, everything is in B's frame: centre by B's held-out mean
        # and divide by its RMS spread at this depth (one shared transform per
        # step, so who-is-near-whom is untouched).
        rms = float(np.sqrt(((hb - mb) ** 2).sum(1).mean())) or 1.0
        b_norm.append((hb - mb) / rms)
        aligned_norm.append((pred - mb) / rms)
        random_norm.append((random_preds[0] - mb) / rms)

    # 3D layout: a PCA per depth, fit on the recipient's words only, with each
    # step's frame rotated onto the previous step's (same words) so scrubbing
    # through depth moves points instead of flipping axes. Measured against
    # one joint basis: explained variance 0.29–0.50 per step instead of 0.17
    # overall, and the embedding layer no longer collapses to a dot.
    #
    # It is still a 3-axis shadow of a 512-d test: on screen a mapped word is
    # nearest its own partner far less often than in full dimensions. The
    # `correct` flags and the `heat` matrices carry the real result.
    from sklearn.decomposition import PCA
    S = len(b_norm)
    n_comp = max(1, min(3, n - 1, d_b))
    pos_b, pos_aligned, pos_random, ev_by_step = [], [], [], []
    for k in range(S):
        pca = PCA(n_components=n_comp).fit(b_norm[k])
        p = [pca.transform(x) for x in (b_norm[k], aligned_norm[k], random_norm[k])]
        if n_comp < 3:
            p = [np.concatenate([q, np.zeros((n, 3 - n_comp))], axis=1) for q in p]
        if k > 0:
            u, _, vt = np.linalg.svd(p[0].T @ pos_b[-1])
            p = [q @ (u @ vt) for q in p]
        # Draw both donor clouds at the recipient's 3D spread. Only a fraction of
        # a mapped vector (cos ≈ 0.4–0.6) lies along the recipient's top three
        # axes, so at the key's full-dimensional scale the red cloud renders
        # shrunk toward the centre, and the random rotation (whose vectors miss
        # those axes entirely) as a dot — the slider would mostly show a size
        # change. The global scale is a free scalar picked to match the
        # recipient's spread (Plato's Key's own rule); applying that rule to the
        # 3D shadow leaves only what the key actually does — orientation.
        # Measured: a mapped word's on-screen nearest recipient word is its own
        # partner more often at 5 of 7 depths (e.g. 0.53 → 0.81), while the
        # random rotation stays at chance.
        r_b = float(np.sqrt((p[0] ** 2).sum(1).mean()))
        for j in (1, 2):
            r_j = float(np.sqrt((p[j] ** 2).sum(1).mean()))
            if r_j > 1e-12:
                p[j] = p[j] * (r_b / r_j)
        pos_b.append(p[0])
        pos_aligned.append(p[1])
        pos_random.append(p[2])
        ev_by_step.append((pca.explained_variance_ratio_.tolist() + [0.0, 0.0, 0.0])[:3])
    pos_b, pos_aligned, pos_random = np.stack(pos_b), np.stack(pos_aligned), np.stack(pos_random)
    scale = unit_scale(pos_b, pos_aligned)
    pos_b, pos_aligned, pos_random = pos_b / scale, pos_aligned / scale, pos_random / scale

    # How many principal components does the key need? Plato's Key's
    # dimensionality sweep, at this pair's best depth.
    best = int(np.argmax([s["acc"] for s in steps]))
    la, lb = steps[best]["layer_a"], steps[best]["layer_b"]
    mu_a, vt_a = _top_k_basis(FA[la])
    mu_b, vt_b = _top_k_basis(FB[lb])
    dims = []
    for k in DIM_STEPS:
        if k >= min(d_a, d_b, n_fit):
            break
        ta, tb = (FA[la] - mu_a) @ vt_a[:k].T, (FB[lb] - mu_b) @ vt_b[:k].T
        pa, pb = (held_a[la] - mu_a) @ vt_a[:k].T, (held_b[lb] - mu_b) @ vt_b[:k].T
        dims.append({"k": k, "acc": _accuracy(fit_key(ta, tb).apply(pa), pb, ids)[0]})
    dims.append({"k": min(d_a, d_b), "acc": steps[best]["acc"]})

    novel_set = set(novel)
    return {
        "n_layers_a": La,
        "n_layers_b": Lb,
        "d_a": d_a,
        "d_b": d_b,
        "words": [
            {
                "word": words[i],
                "novel": i in novel_set,
                "b": pos_b[:, i, :].tolist(),
                "aligned": pos_aligned[:, i, :].tolist(),
                "random": pos_random[:, i, :].tolist(),
                "correct": [bool(c[i]) for c in correct_by_step],
                "match": [int(m[i]) for m in match_by_step],
            }
            for i in range(n)
        ],
        "steps": steps,
        "chance": chance,
        "n_fit_words": n_fit,
        "n_fit_sentences": len(fa),
        "n_novel": len(novel),
        "best_step": best,
        "dims": dims,
        "heat_aligned": heat_aligned,
        "heat_random": heat_random,
        "explained_variance": ev_by_step,
    }
