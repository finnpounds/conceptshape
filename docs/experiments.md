# Experiments

Small, honest studies run with the Semantic Geometry Explorer's own backend.
These are **demo-scale** (a 70M–124M parameter model, a handful of texts) — fun
probes of representation geometry, not publishable claims. Each reports its
controls and confounds explicitly.

Reproduce any of these with the scripts in [`backend/scripts/`](../backend/scripts)
against a running backend (`uvicorn app.main:app --port 8000`).

---

## 1. Where does a transformer disambiguate a word?

**Question.** A polysemous word like *bank* has two senses. At which layer does
the model split them apart?

**Method** ([`exp_disambiguation_v2.py`](../backend/scripts/exp_disambiguation_v2.py)).
Sentence: *"The river bank was steep but the money bank was closed."* We track
each of the two ` bank` tokens and, at every layer, measure its **sense
preference** — its cosine distance to a *money* anchor (`"money finance loans
deposit"`) minus its distance to a *river* anchor (`"river water shore
stream"`), using the same per-layer centering the app applies everywhere. The
disambiguation layer is where the two occurrences' preferences pull apart
(river-bank leans river, money-bank leans money).

**Result.**

| Model | Layers | Divergence layer | Depth | Max separation |
|-------|:------:|:----------------:|:-----:|:--------------:|
| Pythia-70M | 6 | **3** | 0.50 | 0.28 |
| GPT-2 small | 12 | **12** | 1.00 | 0.39 |

Pythia-70M commits to the two senses in the **middle** of the stack and holds
it; GPT-2 keeps the two `bank`s nearly identical until the **final** layer, then
splits them hard (separation +0.39) — consistent with late-layer features being
organized around next-token prediction.

**Confound noted.** A naive version ([`exp_disambiguation.py`](../backend/scripts/exp_disambiguation.py))
just measured raw cosine distance between the two `bank` tokens. That signal is
contaminated at late layers by position / next-token features (the two `bank`s
sit in different sentence positions), so it *looks* like late disambiguation for
the wrong reason. The sense-anchor version above controls for that by measuring
*direction toward a sense*, not raw distance. Worth remembering: "the vectors
moved apart" is not the same as "the meanings separated."

---

## 2. Can activation topology tell AI text from human text?

**tl;dr — a cautionary tale.** In one specific setting the pipeline separates AI
from human text *perfectly*. Then every control I added tore that result down.
It's the most useful experiment in this file precisely because it *failed* the
right way.

**Question.** A text's final-layer token activations form a point cloud. Persistent
homology fingerprints that cloud's shape ([topology.py](../backend/app/topology.py)).
Do AI and human texts have distinguishable fingerprints?

**Corpus** ([`ai_topology_corpus.json`](../backend/scripts/ai_topology_corpus.json),
built by the `ai-topology-corpus` agent workflow). 4 verbatim public-domain human
passages (Emerson, Darwin, Thoreau, Twain) vs 4 LLM-written essays on the **same
four topics**, each trimmed to **exactly 316 tokens** so length can't drive the
result. Analysis: [`exp_ai_topology.py`](../backend/scripts/exp_ai_topology.py),
sweep [`..._robust.py`](../backend/scripts/exp_ai_topology_robust.py), decomposition
[`..._verify.py`](../backend/scripts/exp_ai_topology_verify.py).

**The headline result (final layer, Wasserstein):** within-group distances
(human 4.05, AI 5.32) < cross-group (6.90); leave-one-out nearest-neighbour =
**8/8 (100%)**; exact permutation p = 0.029. It even beats a 4-feature stylometry
baseline (75%).

**Then it fell apart under three controls:**

1. **It's not robust.** Swept across layers and metrics, the separation appears
   in **1 of 5 settings**. At intermediate/early layers NN drops to 38% (*below*
   chance); the bottleneck metric gives 75%. And p = 0.029 is the *floor* of a
   35-split test (1/35) — after correcting for 5 configs it's not significant.

2. **It's not topology.** Splitting the diagram by homology dimension: H0
   (connected components) alone gives 100%, but **H1 — the actual loops — gives
   only 75%**. H0 here is just the distribution of token-merge distances, i.e.
   **overall cloud spread**. A single scalar (mean merge distance) reproduces the
   full 100% separation and correlates r = **0.98** with the whole Wasserstein
   matrix. Persistent homology added nothing over "how spread out is the cloud."

3. **It's confounded.** That one scalar cleanly separates the groups (human ≤
   0.328 < AI ≥ 0.344, zero overlap) — but human = 1850s literary prose, AI =
   2020s expository prose. Their sentence-length distributions barely touch
   (human 16–52 words, AI 15–19), and the topology-distance matrix correlates
   r = 0.69 with pure surface stylometry. The pipeline is almost certainly
   reading **era/register, not authorship**.

**Verdict:** *likely confounded* (3 of 4 adversarial reviewers; the statistician
said *spurious*). A genuine, deterministic in-sample separation that, on
inspection, is a single activation-scale number tracking 19th-century-vs-modern
register — not an AI detector.

**What would make it real.** Hold register constant (modern human expository
essays vs AI, sentence-length matched), pre-register the single final-layer +
Wasserstein config, include the one-scalar baseline as a control, and grow to
≥7 texts per group (so the permutation floor drops below 0.01). Expected outcome:
it collapses to chance. If it *survived* that, it would be worth a second look.

*Methodological note:* the numbers above were computed, not assumed. The
adversarial panel correctly predicted the H0/scalar deflation but estimated the
scalar correlation at 0.996 and H1 at "chance"; direct computation gave 0.98 and
75%. Verify, don't trust — even your own critics.

---

## 3. Can one rotation translate between two models? (Plato's Key)

**Question.** Stanford's *Plato's Key* (Nov 2026) reports that a single
rotation, fit in closed form, lets one LLM use another's internal
representations. Does the geometric half of that claim hold for models of
70M–160M parameters, on text the rotation never saw?

**Method** ([`exp_platos_key.py`](../backend/scripts/exp_platos_key.py); the
fit and evaluation are [`plato.py`](../backend/app/plato.py), the same code
behind the app's **Key** view and `POST /align`).

- *Word keys.* For each whitespace word, the residual stream at its last
  token (BOS excluded). This lines up models with different tokenizers word
  for word.
- *Fit.* 100 original sentences, about 850 words
  ([`plato_corpus.py`](../backend/app/plato_corpus.py)). Any corpus line that
  occurs inside the test text is dropped before fitting. The map is
  ẑ_B = μ_B + s·R(z_A − μ_A): R comes from the SVD of B̃ᵀÃ (orthogonal
  Procrustes; semi-orthogonal when the two widths differ), and s matches the
  recipient's spread. Nothing is trained.
- *Test.* On a held-out text, rotate each donor word into the recipient's
  space and ask which of the text's words, as the recipient itself represents
  them, is nearest. It counts as correct if that is the same word. This is run
  at 7 matched depths (0, ⅙, …, 1 of each model's stack).
- *Controls.* A random semi-orthogonal map with the same centring and scale
  (5 draws); a key fit on deliberately shuffled word pairs (3 draws); and
  analytic chance, which accounts for repeated words.

**Result.** Three passages in different registers, four model pairs: both
directions across families, a same-family pair that differs in size and
training data, and an equal-width pair. Accuracy is at the best of the 7
depths; "Unseen words" counts only words that never occur in the fit corpus.
Raw numbers are in
[`platos_key_results.json`](../backend/scripts/platos_key_results.json).

| Text (words / unseen) | Donor → recipient | Best depth | Accuracy | Unseen words | Random | Shuffled | Chance | Last layer |
|---|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| philosophy (32 / 17) | GPT-2 → Pythia-70M | ½ | **97%** | 94% | 7% | 5% | 6% | 56% |
|  | Pythia-70M → GPT-2 | ⅓ | **94%** | 88% | 9% | 10% | 6% | 44% |
|  | Pythia-160M-dedup → Pythia-70M | ⅓ | **94%** | 88% | 5% | 9% | 6% | 47% |
|  | GPT-2 → Pythia-160M | ⅙ | **94%** | 88% | 9% | 8% | 6% | 84% |
| physics (37 / 18) | GPT-2 → Pythia-70M | ⅙ | **92%** | 83% | 18% | 15% | 7% | 65% |
|  | Pythia-70M → GPT-2 | ⅚ | **97%** | 94% | 18% | 9% | 7% | 59% |
|  | Pythia-160M-dedup → Pythia-70M | ⅓ | **95%** | 89% | 21% | 14% | 7% | 16% |
|  | GPT-2 → Pythia-160M | ⅓ | **95%** | 89% | 19% | 19% | 7% | 73% |
| recipe (39 / 25) | GPT-2 → Pythia-70M | ⅙ | **85%** | 76% | 7% | 7% | 4% | 36% |
|  | Pythia-70M → GPT-2 | ⅔ | **82%** | 80% | 10% | 3% | 4% | 21% |
|  | Pythia-160M-dedup → Pythia-70M | ½ | **77%** | 64% | 8% | 10% | 4% | 15% |
|  | GPT-2 → Pythia-160M | ⅔ | **90%** | 84% | 4% | 4% | 4% | 18% |

In all 12 runs the key lands 77–97% of words. The controls stay near chance
everywhere except the physics passage (point 3 below explains why). The recipe is the hardest passage. Direction matters little: GPT-2 →
Pythia and Pythia → GPT-2 score within a few points of each other.

**What this does and doesn't show.**

1. **Geometry, not recall.** The paper's headline is that a model can use
   knowledge only the donor has. Models this small know too few facts to test
   that. What survives at this scale is the precondition: one rigid map,
   fit on unrelated sentences, carries one model's words into the other's
   space well enough that the recipient recognises them.
2. **The test is easy by design.** Retrieval is among the 30-odd words of
   one passage, not a full vocabulary. Chance is 4–7%, so the key is doing
   real work, but a 50,000-way test would score lower.
3. **A control that beats chance, and why.** On the physics passage the
   random and shuffled controls reach 9–21% against 7% chance. That is
   *hubness*, not partial alignment. "The" is 7 of its 37 words, and a map
   that carries everything toward the middle of the cloud keeps landing on a
   "the". Re-running the random rotation 20 times at two depths (GPT-2 →
Pythia-70M, depths ⅙ and ½), it retrieved
   "the" for 79–89% of all words, and its accuracy (16–19%) matches the share
   of the passage that is "the" (7/37 = 19%). Chance as computed assumes
   uniform guessing, so a frequent function word can lift a control above it.
4. **Much of it is token identity.** At depth 0 (the embedding layer, before
   any context) the key already scores 51–78% (median 72%). Small models'
   residual streams are dominated by *which token this is*, and that is the
   easiest thing to align. The best depth is always inside the stack (⅙ to
   ⅚ of the way through), never the embedding or the last layer. The last
   layer is the worst of the 7 depths in 10 of the 12 runs (down to 15%),
   because each model reshapes it toward its own next-token prediction; the
   paper found the same.
5. **It isn't a lookup table.** Accuracy on *unseen* words (absent from the
   fit corpus entirely) is 64–94%, only 2–13 points below overall and far
   above the controls. The map transfers structure, not memorised pairs.
6. **The shared structure is high-dimensional.** Restricting both models to
   their top-k principal components (tour paragraph, GPT-2 → Pythia-70M, best
   depth): 2 PCs give 47%, 32 give 75%, 128 give 100%. Agreement is spread
   across many directions, not concentrated in a few.
7. **The 3D view is a shadow.** The app projects each depth's words to 3D for
   display, so on-screen distances only partly reflect the real ones. The
   retrieval matrix beside it is computed in full dimension and is the
   faithful view.
