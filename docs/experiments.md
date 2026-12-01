# Experiments

Small, honest studies run with the Semantic Geometry Explorer's own backend.
These are **demo-scale**: 70M–160M parameter models and a handful of texts in
§1–3, and two ~1.5B models on about a hundred held-out facts in §4. They are
probes of representation geometry, not publishable claims. Each reports its
controls and confounds explicitly.

Reproduce §1–3 with the scripts in [`backend/scripts/`](../backend/scripts)
against a running backend (`uvicorn app.main:app --port 8000`). §4 runs
standalone: `python scripts/build_key_swap.py` from `backend/` downloads both
models (about 6 GB) and takes 20–30 minutes per direction on an Apple-silicon
laptop.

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

---

## 4. Does a rotated key carry facts between 1.5B models? (Plato's Key, functional)

**Question.** §3 showed that one rotation aligns two small models' word
geometry. The paper's stronger claim is *functional*: a rotated key from one
model can stand in for another model's own representation of a subject, so the
recipient recalls facts about the donor's subject. Testing that needs models
that know facts, so this runs offline on two ~1.5B models from different
families: **Pythia-1.4B** (EleutherAI, 24 layers, 2048-dim) and
**Qwen2.5-1.5B** (Alibaba, 28 layers, 1536-dim). They differ in tokenizer,
training data, architecture and width.

**Method** ([`build_key_swap.py`](../backend/scripts/build_key_swap.py); facts
and templates in [`key_swap_facts.py`](../backend/scripts/key_swap_facts.py)).

- *Key.* The residual stream entering a layer (`hook_resid_pre`) at the
  subject's last token: "France" in *"The capital of France is the city of"*.
- *Facts.* Three relations (country → capital, country → official language,
  city → country), 230 prompts, kept only where **both** models' greedy answer
  is correct (203). Phrasing matters for a base model: *"The capital of France
  is"* gets 0 of 10 capitals from Pythia (it continues "a city of contrasts"),
  while *"…is the city of"* gets 10 of 10.
- *Hold-out by subject.* Subjects are split in half. No prompt about a
  held-out subject, in any template, enters the fit. Eleven well-known
  countries are forced into the held-out half so the site's demo uses
  recognisable examples. (Both models say Brazil's capital is Rio de Janeiro,
  so that fact is dropped and Brazil appears only under languages.)
- *Fit.* Orthogonal Procrustes plus one scale, as in §3, on the paired keys
  of the fit subjects' fact prompts: 124 pairs, the same relations and
  templates as the test but never the same subjects. As in the paper, the fit
  uses facts alone. That is far fewer pairs than dimensions (1,536 and 2,048),
  so the rotation is pinned down only on the subspace the fit keys span, and
  any test-key component outside it is mapped arbitrarily. Point 3 under the
  results describes an attempt to add more pairs and why it failed.
- *Swap.* Run the recipient on its prompt about X, but replace the key at one
  matched depth with one of three things:
  - its **own** key for Y (the ceiling);
  - the **donor's** key for Y, mapped through the rotation (the test);
  - the donor's key under a **random** rotation with the same centring and
    scale (the control).

  A swap succeeds if the recipient's top next token begins *its own* answer
  for Y, e.g. "Berlin" in the France prompt. Pairs whose answers share a first
  token are skipped.

**Result.** 1,224 swaps among 102 held-out facts (76 subjects), in both
directions. Each cell is the share of swaps where the recipient's top token
begins its own answer for the injected subject. The depth is the fraction of
each model's stack, with donor and recipient layers matched by fraction. Raw
numbers are in
[`key_swap_results.json`](../backend/scripts/key_swap_results.json).

| Depth | Pythia → Qwen layers | Own key | **Rotated** | Random | Qwen → Pythia layers | Own key | **Rotated** | Random |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 0.1 | L2→L3 | 99% | 26% | 2% | L3→L2 | 80% | 32% | 1% |
| 0.2 | L5→L5 | 98% | 36% | 1% | L5→L5 | 83% | 44% | 1% |
| 0.3 | L7→L8 | 98% | 43% | 1% | L8→L7 | 83% | 49% | 3% |
| 0.4 | L9→L11 | 96% | 46% | 0% | L11→L9 | 81% | **52%** | 2% |
| 0.5 | L12→L14 | 95% | 52% | 0% | L14→L12 | 77% | 46% | 3% |
| 0.6 | L14→L16 | 95% | **53%** | 0% | L16→L14 | 72% | 45% | 2% |
| 0.7 | L16→L19 | 92% | 53% | 0% | L19→L16 | 10% | 3% | 0% |

By relation, at each direction's best depth (own key / rotated / random):

| Relation (held-out facts) | Pythia → Qwen | Qwen → Pythia |
|---|:-:|:-:|
| country → capital (49) | 93% / **41%** / 0% | 78% / **35%** / 0% |
| country → language (30) | 94% / **47%** / 0% | 80% / **51%** / 2% |
| city → country (23) | 99% / **87%** / 1% | 91% / **87%** / 5% |

Keeping only the top k principal components of the fit keys, at the best
depth. The full fit spans at most 123 directions, since there are 124 pairs.

| k | 8 | 16 | 32 | 64 | all |
|---|:-:|:-:|:-:|:-:|:-:|
| Pythia → Qwen | 12% | 19% | 36% | 49% | 53% |
| Qwen → Pythia | 8% | 21% | 35% | 43% | 52% |

Against the paper, which tests 20 model pairs from 1.5B to 27B parameters on
8,800 facts and 16 relations:

| | This replication (2 directions) | Paper (median, range) |
|---|:-:|:-:|
| Rotated key | 53%, 52% | 41% (34–46%) |
| Own key (self-swap) | 95%, 81% | 55% |
| Rotated as a share of own key | 56%, 64% | 73% (60–93%) |
| Best control | 0.2%, 1.8% | 0.6–2.2% |

A donor key rotated into the other model flips its answer to the donor's
subject about half the time, in both directions. A random rotation with the
same centring and scale almost never does. Neither model was trained for this,
and the rotation never saw these subjects.

**What this does and doesn't show.**

1. **It transfers, but keeps less of the ceiling than the paper's models.**
   The raw rates are higher than the paper's, but the task is easier: three
   relations about well-known subjects, and only facts that both models
   already answer correctly. So the fair comparison is the share of the
   self-swap ceiling. That is 56% and 64%, at or just below the bottom of the
   paper's range. A likely cause is the tiny fit: 124 pairs for 1,536 and
   2,048 dimensions. The PC table points the same way: the rate is still
   rising when the fit runs out of directions.
2. **More fit data made it worse, and retrieval didn't notice.** To get more
   pairs, I first added four neutral sentences per fit subject ("Many people
   have heard of France.") and 199 fit-only subjects (cities, people,
   companies, landmarks). None was a test subject or an answer. That grew the
   fit from 124 to 1,308 pairs. By §3's measure (does each rotated held-out
   key land nearest its own subject, among that relation's held-out keys?)
   the bigger fit is *better*: 100% against 95% at depth 0.5, and 94% against
   51% at 0.2. The swap collapsed, though: 13–16% at depth 0.5 instead of
   52% (Pythia → Qwen). That held with one mean per model and with a separate
   mean for each sentence template. A plausible reading: in *"The capital of
   France is…"* the key at "France" has already read "The capital of", and
   the neutral sentences carry no such context. A rotation fit mostly on them
   gets subject *identity* right, which is all retrieval needs, but gets the
   parts the recipient reads during recall wrong. Either way, geometric
   agreement in the §3 sense does not predict functional transfer, so it is
   no substitute for running the swap. The script keeps both options
   (`--fit all`, `--template-center`) so this can be reproduced.
3. **Pythia hands the subject off early.** Pythia's own-key swap holds at
   72–83% up to depth 0.6 and then drops to 10% at 0.7 (layer 16 of 24). At
   that layer Pythia keeps the *original* answer 84% of the time, whatever
   key is injected. By then it has already copied what it needs from the
   subject token to the positions after it, so a swap there comes too late.
   Qwen still accepts its own key 92% of the time at layer 19 of 28. This
   matches the two-step picture of factual recall from interpretability
   work: the subject's representation is enriched first, then attention
   pulls the attribute to the final token. The best depth differs as a
   result (0.6 into Qwen, 0.4 into Pythia).
4. **Even the ceiling misses.** Only the subject's *last* token is replaced,
   at one layer. Earlier subject tokens, and anything later positions have
   already read, still carry the original subject. So the recipient's own
   key for Y does not always win, and Pythia keeps X's answer 7–9% of the time
   at depths 0.1–0.4.
5. **Misses go blank, not back.** A rotated key that fails rarely leaves the
   original answer in place: Qwen keeps X's answer in 2–5% of swaps. More
   often its top token becomes a run of underscores, a fill-in-the-blank
   token. The site labels it "blank". So the rotated key does knock out X,
   but sometimes without landing on Y.
6. **Relations differ.** City → country transfers 87% in both directions;
   capitals 35–41%. Countries are a smaller, more frequent answer set, and a
   capital is a second hop from the country. That may explain the gap, but
   nothing here tests it.
7. **The scoring is strict but narrow.** A swap counts only if the top-1
   token is the first token of the recipient's own answer for Y, so the right
   answer at rank 2 is a miss. Pairs whose answers share a first token are
   skipped. The best depth was chosen on the same test pairs. The rate is
   flat near the top (52–53% across depths 0.5–0.7 for Pythia → Qwen), so
   that choice adds little. All of this comes from one subject split, 102
   held-out facts and 23–49 per relation, run in fp32 on Apple's MPS backend.
8. **The site's demo is kinder than average.** The demo countries are the
   best-known in the set. Their swaps succeed more often than the held-out
   subjects overall (Pythia → Qwen: capitals 24 of 42 against 41%; languages
   42 of 56 against 47%). The stage shows the overall rates next to the demo
   for that reason.
