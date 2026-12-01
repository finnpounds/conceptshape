"""
build_gallery.py — precompute a curated set of showcase examples and save the
raw API responses as static JSON for the deployed frontend.

The frontend replays these via the same zustand setters used for live calls, so
the public site is fully interactive (rotate / scrub layers / toggle attention)
with NO backend running. The live backend is only needed for custom input.

Usage:
    # with the API server already running on :8000
    python scripts/build_gallery.py
    # only refresh the key-swap step (after build_key_swap.py --gallery)
    python scripts/build_gallery.py --key-swap-only
"""

import json
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

API = "http://localhost:8000"
OUT = Path(__file__).resolve().parents[2] / "frontend" / "public" / "gallery"


def post(path: str, payload: dict, timeout: int = 600) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{API}{path}", data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get(path: str, timeout: int = 30) -> dict:
    with urllib.request.urlopen(f"{API}{path}", timeout=timeout) as r:
        return json.loads(r.read().decode())


# Each entry: how to call the backend + the human-facing framing the tour uses.
# `mode`/`subMode` tell the frontend loader which store setter to apply.
EXAMPLES = [
    {
        "id": "cogito",
        "mode": "explore",
        "subMode": "absolute",
        "title": "Cogito, ergo sum",
        "hook": "Watch a sentence fan out through 6 layers of a transformer.",
        "detail": (
            "Every word starts as a point. As it flows through the model's layers, "
            "it moves — picking up context from its neighbours. Each colored trail "
            "is one word's journey through the model's internal space. Drag to orbit; "
            "scrub the layer slider to replay the motion."
        ),
        "call": ("/analyze", {"text": "I think therefore I am", "method": "pca"}),
    },
    {
        "id": "river",
        "mode": "explore",
        "subMode": "absolute",
        "title": "Context bends meaning",
        "hook": "The same word lands in different places depending on its sentence.",
        "detail": (
            "Turn on attention edges to see which words are 'looking at' which other "
            "words at each layer — the wiring the model uses to mix meaning together."
        ),
        "call": ("/analyze", {"text": "The river bank was steep but the money bank was closed", "method": "pca"}),
    },
    {
        "id": "anchors",
        "mode": "explore",
        "subMode": "anchor",
        "title": "Words as distances to ideas",
        "hook": "Re-measure every word by how close it sits to reference concepts.",
        "detail": (
            "Instead of raw coordinates, each word is described by its distance to a few "
            "'anchor' concepts — here self, other, world, and logic. This turns an opaque "
            "512-dimensional space into something you can actually read."
        ),
        "call": ("/anchor-analyze", {"text": "I think therefore I am", "anchors": ["self", "other", "world", "logic"]}),
    },
    {
        "id": "convergence",
        "mode": "explore",
        "subMode": "compare",
        "title": "Do different models agree?",
        "hook": "Two models, same paragraph — do they arrange the same words the same way?",
        "detail": (
            "The Platonic Representation Hypothesis says different models converge on the "
            "same internal structure. Here Pythia-70M and GPT-2 read the same 32 words. "
            "Each word is described by its distances to the four anchors, and CKA (the bars) "
            "measures whether the two models arrange those words alike at each depth; faint "
            "bars are no better than shuffling the words. Agreement holds through most of "
            "the stack and collapses at the very last layer, where each model turns its "
            "representation toward its own next-token prediction. A five-word sentence can't "
            "show this at all — with that little data the chance level is about 0.8."
        ),
        "call": ("/compare", {
            # ~32 words: enough rows for CKA to beat its permutation null (≈0.12).
            # With "I think therefore I am" (5 words) chance is ≈0.8 and nothing is
            # distinguishable from noise.
            "text": (
                "I think, therefore I am. The mind is a substance that thinks; the body is a "
                "substance extended in space. Doubt is the beginning of wisdom, and what "
                "survives doubt is certain."
            ),
            "models": ["pythia-70m", "gpt2"],
            "anchors": ["self", "other", "world", "logic"],
        }),
    },
    {
        "id": "platos-key",
        "mode": "explore",
        "subMode": "align",
        "title": "Plato's Key",
        "hook": "One rotation lets one model read another's words.",
        "detail": (
            "Stanford's \"Plato's Key\" (Nov 2026) showed that a single rotation, fit in "
            "closed form, lets one LLM use another's internal representations. Here a key "
            "fit on 850 words of other sentences carries GPT-2's words (red) into "
            "Pythia-70M's space (cyan). At mid-depth Pythia finds the word GPT-2 meant 31 "
            "times out of 32, including 16 of the 17 words the key never saw; a random "
            "rotation manages about 2. Scrub the depth: it works best in the middle of the "
            "network and fades at the last layer, as in the paper. The 3D view is a shadow "
            "of 512 dimensions; the matrix in the sidebar is the real test. Models this "
            "small can't reproduce the paper's fact-transfer result, so this shows the "
            "geometry underneath it."
        ),
        # Same paragraph as "convergence": CKA says the two models agree; the key
        # shows one rigid map turns one model's words into the other's.
        "call": ("/align", {
            "text": (
                "I think, therefore I am. The mind is a substance that thinks; the body is a "
                "substance extended in space. Doubt is the beginning of wisdom, and what "
                "survives doubt is certain."
            ),
            "model_a": "gpt2",
            "model_b": "pythia-70m",
        }),
    },
    {
        "id": "concept-map",
        "mode": "explore",
        "subMode": "probe",
        "title": "A map of concepts",
        "hook": "Embed dozens of concepts in the same space and watch them sort themselves.",
        "detail": (
            "Each point is a concept (love, fear, truth, time...) placed by its distance to "
            "the anchors. Emotions cluster with emotions, abstractions with abstractions — "
            "structure the model was never explicitly taught."
        ),
        "call": ("/probe", {
            "anchors": ["self", "other", "world", "logic"],
            "probes": [
                "love", "fear", "joy", "anger", "sadness", "hope", "trust", "guilt", "pride", "shame",
                "truth", "justice", "beauty", "freedom", "time", "death", "life", "power", "knowledge", "meaning",
                "thought", "belief", "desire", "memory", "dream", "consciousness", "reason", "will", "perception",
            ],
            "model": "pythia-70m",
        }),
    },
    {
        "id": "steering",
        "mode": "explore",
        "subMode": "steer",
        "title": "Steering the model",
        "hook": "Push a concept into the model's mind and watch its words change.",
        "detail": (
            "Representation engineering: we build a direction from love/joy minus "
            "hate/fear and add it to the residual stream after layer 3. The dim "
            "path is the model untouched; the bright path is the model steered. Below, "
            "the model's own greedy continuation shifts with it. Low strength nudges "
            "meaning; high strength breaks fluency. This is the same mechanism behind "
            "real AI-safety steering work, in miniature."
        ),
        "call": ("/steer", {
            "text": "I feel",
            "positive": "love joy happiness delight",
            "negative": "hate fear anger misery",
            "layer": 3,
            "strength": 1.0,
            "n_generate": 14,
        }),
    },
    {
        "id": "text-shapes",
        "mode": "corpus",
        "subMode": "corpus",
        "title": "The shape of a text",
        "hook": "Different kinds of writing have measurably different geometric shape.",
        "detail": (
            "Each text becomes a cloud of token activations. Persistent homology measures the "
            "cloud's topology — its connected pieces and loops — producing a 'shape fingerprint'. "
            "The distance matrix compares the four fingerprints. At forty-odd tokens per text "
            "this demonstrates the method rather than proving anything about genres; "
            "docs/experiments.md shows how easily such distances track style instead of meaning."
        ),
        "call": ("/compare-shapes", {
            "texts": [
                "I think, therefore I am. The mind is a substance that thinks. The body is a substance that is extended in space. These two substances are distinct and separate. Doubt is the beginning of wisdom.",
                "Preheat the oven to 375 degrees. Mix the flour, sugar, and butter in a bowl until crumbly. Add the eggs and vanilla. Stir until smooth. Pour the batter into a greased pan. Bake for 30 minutes until golden brown.",
                "Shall I compare thee to a summer's day? Thou art more lovely and more temperate. Rough winds do shake the darling buds of May, and summer's lease hath all too short a date.",
                "The force between two masses is proportional to the product of their masses and inversely proportional to the square of the distance between them. This law governs the motion of planets and the tides of the ocean.",
            ],
            "labels": ["Philosophy", "Recipe", "Poetry", "Physics"],
            "layer": -1,
            "max_points": 1500,
            "metric": "wasserstein",
        }),
    },
]


def add_key_swap_step(manifest: dict) -> None:
    """Plato's Key fact swap — data from build_key_swap.py (1.5B models, run
    offline). The step reuses platos-key.json as the backdrop scene and opens
    the swap stage, which loads key-swap.json itself. Idempotent."""
    ex = manifest["examples"]
    ex[:] = [e for e in ex if e["id"] != "key-swap"]
    if not (OUT / "key-swap.json").exists() or not any(e["id"] == "platos-key" for e in ex):
        return
    ks = json.loads((OUT / "key-swap.json").read_text())
    best = next(d for d in ks["depth"] if d["fraction"] == ks["best"]["fraction"])
    top = max([best["transfer"]] + [d["swap"] for d in ks["dims"]])
    # Quote a swap that really works in the replay data (France ← Germany if
    # it does, else the first capital pair whose rotated key flips the answer).
    def works(demo, x, y):
        tok = demo["cells"][f"{x}|{y}"]["transfer"][0][0].strip().lower()
        ans = demo["answers"][y].strip().lower()
        return bool(tok) and ans.startswith(tok)
    demo = next((d for d in ks["demos"] if d["relation"] == "capital"), ks["demos"][0])
    pairs = [("France", "Germany")] + [tuple(k.split("|")) for k in demo["cells"]]
    x, y = next(((x, y) for x, y in pairs if f"{x}|{y}" in demo["cells"] and works(demo, x, y)),
                (None, None))
    example = (
        f"rotate {ks['donorLabel']}'s hidden state for {y} into {ks['recipientLabel']}, put it "
        f"where {ks['recipientLabel']} was holding {x}, and it says "
        f"{demo['answers'][y].split()[0].strip('.,')}."
        if x else
        f"rotate {ks['donorLabel']}'s hidden state for one subject into "
        f"{ks['recipientLabel']} and see whether it recalls that subject's fact."
    )
    i = next(i for i, e in enumerate(ex) if e["id"] == "platos-key")
    ex.insert(i + 1, {
        "id": "key-swap",
        "mode": "explore",
        "subMode": "keyswap",
        "title": "The key swap",
        "hook": f"{ks['donorLabel']}'s idea of a country, rotated into {ks['recipientLabel']}.",
        "detail": (
            f"The paper's real claim: {example} Over {ks['nPairs']:,} swaps on held-out subjects: "
            f"rotated key {round(top * 100)}%, {ks['recipientLabel']}'s own key "
            f"{round(best['self'] * 100)}%, random rotation {round(best['random'] * 100)}%. "
            f"Try any pair above. Run offline: these models are too big for the free backend."
        ),
        "params": ex[i]["params"],
        "file": "platos-key.json",
    })


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # After re-running build_key_swap.py: refresh only that tour step in the
    # existing manifest, without a backend or re-capturing every example.
    if "--key-swap-only" in sys.argv:
        manifest = json.loads((OUT / "index.json").read_text())
        add_key_swap_step(manifest)
        (OUT / "index.json").write_text(json.dumps(manifest, indent=2))
        print("refreshed the key-swap tour step in index.json")
        return

    # sanity: backend up?
    try:
        h = get("/health")
        print(f"backend health: {h}")
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: backend not reachable at {API} ({e}). Start it first.", file=sys.stderr)
        sys.exit(1)

    manifest = {"models": get("/models"), "examples": []}

    for ex in EXAMPLES:
        path, payload = ex["call"]
        t0 = time.time()
        print(f"  -> {ex['id']:14s} POST {path} ...", end="", flush=True)
        try:
            resp = post(path, payload)
        except urllib.error.HTTPError as e:
            print(f" FAILED ({e.code}): {e.read().decode()[:200]}")
            continue
        dt = time.time() - t0
        fname = f"{ex['id']}.json"
        (OUT / fname).write_text(json.dumps(resp))
        size_kb = (OUT / fname).stat().st_size / 1024
        print(f" ok  {dt:4.1f}s  {size_kb:6.0f} KB")
        manifest["examples"].append({
            "id": ex["id"],
            "mode": ex["mode"],
            "subMode": ex["subMode"],
            "title": ex["title"],
            "hook": ex["hook"],
            "detail": ex["detail"],
            "params": payload,
            "file": fname,
        })

    # Attention-sink tour step — reuses river.json but with attention edges on
    # and the BOS token shown, so the "everything attends to token 0" sink is visible.
    if any(e["id"] == "river" for e in manifest["examples"]):
        river_idx = next(i for i, e in enumerate(manifest["examples"]) if e["id"] == "river")
        manifest["examples"].insert(river_idx + 1, {
            "id": "attention-sink",
            "mode": "explore",
            "subMode": "absolute",
            "title": "The attention sink",
            "hook": "Almost every token secretly stares at the very first one.",
            "detail": (
                "With attention edges on and the start token shown, a pattern jumps out: "
                "most tokens pour a chunk of their attention into position 0 — the invisible "
                "begin-of-sequence marker. Models use it as a no-op 'sink,' a place to dump "
                "attention when a head has nothing useful to point at. It's why the other "
                "views hide that token by default."
            ),
            "params": {"text": "The river bank was steep but the money bank was closed", "method": "pca"},
            "file": "river.json",
            "viewState": {"showAttention": True, "hideBOS": False, "currentLayer": 3},
        })

    add_key_swap_step(manifest)

    # Static tour entries whose data files are produced by other scripts
    # (no API call needed here — just referenced in the manifest).
    if (OUT / "training.json").exists():
        manifest["examples"].append({
            "id": "training-lapse",
            "mode": "training",
            "subMode": "training",
            "title": "Watch a model learn",
            "hook": "300 billion tokens of training, compressed into ten seconds.",
            "detail": (
                "The same model, re-loaded at nine checkpoints across its training "
                "run. Every point is a concept placed by its distance to the anchors. "
                "At step 0 the geometry is random noise — press play and watch the "
                "map of meaning crystallize. The bars show how similar each "
                "checkpoint's geometry is to the finished model: it stays near-random "
                "for the first ~8 billion tokens, then snaps into place late."
            ),
            "params": {},
            "file": "training.json",
        })
    else:
        print("note: training.json not found — run build_training_lapse.py to include it")

    (OUT / "index.json").write_text(json.dumps(manifest, indent=2))
    total_kb = sum((OUT / e["file"]).stat().st_size for e in manifest["examples"]) / 1024
    print(f"\nwrote {len(manifest['examples'])} examples -> {OUT}  ({total_kb:.0f} KB total)")


if __name__ == "__main__":
    main()
