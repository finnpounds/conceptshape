"""
exp_platos_key.py — how well does one rotation carry one model's words into another's?

A demo-scale replication of the *geometric* half of "Plato's Key" (Stanford,
Nov 2026): fit a single orthogonal map (plus scale and centring) between two
models' residual streams on one set of sentences, then test on a held-out text
whether the recipient model, looking at the rotated donor vector, finds the
word the donor meant (nearest neighbour among the held-out words).

The fitting and evaluation live in app/plato.py and are what POST /align
returns; this script only runs that endpoint over several texts and model pairs
and tabulates the result, with its controls:

  random    a random semi-orthogonal map, same centring and scale (5 draws)
  shuffled  a key fit on deliberately mismatched word pairs (3 draws)
  chance    expected accuracy of guessing, given repeated words in the text

Usage (with the API server running on :8000):
    python scripts/exp_platos_key.py
"""

import json
import urllib.request
from pathlib import Path

API = "http://localhost:8000"
OUT = Path(__file__).with_name("platos_key_results.json")

TEXTS = {
    # The tour paragraph (also used by the CKA "convergence" step).
    "philosophy": (
        "I think, therefore I am. The mind is a substance that thinks; the body is a "
        "substance extended in space. Doubt is the beginning of wisdom, and what "
        "survives doubt is certain."
    ),
    "physics": (
        "The force between two masses is proportional to the product of their masses "
        "and inversely proportional to the square of the distance between them. This "
        "law governs the motion of planets and the tides of the ocean."
    ),
    "recipe": (
        "Preheat the oven to 375 degrees. Mix the flour, sugar, and butter in a bowl "
        "until crumbly. Add the eggs and vanilla. Stir until smooth. Pour the batter "
        "into a greased pan. Bake for 30 minutes until golden brown."
    ),
}

PAIRS = [
    ("gpt2", "pythia-70m"),             # cross-family, the tour's direction
    ("pythia-70m", "gpt2"),             # reverse: 512 -> 768 dims
    ("pythia-160m-deduped", "pythia-70m"),  # same family, different size and data
    ("gpt2", "pythia-160m"),            # cross-family, equal width (768)
]


def post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{API}{path}", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())


def main() -> None:
    rows = []
    for text_id, text in TEXTS.items():
        for a, b in PAIRS:
            r = post("/align", {"text": text, "model_a": a, "model_b": b})
            steps = r["steps"]
            best = steps[r["best_step"]]
            row = {
                "text": text_id, "donor": a, "recipient": b,
                "n_words": len(r["words"]), "n_novel": r["n_novel"],
                "n_fit_words": r["n_fit_words"],
                "best_fraction": best["fraction"],
                "best_layers": [best["layer_a"], best["layer_b"]],
                "acc": best["acc"], "acc_novel": best["acc_novel"],
                "acc_random": best["acc_random"], "acc_shuffled": best["acc_shuffled"],
                "chance": r["chance"],
                "acc_by_depth": [s["acc"] for s in steps],
                "dims": {d["k"]: d["acc"] for d in r["dims"]},
            }
            rows.append(row)
            novel = "  n/a" if row["acc_novel"] is None else f"{row['acc_novel']:5.2f}"
            print(
                f"{text_id:10s} {a:>19s} -> {b:<12s} words {row['n_words']:2d}  "
                f"best@{best['fraction']:.2f} {row['acc']:.2f}  novel {novel}  "
                f"random {row['acc_random']:.2f}  shuffled {row['acc_shuffled']:.2f}  "
                f"chance {row['chance']:.2f}  depth "
                + " ".join(f"{x:.2f}" for x in row["acc_by_depth"]),
                flush=True,
            )

    OUT.write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
