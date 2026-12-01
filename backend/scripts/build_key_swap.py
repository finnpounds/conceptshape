"""
build_key_swap.py — the functional half of "Plato's Key": does a rotated key
from one model change what ANOTHER model recalls?

Setup (following the Plato's Key blog post, Hazy Research, Nov 2026):
  key        the residual stream (hook_resid_pre) at the LAST token of the
             subject in a factual prompt, e.g. "France" in "The capital of
             France is the city of".
  self-swap  in the recipient B, replace the key of subject X with B's own key
             for subject Y. If B now answers Y's fact ("Berlin" instead of
             "Paris") the key carries the fact. This is the ceiling.
  transfer   replace it instead with DONOR A's key for Y, mapped into B by one
             rotation + scale fit in closed form (orthogonal Procrustes) on
             OTHER subjects' keys from the same relation prompts (--fit
             relation, the default). Success = B answers Y's fact.
  controls   a random rotation with the same centring/scale, and the
             unswapped prompt (B should keep X's answer).

Everything is held out by SUBJECT: a subject used to fit the rotation is never
used to test it, in any relation. Facts are only tested when both models
already answer them correctly. Neutral sentences ("Many people have heard of
{}.") and fit-only subjects are also extracted, for --fit all: they improve
nearest-neighbour retrieval but wreck the swap (docs/experiments.md §4).

The models are too large for the free CPU backend, so this runs offline and
writes:
  scripts/key_swap_results.json         full numbers (for docs/experiments.md)
  frontend/public/gallery/key-swap.json the replay data for the site (--gallery)

Usage:
    python scripts/build_key_swap.py --donor EleutherAI/pythia-1.4b \
        --recipient Qwen/Qwen2.5-1.5B
"""

import argparse
import gc
import hashlib
import json
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from transformer_lens import HookedTransformer

from key_swap_facts import DEMO, NEUTRAL_TEMPLATES, RELATIONS, TABLES, fit_only_subjects

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".key_swap_cache"
GALLERY = HERE.parents[1] / "frontend" / "public" / "gallery" / "key-swap.json"
LABELS = {"EleutherAI/pythia-1.4b": "Pythia-1.4B", "Qwen/Qwen2.5-1.5B": "Qwen2.5-1.5B"}
FRACTIONS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
DIMS = (8, 16, 32, 64, 128, 256, 512)
N_SOURCES = 12      # source subjects tried per target prompt
N_RANDOM = 3        # random-rotation draws
SEED = 0


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower().strip()


def all_facts() -> list[dict]:
    """Relation prompts (tested + fitted), then neutral-template prompts for
    every table subject and every fit-only subject (fitted only, never tested;
    a held-out subject's neutral prompts are excluded from the fit too)."""
    out = []
    for rel, tmpl in RELATIONS.items():
        head = tmpl.split("{}")[0]
        for subj, answers in TABLES[rel].items():
            out.append({
                "rel": rel, "subject": subj, "answers": answers, "gen": True,
                "template": rel, "prompt": tmpl.format(subj), "prefix": head + subj,
            })
    table_subjects = list(dict.fromkeys(s for t in TABLES.values() for s in t))
    for subj in table_subjects + fit_only_subjects():
        for tmpl in NEUTRAL_TEMPLATES:
            prompt = tmpl.format(subj)
            if tmpl.startswith("{}"):
                prompt = prompt[0].upper() + prompt[1:]  # "the Nile is" -> "The Nile is"
            n_head = len(tmpl.split("{}")[0])
            out.append({
                "rel": "neutral", "subject": subj, "answers": [], "gen": False,
                "template": tmpl, "prompt": prompt, "prefix": prompt[: n_head + len(subj)],
            })
    return out


def load(name: str) -> HookedTransformer:
    t0 = time.time()
    m = HookedTransformer.from_pretrained(name, device=device(), dtype=torch.float32)
    m.eval()
    print(f"loaded {name} on {device()}: {m.cfg.n_layers} layers, d={m.cfg.d_model} "
          f"({time.time() - t0:.0f}s)", flush=True)
    return m


def free(model) -> None:
    del model
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


@torch.no_grad()
def extract(model: HookedTransformer, facts: list[dict]) -> dict:
    """Keys at every layer's resid_pre for the subject's last token, plus the
    model's own greedy answer to each prompt."""
    L, d = model.cfg.n_layers, model.cfg.d_model
    keys = np.zeros((len(facts), L, d), dtype=np.float32)
    rows = []
    names = {f"blocks.{l}.hook_resid_pre" for l in range(L)}
    for i, f in enumerate(facts):
        toks = model.to_tokens(f["prompt"])
        pre = model.to_tokens(f["prefix"])
        n_pre = pre.shape[1]
        aligned = n_pre < toks.shape[1] and torch.equal(toks[0, :n_pre], pre[0])
        pos = n_pre - 1
        _, cache = model.run_with_cache(toks, names_filter=lambda n: n in names)
        for l in range(L):
            keys[i, l] = cache[f"blocks.{l}.hook_resid_pre"][0, pos].float().cpu().numpy()
        del cache
        if not f.get("gen", True):  # fit-only prompt: no answer to check
            rows.append({"pos": int(pos), "aligned": bool(aligned), "answer": "",
                         "first_token": -1, "known": False})
            continue
        gen = model.generate(toks, max_new_tokens=6, do_sample=False, verbose=False,
                             stop_at_eos=False)
        new = gen[0, toks.shape[1]:]
        text = model.to_string(new)
        known = aligned and any(norm_text(text).startswith(norm_text(a)) for a in f["answers"])
        rows.append({"pos": int(pos), "aligned": bool(aligned), "answer": text,
                     "first_token": int(new[0]), "known": bool(known)})
    return {"keys": keys, "rows": rows}


def extract_cached(name: str, facts: list[dict]) -> dict:
    CACHE.mkdir(exist_ok=True)
    tag = hashlib.md5("\n".join(f["prompt"] for f in facts).encode()).hexdigest()[:8]
    path = CACHE / f"{name.replace('/', '__')}-{tag}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return {"keys": z["keys"], "rows": json.loads(str(z["rows"]))}
    m = load(name)
    t0 = time.time()
    out = extract(m, facts)
    free(m)
    np.savez(path, keys=out["keys"], rows=json.dumps(out["rows"]))
    known = sum(r["known"] for r in out["rows"])
    n_facts = sum(f.get("gen", True) for f in facts)
    print(f"extracted {name}: {known}/{n_facts} facts known, {len(facts)} prompts "
          f"({time.time() - t0:.0f}s)", flush=True)
    return out


# ---------------------------------------------------------------- the key fit

class Key:
    """ẑ_B = μ_B + s · R (z_A − μ_A), optionally inside top-k PC subspaces.

    With `groups` (one prompt-template label per row), the means are taken per
    template: ẑ_B = μ_B[t] + s · R (z_A − μ_A[t]) for a key from template t.
    The rotation and scale are still ONE shared map. This matters once the fit
    mixes sentence frames: a single global mean leaves every injected key offset
    from where the recipient's keys sit in the frame being injected into. That
    offset barely hurts nearest-neighbour retrieval (it is shared) but it breaks
    the swap. Template means come from fit subjects only."""

    def __init__(self, za: np.ndarray, zb: np.ndarray, k: int | None = None,
                 rng: np.random.Generator | None = None, groups: list[str] | None = None):
        if groups is None:
            self.mu_a, self.mu_b = za.mean(0), zb.mean(0)
            a, b = za - self.mu_a, zb - self.mu_b
        else:
            g = np.asarray(groups)
            self.mu_a = {t: za[g == t].mean(0) for t in set(groups)}
            self.mu_b = {t: zb[g == t].mean(0) for t in set(groups)}
            a = za - np.stack([self.mu_a[t] for t in groups])
            b = zb - np.stack([self.mu_b[t] for t in groups])
        if k is None:
            self.pa, self.pb = None, None
        else:
            self.pa = np.linalg.svd(a, full_matrices=False)[2][:k]  # [k, d_a]
            self.pb = np.linalg.svd(b, full_matrices=False)[2][:k]  # [k, d_b]
            a, b = a @ self.pa.T, b @ self.pb.T
        if rng is None:
            u, _, vt = np.linalg.svd(b.T @ a, full_matrices=False)
            self.R = u @ vt
        else:  # random semi-orthogonal map, same shape
            q, _ = np.linalg.qr(rng.standard_normal((max(b.shape[1], a.shape[1]),
                                                     min(b.shape[1], a.shape[1]))))
            self.R = q if b.shape[1] >= a.shape[1] else q.T
            self.R = self.R[: b.shape[1], : a.shape[1]]
        self.s = np.linalg.norm(b) / max(np.linalg.norm(a @ self.R.T), 1e-12)

    def apply(self, z: np.ndarray, group: str | None = None) -> np.ndarray:
        mu_a = self.mu_a[group] if isinstance(self.mu_a, dict) else self.mu_a
        mu_b = self.mu_b[group] if isinstance(self.mu_b, dict) else self.mu_b
        a = z - mu_a
        if self.pa is not None:
            a = a @ self.pa.T
        y = self.s * (a @ self.R.T)
        if self.pb is not None:
            y = y @ self.pb
        return mu_b + y


# ------------------------------------------------------------------ swapping

@torch.no_grad()
def swap_logits(model, prompt: str, pos: int, layer: int, vecs: np.ndarray | None) -> torch.Tensor:
    """Next-token logits after replacing the key at (layer, pos) with each of
    `vecs` (one batch row per vector). vecs=None runs the prompt untouched."""
    toks = model.to_tokens(prompt)
    if vecs is None:
        return model(toks, return_type="logits")[:, -1]
    toks = toks.repeat(len(vecs), 1)
    v = torch.tensor(vecs, device=toks.device, dtype=torch.float32)

    def hook(act, hook):
        act[:, pos, :] = v
        return act

    logits = model.run_with_hooks(
        toks, fwd_hooks=[(f"blocks.{layer}.hook_resid_pre", hook)], return_type="logits"
    )
    return logits[:, -1]


def swap_top1(model, prompt: str, pos: int, layer: int, vecs: np.ndarray) -> np.ndarray:
    return swap_logits(model, prompt, pos, layer, vecs).argmax(-1).cpu().numpy()


def top_k(model, logits: torch.Tensor, k: int = 5) -> list[list[list]]:
    """Per row: [[token_text, probability], ...] for the k likeliest tokens."""
    p = torch.softmax(logits.float(), -1)
    vals, ids = p.topk(k, -1)
    return [[[model.to_string(int(i)), round(float(v), 4)] for v, i in zip(vr, ir)]
            for vr, ir in zip(vals.cpu(), ids.cpu())]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="EleutherAI/pythia-1.4b")
    ap.add_argument("--recipient", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--fractions", default=",".join(map(str, FRACTIONS)))
    # "all" adds the neutral sentences and fit-only subjects: ten times the
    # pairs and better retrieval, but a much worse swap (see docs §4).
    ap.add_argument("--fit", choices=("relation", "all"), default="relation",
                    help="fit the rotation on the relation prompts of non-test subjects "
                         "(default), or on every prompt from non-test subjects")
    ap.add_argument("--template-center", action="store_true",
                    help="one mean per prompt template instead of one per model "
                         "(made no difference with --fit relation; did not rescue --fit all)")
    ap.add_argument("--gallery", action="store_true",
                    help="also write the site's replay file (frontend/public/gallery/key-swap.json)")
    args = ap.parse_args()
    fractions = [float(x) for x in args.fractions.split(",")]

    facts = all_facts()
    A = extract_cached(args.donor, facts)
    B = extract_cached(args.recipient, facts)
    La, Lb = A["keys"].shape[1], B["keys"].shape[1]

    usable = [i for i in range(len(facts)) if A["rows"][i]["aligned"] and B["rows"][i]["aligned"]]
    known = [i for i in usable if A["rows"][i]["known"] and B["rows"][i]["known"]]
    print(f"{len(usable)} usable prompts, {len(known)} facts known by both", flush=True)

    # Hold out by subject, across all relations. The demo subjects are forced
    # into the held-out half; the rest of the split is random.
    rng = np.random.default_rng(SEED)
    known_subj = {facts[i]["subject"] for i in known}
    demo_subj = {s for names in DEMO.values() for s in names if s in known_subj}
    subjects = sorted(known_subj - demo_subj)
    rng.shuffle(subjects)
    test_subj = demo_subj | set(subjects[: max(0, len(known_subj) // 2 - len(demo_subj))])
    fit_idx = [i for i in usable if facts[i]["subject"] not in test_subj
               and (args.fit == "all" or facts[i]["gen"])]
    test_idx = [i for i in known if facts[i]["subject"] in test_subj]
    print(f"fit on {len(fit_idx)} prompts ({args.fit}, "
          f"{'per-template' if args.template_center else 'global'} centring); "
          f"test on {len(test_idx)} known facts ({len(test_subj)} held-out subjects)", flush=True)

    # Optionally each prompt template gets its own mean (estimated on fit
    # subjects only) while the rotation and scale stay shared: a test key is
    # centred with its template's donor mean and re-centred with the
    # recipient's mean for the same template.
    groups = [facts[i]["template"] for i in fit_idx] if args.template_center else None
    tpl = (lambda y: facts[y]["template"]) if args.template_center else (lambda y: None)

    def fit(za, zb, **kw) -> Key:
        return Key(za, zb, groups=groups, **kw)

    # Target/source pairs within a relation whose answers differ for B.
    pairs = []
    by_rel = {}
    for i in test_idx:
        by_rel.setdefault(facts[i]["rel"], []).append(i)
    for rel, idx in by_rel.items():
        for x in idx:
            srcs = [y for y in idx if y != x
                    and B["rows"][y]["first_token"] != B["rows"][x]["first_token"]]
            rng.shuffle(srcs)
            pairs += [(x, y) for y in srcs[:N_SOURCES]]
    print(f"{len(pairs)} swap pairs: {', '.join(f'{r} {len(v)}' for r, v in by_rel.items())}",
          flush=True)

    model = load(args.recipient)

    def run(layer: int, vec_for) -> dict:
        """Swap rate (B says Y's answer) and keep rate (B still says X's)."""
        hit = keep = 0
        rel_hit, rel_n = {}, {}
        by_target = {}
        for x, y in pairs:
            by_target.setdefault(x, []).append(y)
        for x, ys in by_target.items():
            vecs = np.stack([vec_for(y) for y in ys])
            top = swap_top1(model, facts[x]["prompt"], B["rows"][x]["pos"], layer, vecs)
            rel = facts[x]["rel"]
            for y, t in zip(ys, top):
                h = int(t == B["rows"][y]["first_token"])
                hit += h
                keep += int(t == B["rows"][x]["first_token"])
                rel_hit[rel] = rel_hit.get(rel, 0) + h
                rel_n[rel] = rel_n.get(rel, 0) + 1
        return {"swap": hit / len(pairs), "keep": keep / len(pairs),
                "by_rel": {r: rel_hit[r] / rel_n[r] for r in rel_n}}

    def mean_runs(runs: list[dict]) -> dict:
        return {"swap": float(np.mean([r["swap"] for r in runs])),
                "keep": float(np.mean([r["keep"] for r in runs])),
                "by_rel": {k: float(np.mean([r["by_rel"][k] for r in runs]))
                           for k in runs[0]["by_rel"]}}

    results = {"donor": args.donor, "recipient": args.recipient,
               "n_fit": len(fit_idx), "n_test_facts": len(test_idx),
               "n_pairs": len(pairs), "n_known": len(known), "n_usable": len(usable),
               "depth": [], "dims": []}
    best = None
    for f in fractions:
        la, lb = round(f * (La - 1)), round(f * (Lb - 1))
        za, zb = A["keys"][fit_idx, la], B["keys"][fit_idx, lb]
        key = fit(za, zb)
        rand = [fit(za, zb, rng=np.random.default_rng(100 + r)) for r in range(N_RANDOM)]
        t0 = time.time()
        row = {
            "fraction": f, "layer_a": la, "layer_b": lb,
            "self": run(lb, lambda y: B["keys"][y, lb]),
            "transfer": run(lb, lambda y: key.apply(A["keys"][y, la], tpl(y))),
            "random": mean_runs([run(lb, lambda y, r=r: r.apply(A["keys"][y, la], tpl(y)))
                                 for r in rand]),
        }
        results["depth"].append(row)
        print(f"depth {f:.1f} (A L{la}, B L{lb}): self {row['self']['swap']:.2f}  "
              f"transfer {row['transfer']['swap']:.2f}  random {row['random']['swap']:.2f}  "
              f"[keep: self {row['self']['keep']:.2f} transfer {row['transfer']['keep']:.2f} "
              f"random {row['random']['keep']:.2f}]  ({time.time() - t0:.0f}s)", flush=True)
        if best is None or row["transfer"]["swap"] > best["transfer"]["swap"]:
            best = row

    la, lb = best["layer_a"], best["layer_b"]
    za, zb = A["keys"][fit_idx, la], B["keys"][fit_idx, lb]
    demo_key, demo_k, demo_rate = fit(za, zb), None, best["transfer"]["swap"]
    for k in DIMS:
        if k >= min(len(fit_idx), za.shape[1], zb.shape[1]):
            break
        key = fit(za, zb, k=k)
        r = run(lb, lambda y: key.apply(A["keys"][y, la], tpl(y)))
        results["dims"].append({"k": k, **r})
        print(f"  k={k:4d}: transfer {r['swap']:.2f}", flush=True)
        if r["swap"] > demo_rate:
            demo_key, demo_k, demo_rate = key, k, r["swap"]
    results["best_fraction"] = best["fraction"]
    results["demo_k"] = demo_k
    results["fit"] = args.fit
    results["centering"] = "per-template" if args.template_center else "global"

    out = HERE / "key_swap_results.json"
    prev = json.loads(out.read_text()) if out.exists() else []
    prev = [p for p in prev if (p["donor"], p["recipient"]) != (args.donor, args.recipient)]
    out.write_text(json.dumps(prev + [results], indent=2))
    print(f"wrote {out}")

    if args.gallery:
        write_gallery(args, model, facts, A, B, test_idx, results, best,
                      demo_key, demo_k, fit(za, zb, rng=np.random.default_rng(100)), tpl)


def write_gallery(args, model, facts, A, B, test_idx, results, best,
                  demo_key, demo_k, rand_key, tpl) -> None:
    """Static replay data for the site: rates plus, for a few well-known
    held-out subjects, the recipient's top-5 next tokens for every
    target x source swap under each condition."""
    la, lb = best["layer_a"], best["layer_b"]
    demos = []
    for rel, names in DEMO.items():
        idx = {}
        for s in names:
            i = next((i for i in test_idx if facts[i]["subject"] == s and facts[i]["rel"] == rel), None)
            if i is not None:
                idx[s] = i
        subs = list(idx)
        if len(subs) < 3:
            continue
        baseline, cells = {}, {}
        for x in subs:
            i = idx[x]
            prompt, pos = facts[i]["prompt"], B["rows"][i]["pos"]
            baseline[x] = top_k(model, swap_logits(model, prompt, pos, lb, None))[0]
            ys = [y for y in subs if y != x]
            conds = {
                "self": np.stack([B["keys"][idx[y], lb] for y in ys]),
                "transfer": np.stack([demo_key.apply(A["keys"][idx[y], la], tpl(idx[y])) for y in ys]),
                "random": np.stack([rand_key.apply(A["keys"][idx[y], la], tpl(idx[y])) for y in ys]),
            }
            tops = {c: top_k(model, swap_logits(model, prompt, pos, lb, v)) for c, v in conds.items()}
            for j, y in enumerate(ys):
                cells[f"{x}|{y}"] = {c: tops[c][j] for c in conds}
        demos.append({
            "relation": rel, "template": RELATIONS[rel], "subjects": subs,
            "answers": {s: B["rows"][idx[s]]["answer"].strip() for s in subs},
            "donorAnswers": {s: A["rows"][idx[s]]["answer"].strip() for s in subs},
            "baseline": baseline, "cells": cells,
        })
        print(f"demo {rel}: {len(subs)} subjects", flush=True)

    rate = lambda r: round(r["swap"], 4)
    data = {
        "donor": args.donor, "recipient": args.recipient,
        "donorLabel": LABELS.get(args.donor, args.donor),
        "recipientLabel": LABELS.get(args.recipient, args.recipient),
        "nLayersA": int(A["keys"].shape[1]), "nLayersB": int(B["keys"].shape[1]),
        "dA": int(A["keys"].shape[2]), "dB": int(B["keys"].shape[2]),
        "nFit": results["n_fit"], "nTestFacts": results["n_test_facts"],
        "nPairs": results["n_pairs"], "nKnown": results["n_known"],
        "depth": [{"fraction": d["fraction"], "layerA": d["layer_a"], "layerB": d["layer_b"],
                   "self": rate(d["self"]), "transfer": rate(d["transfer"]),
                   "random": rate(d["random"])} for d in results["depth"]],
        "dims": [{"k": d["k"], "swap": rate(d)} for d in results["dims"]],
        "best": {"fraction": best["fraction"], "layerA": la, "layerB": lb, "k": demo_k},
        "byRelation": {r: {"self": round(best["self"]["by_rel"][r], 4),
                           "transfer": round(best["transfer"]["by_rel"][r], 4),
                           "random": round(best["random"]["by_rel"][r], 4)}
                       for r in best["self"]["by_rel"]},
        "demos": demos,
    }
    GALLERY.write_text(json.dumps(data))
    print(f"wrote {GALLERY} ({GALLERY.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
