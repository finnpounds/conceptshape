"use client";

// The functional half of Plato's Key: rotate a DONOR model's key for subject Y
// into a RECIPIENT model's prompt about subject X and watch the recipient
// recall Y's fact. Precomputed offline on 1.5B models (see lib/keySwap.ts).

import { useEffect, useState } from "react";
import { useExplorerStore } from "@/store/explorer";
import { useUIStore } from "@/store/ui";
import {
  answerWord,
  loadKeySwap,
  tokenStarts,
  type KeySwapData,
  type KeySwapDemo,
  type TokenProb,
} from "@/lib/keySwap";

const REL_TITLE: Record<string, string> = {
  capital: "Capitals",
  language: "Languages",
  city_country: "Cities",
};
const REL_NOUN: Record<string, string> = {
  capital: "capital",
  language: "language",
  city_country: "city → country",
};
const HIT = "#7ee787";
const KEEP = "#f0b35a";
const pct = (x: number) => `${Math.round(x * 100)}%`;

/** Qwen often predicts fill-in-the-blank underscores here; say so rather than
 *  showing a bare "__" that reads like a rendering glitch. */
function showToken(tok: string): string {
  const t = tok.trim();
  if (!t) return "␣";
  if (/^_+$/.test(t)) return "___ (blank)";
  return t;
}

function Bars({ top, target, source }: { top: TokenProb[]; target: string; source: string }) {
  const max = Math.max(...top.map((t) => t[1]), 1e-6);
  return (
    <ol className="swap-bars">
      {top.map(([tok, p], i) => {
        const isSrc = tokenStarts(tok, source);
        const isTgt = !isSrc && tokenStarts(tok, target);
        const color = isSrc ? HIT : isTgt ? KEEP : undefined;
        return (
          <li key={i} className="swap-bar-row">
            <span className="swap-tok" style={{ color }}>{showToken(tok)}</span>
            <span className="swap-bar-track">
              <span className="swap-bar"
                style={{ width: `${(p / max) * 100}%`, background: color ?? "var(--text-dim)" }} />
            </span>
            <span className="swap-p">{pct(p)}</span>
          </li>
        );
      })}
    </ol>
  );
}

function verdict(top: TokenProb[], targetAns: string, sourceAns: string) {
  const t = top[0]?.[0] ?? "";
  if (tokenStarts(t, sourceAns)) return { text: `→ ${answerWord(sourceAns)}`, cls: "hit" };
  if (tokenStarts(t, targetAns)) return { text: `→ still ${answerWord(targetAns)}`, cls: "keep" };
  return { text: `→ ${showToken(t)}`, cls: "miss" };
}

function SwapDemo({ data, demo }: { data: KeySwapData; demo: KeySwapDemo }) {
  const [target, setTarget] = useState(demo.subjects[0]);
  const [source, setSource] = useState(demo.subjects[1]);

  // Reset the pickers when the relation tab changes.
  useEffect(() => {
    setTarget(demo.subjects[0]);
    setSource(demo.subjects[1]);
  }, [demo]);

  const pickTarget = (t: string) => {
    setTarget(t);
    if (t === source) setSource(demo.subjects.find((s) => s !== t) ?? source);
  };

  const cell = demo.cells[`${target}|${source}`];
  const base = demo.baseline[target]?.[0];
  const overall = data.byRelation[demo.relation];
  const [before, after] = demo.template.split("{}");
  const tAns = demo.answers[target] ?? "";
  const sAns = demo.answers[source] ?? "";
  if (!cell) return null;

  const conds = [
    {
      id: "transfer" as const,
      title: `${data.donorLabel}’s key, rotated`,
      sub: "one rotation, fit on other subjects",
      color: "#ff6b6b",
    },
    { id: "self" as const, title: `${data.recipientLabel}’s own key`, sub: "the ceiling", color: "#69d2e7" },
    { id: "random" as const, title: "random rotation", sub: "control", color: "var(--text-secondary)" },
  ];

  return (
    <>
      <div className="swap-prompt">
        {before}
        <select className="swap-select" value={target} onChange={(e) => pickTarget(e.target.value)}
          aria-label="Subject of the recipient's prompt">
          {demo.subjects.map((s) => <option key={s} value={s}>{s}</option>)}
        </select>
        {after} …
      </div>
      {base && (
        <p className="swap-baseline">
          On its own, {data.recipientLabel} says <b style={{ color: KEEP }}>{showToken(base[0])}</b> ({pct(base[1])}).
        </p>
      )}

      <div className="swap-sources" role="radiogroup" aria-label="Swap in the key for">
        <span className="swap-sources-label">Swap in the key for</span>
        {demo.subjects.filter((s) => s !== target).map((s) => (
          <button key={s} role="radio" aria-checked={s === source}
            className={`swap-chip ${s === source ? "active" : ""}`} onClick={() => setSource(s)}>
            {s}
          </button>
        ))}
      </div>

      <div className="swap-cols">
        {conds.map((c) => {
          const top = cell[c.id];
          const v = verdict(top, tAns, sAns);
          return (
            <div key={c.id} className="swap-col">
              <div className="swap-col-title" style={{ color: c.color }}>{c.title}</div>
              <div className="swap-col-sub">{c.sub}</div>
              <div className={`swap-verdict ${v.cls}`}>{v.text}</div>
              <Bars top={top} target={tAns} source={sAns} />
            </div>
          );
        })}
      </div>
      <p className="swap-legend">
        <span style={{ color: HIT }}>■</span> {source}’s answer ({answerWord(sAns)}) ·{" "}
        <span style={{ color: KEEP }}>■</span> {target}’s answer ({answerWord(tAns)})
      </p>
      {overall && (
        <p className="swap-overall">
          These are well-known subjects, which swap better than average. Across every held-out{" "}
          {REL_NOUN[demo.relation] ?? demo.relation} swap:
          rotated <b style={{ color: "#ff6b6b" }}>{pct(overall.transfer)}</b> · own key{" "}
          <b style={{ color: "#69d2e7" }}>{pct(overall.self)}</b> · random {pct(overall.random)}.
        </p>
      )}
    </>
  );
}

export default function KeySwapStage() {
  const open = useExplorerStore((s) => s.keySwapOpen);
  const viewMode = useExplorerStore((s) => s.viewMode);
  const setOpen = useExplorerStore((s) => s.setKeySwapOpen);
  const touring = useUIStore((s) => s.tourIndex !== null);
  const [data, setData] = useState<KeySwapData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [rel, setRel] = useState(0);

  useEffect(() => {
    if (!open || data) return;
    loadKeySwap().then(setData, (e: Error) => setError(e.message));
  }, [open, data]);

  // During the tour, keep the stage clear of the caption card at the bottom
  // (its height depends on the step's text and the window width).
  const [tourCardH, setTourCardH] = useState(0);
  useEffect(() => {
    if (!touring || !open) return;
    const card = document.querySelector<HTMLElement>(".tour-card");
    if (!card) return;
    const ro = new ResizeObserver(() => setTourCardH(card.offsetHeight));
    ro.observe(card);
    return () => ro.disconnect();
  }, [touring, open]);

  if (!open || viewMode !== "align") return null;

  const best = data?.depth.find((d) => d.fraction === data.best.fraction);
  const bestDims = data?.dims.reduce<{ k: number; swap: number } | null>(
    (m, d) => (!m || d.swap > m.swap ? d : m), null);
  const headline = best && bestDims && bestDims.swap > best.transfer
    ? { rate: bestDims.swap, note: `top ${bestDims.k} principal components` }
    : best ? { rate: best.transfer, note: "full key" } : null;

  return (
    <section className="swap-stage" aria-label="Plato's Key fact swap"
      style={touring && tourCardH ? { maxHeight: `calc(100% - ${tourCardH + 56}px)` } : undefined}>
      <div className="swap-head">
        <div>
          <div className="swap-kicker">The key swap · precomputed on 1.5B models</div>
          <h2 className="swap-title">
            {data ? <>{data.donorLabel} <span className="swap-arrow">→</span> {data.recipientLabel}</> : "Loading…"}
          </h2>
        </div>
        <button className="swap-close" onClick={() => setOpen(false)} aria-label="Close the key swap">✕</button>
      </div>

      {error && <p className="error-message">{error}</p>}

      {data && (
        <>
          {!touring && (
            <p className="swap-intro">
              Take the hidden state {data.donorLabel} builds for a subject, rotate it into{" "}
              {data.recipientLabel} with one fitted rotation, and put it where{" "}
              {data.recipientLabel} was holding a different subject. Does {data.recipientLabel} now
              recall the new subject’s fact?
            </p>
          )}

          {data.demos.length > 1 && (
            <div className="method-toggle swap-tabs">
              {data.demos.map((d, i) => (
                <button key={d.relation} className={`method-btn ${i === rel ? "active" : ""}`}
                  onClick={() => setRel(i)}>
                  {REL_TITLE[d.relation] ?? d.relation}
                </button>
              ))}
            </div>
          )}

          {data.demos[rel] && <SwapDemo data={data} demo={data.demos[rel]} />}

          {best && headline && (
            <div className="swap-stats">
              <div className="swap-stat">
                <span className="swap-stat-big" style={{ color: "#ff6b6b" }}>{pct(headline.rate)}</span>
                <span className="swap-stat-label">rotated key flips the answer<br />({headline.note})</span>
              </div>
              <div className="swap-stat">
                <span className="swap-stat-big" style={{ color: "#69d2e7" }}>{pct(best.self)}</span>
                <span className="swap-stat-label">{data.recipientLabel}’s own key<br />(ceiling)</span>
              </div>
              <div className="swap-stat">
                <span className="swap-stat-big" style={{ color: "var(--text-secondary)" }}>{pct(best.random)}</span>
                <span className="swap-stat-label">random rotation<br />(control)</span>
              </div>
              <div className="swap-depth" aria-label="Rotated-key swap rate by depth">
                {data.depth.map((d) => (
                  <span key={d.fraction} className="swap-depth-col"
                    title={`depth ${pct(d.fraction)} (L${d.layerA} → L${d.layerB}): rotated ${pct(d.transfer)} · own key ${pct(d.self)} · random ${pct(d.random)}`}>
                    <span className="swap-depth-self" style={{ height: `${d.self * 100}%` }} />
                    <span className="swap-depth-bar" style={{ height: `${Math.max(2, d.transfer * 100)}%` }} />
                  </span>
                ))}
                <span className="swap-depth-label">by depth</span>
              </div>
            </div>
          )}

          <p className="lens-hint swap-foot">
            {data.nPairs.toLocaleString("en-US")} swaps among {data.nTestFacts} held-out facts, injected at{" "}
            {best ? `${pct(best.fraction)} depth (L${best.layerA} → L${best.layerB})` : "the best depth"}.
            The rotation was fit on {data.nFit} keys from <i>other</i> subjects; every subject
            here was held out, and both models answer every fact shown correctly on their own.
            These models are too big for the free live backend, so this is replayed from an
            offline run.
          </p>
        </>
      )}
    </section>
  );
}
