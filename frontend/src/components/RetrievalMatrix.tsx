"use client";

import { useEffect, useRef, useState } from "react";

/** Display blend of the two matrices: morph 0 = random rotation, 1 = fitted key. */
function blend(aligned: number[][], random: number[][], morph: number, r: number, c: number) {
  return (1 - morph) * (random[r]?.[c] ?? 99) + morph * (aligned[r]?.[c] ?? 99);
}

/**
 * Plato's Key retrieval matrix. Row i = donor word i mapped into the
 * recipient's space; column j = recipient word j; brightness = how close
 * (each row normalised so its nearest recipient word is brightest).
 * Full-dimensional distances — nothing projected — so this, not the 3D
 * shadow, is the faithful picture of the result. A working key lights up the
 * diagonal; a random rotation (morph = 0) leaves noise.
 */
export default function RetrievalMatrix({
  heatAligned,
  heatRandom,
  morph,
  words,
  donor,
  recipient,
}: {
  heatAligned: number[][]; // [n][n] 0 = nearest in row … 99 = farthest
  heatRandom: number[][];
  morph: number; // 0 = random rotation, 1 = fitted key
  words: string[];
  donor: string;
  recipient: string;
}) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState(0);
  const [hover, setHover] = useState<{ r: number; c: number } | null>(null);
  const n = words.length;

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setSize(el.clientWidth));
    ro.observe(el);
    setSize(el.clientWidth);
    return () => ro.disconnect();
  }, []);

  const value = (r: number, c: number) => blend(heatAligned, heatRandom, morph, r, c);

  useEffect(() => {
    const cv = canvasRef.current;
    if (!cv || n === 0 || size === 0) return;
    const dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(size * dpr);
    cv.height = Math.round(size * dpr);
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const cell = size / n;
    // background #0d0d14 → recipient cyan #69d2e7; the 4th power keeps only
    // each row's few nearest words lit, so a diagonal reads at a glance.
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const t = Math.pow(1 - blend(heatAligned, heatRandom, morph, r, c) / 99, 4);
        const R = Math.round(13 + (105 - 13) * t);
        const G = Math.round(13 + (210 - 13) * t);
        const B = Math.round(20 + (231 - 20) * t);
        ctx.fillStyle = `rgb(${R},${G},${B})`;
        ctx.fillRect(c * cell, r * cell, Math.ceil(cell), Math.ceil(cell));
      }
    }
    if (hover) {
      ctx.strokeStyle = "rgba(255,255,255,0.45)";
      ctx.lineWidth = 1;
      ctx.strokeRect(0.5, hover.r * cell + 0.5, size - 1, cell - 1);
      ctx.strokeRect(hover.c * cell + 0.5, 0.5, cell - 1, size - 1);
    }
  }, [heatAligned, heatRandom, morph, n, size, hover]);

  const onMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (n === 0 || size === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const c = Math.floor(((e.clientX - rect.left) / rect.width) * n);
    const r = Math.floor(((e.clientY - rect.top) / rect.height) * n);
    if (r >= 0 && r < n && c >= 0 && c < n) setHover({ r, c });
  };

  let hoverText = "hover a cell · rows: mapped donor words · columns: recipient words";
  if (hover) {
    const v = value(hover.r, hover.c);
    let rank = 1;
    for (let c = 0; c < n; c++) if (value(hover.r, c) < v) rank++;
    hoverText =
      `${donor} “${words[hover.r]}” vs ${recipient} “${words[hover.c]}” — ` +
      `${rank === 1 ? "nearest" : `#${rank} nearest`} of ${n}`;
  }

  return (
    <div className="retrieval-matrix" ref={wrapRef}>
      <canvas
        ref={canvasRef}
        className="retrieval-canvas"
        style={{ width: size, height: size }}
        onMouseMove={onMove}
        onMouseLeave={() => setHover(null)}
      />
      <p className="retrieval-hover">{hoverText}</p>
    </div>
  );
}
