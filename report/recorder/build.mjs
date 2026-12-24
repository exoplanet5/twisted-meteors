// Builds the isometric strip-chart recorder for the report page: report/recorder.json (static drawing, camera, constants, styles, kit source).
// The live part is report/recorder_live.js. Needs the Anatomy kit: node report/recorder/build.mjs   (ANATOMY_KIT=<path> if it is not in ~/.claude/skills/anatomy)
import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { homedir } from "node:os";

const KIT = process.env.ANATOMY_KIT || join(homedir(), ".claude/skills/anatomy");
const k = await import(join(KIT, "kit/iso-kit.mjs"));
const G = await import(join(KIT, "kit/lathe.mjs"));
const { kitScript } = await import(join(KIT, "scripts/inline-kit.mjs"));
const HERE = dirname(fileURLToPath(import.meta.url));

const WIDTH = 640, HEIGHT = 336;
const BASE = { x: -146, y: -72, w: 292, d: 144, r: 8 }, BASE_H = 10, FOOT_H = 5;
const CH = { x: -92, y: -44, w: 184, d: 88, r: 4 }, TOP = 28;                       // chassis; its top is the platen
const HALF = 22, PAPER = { x: -112, y: -HALF, w: 224, d: HALF * 2, r: 0.3 }, PZ = TOP + 0.5;   // paper strip and the height of its top
const ROLL_X = 112, SUPPLY_R = 12, TAKE_R = 9;
const PEN_X = -34, AMP = 6, END_X = 112, GRID = 12;
const RAIL_X = PEN_X - 8, POST_Y = 38.5, POST_IN = 36, RAIL_Z = 50, RAIL_H = 3, CAR = 7, COIL_R = 3.6;
const CONSOLE = { x: -70, y: 50, w: 140, d: 17, r: 3 }, CON_H = 7, SLOT = { x: -52, y: 59, w: 66, d: 4, r: 2 }, TRAVEL = SLOT.w - 8;

const P = k.fitProjection([...k.boxCorners(BASE, -BASE_H - FOOT_H, 0), [RAIL_X, -POST_Y, 62], [RAIL_X, POST_Y, 62], [ROLL_X + 12, 40, 28], [-ROLL_X - 12, -30, 30]], WIDTH, HEIGHT, { pad: 18, azimuth: 58 });
const at = (p) => k.iso(p, P), S = (paths, style) => k.solidSvg(paths, style), L = (d, style) => k.lineSvg(d, style), D = (pts, style) => k.dotsSvg(pts, style);
const byDepth = (pts) => [...pts].sort((a, b) => k.depthOf([a[0], a[1], 0], P) - k.depthOf([b[0], b[1], 0], P));

function base() {
  const out = [`<path class="iso-halo" d="${k.haloOf(BASE, -BASE_H - FOOT_H, BASE_H, P)}"/>`];
  for (const [x, y] of byDepth(k.corners(BASE, 22))) { out.push(S(k.cylinder(x, y, 7, -BASE_H - FOOT_H, 1.6, P, 28), { tone: "lo" })); out.push(S(k.cylinder(x, y, 5.4, -BASE_H - FOOT_H + 1.6, FOOT_H - 1.6, P, 28), { tone: "mid" })); }
  out.push(S(k.slabOf(BASE, -BASE_H, BASE_H, P, 8, 1.6), { tone: "mid" }));
  out.push(L(k.planOutline(k.insetPlan(BASE, 5), 0, P), { tone: "lo" }));
  const screws = k.corners(BASE, 11); out.push(L(screws.map(([x, y]) => k.ring(x, y, 2.2, 0, P, 16)).join(""), { tone: "lo" })); out.push(D(screws.map(([x, y]) => at([x, y, 0])), { size: 0.5 }));
  return out.join("");
}

// a paper roll between two cheeks, its axis along y; `knob` adds the hand-feed knob of the take-up side
function roll(cx, r, knob) {
  const zc = TOP - r, F = G.frameAlong([cx, 0, zc], [0, 1, 0]), out = [];
  const cheek = (y) => S(k.slabOf({ x: cx - 4, y, w: 8, d: 3, r: 1 }, 0, zc + 6, P, 3, 0.4), { tone: "mid" });
  out.push(cheek(-28));
  out.push(S(G.disc(-HALF, HALF, r, F, P), { tone: "hi", crease: "lo" }));
  const rings = []; for (let q = r - 2; q > 3.4; q -= 2) rings.push(G.circleOf(F, HALF, q, P)); out.push(L(rings.join(""), { tone: "faint" })); out.push(L(G.circleOf(F, HALF, 2.8, P), { tone: "mid" }));
  out.push(cheek(25));
  out.push(D([at([cx, 28, 3]), at([cx, 28, zc + 3.6])], { size: 0.4 }));
  if (knob) { out.push(S(G.disc(28, 32, 1.5, F, P), { tone: "mid", crease: "none" })); out.push(S(G.disc(32, 36, 5, F, P), { tone: "mid" })); out.push(k.fadedSvg(G.ribsOf(F, 32, 36, 5, 30, P, { fade: [0.04, 0.42] }), { tone: "lo" })); out.push(D([at([cx, 36, zc])], { size: 0.5, tone: "hi" })); }
  else { out.push(S(G.disc(28, 30, 2.6, F, P), { tone: "mid" })); out.push(D([at([cx, 30, zc])], { size: 0.45 })); }
  return out.join("");
}

function chassis() {
  const out = [];
  out.push(S(k.slabOf(CH, 0, TOP, P, 6, 1.2), { tone: "mid", inner: L(k.sideSeam(CH, 5, P, 6), { tone: "faint" }) }));
  out.push(L(k.planOutline(k.insetPlan(CH, 3), TOP, P, 6), { tone: "faint" }));
  out.push(D(k.corners(CH, 7).map(([x, y]) => at([x, y, TOP])), { size: 0.5 }));
  for (const y of [-HALF - 2.8, HALF + 0.8]) { out.push(S(k.slabOf({ x: -88, y, w: 176, d: 2, r: 0.8 }, TOP, 1.5, P, 3, 0.3), { tone: "mid" })); out.push(D([-80, -40, 0, 40, 80].map((x) => at([x, y + 1, TOP + 1.5])), { size: 0.35, tone: "lo" })); }
  const strip = { x: -84, y: 27.5, w: 168, d: 4.5, r: 1 };
  out.push(S(k.slabOf(strip, TOP, 0.6, P, 3), { tone: "lo", crease: "none" }));
  const t = k.topTicks(strip.x + 4, strip.x + strip.w - 4, 4, 5, strip.y + 0.7, TOP + 0.6, [1.6, 3], P); out.push(L(t.minor, { tone: "lo" }), L(t.major, { tone: "mid" }));
  out.push(D([at([strip.x + 2, strip.y + 2.25, TOP + 0.6]), at([strip.x + strip.w - 2, strip.y + 2.25, TOP + 0.6])], { size: 0.4 }));
  return out.join("");
}

function consoleDesk() {
  const out = [];
  out.push(S(k.slabOf(CONSOLE, 0, CON_H, P, 5, 0.8), { tone: "mid" }));
  out.push(L(k.planOutline(k.insetPlan(CONSOLE, 2.4), CON_H, P, 5), { tone: "faint" }));
  out.push(L(k.planOutline(SLOT, CON_H, P, 5), { tone: "lo" }));
  const strip = { x: SLOT.x - 2, y: 52.6, w: SLOT.w + 4, d: 4, r: 1 };
  out.push(S(k.slabOf(strip, CON_H, 0.5, P, 3), { tone: "lo", crease: "none" }));
  const t = k.topTicks(SLOT.x + 4, SLOT.x + 4 + TRAVEL, TRAVEL / 30, 10, strip.y + 0.6, CON_H + 0.5, [1.4, 2.8], P); out.push(L(t.minor, { tone: "lo" }), L(t.major, { tone: "hi" }));
  const plate = { x: 26, y: 54, w: 34, d: 9, r: 1 };
  out.push(S(k.slabOf(plate, CON_H, 0.7, P, 3), { tone: "lo", crease: "none" })); out.push(L(k.planOutline(k.insetPlan(plate, 1.4), CON_H + 0.7, P, 3), { tone: "faint" }));
  out.push([[20, 2.6], [14, 4.5], [17, 6.4]].map(([w, dy]) => L(k.lineOnTop([plate.x + 6, plate.y + dy], [plate.x + 6 + w, plate.y + dy], CON_H + 0.7, P), { tone: "lo", free: true })).join(""));
  out.push(D([at([plate.x + 3, plate.y + 4.5, CON_H + 0.7]), at([plate.x + plate.w - 3, plate.y + 4.5, CON_H + 0.7])], { size: 0.4 }));
  out.push(S(k.cylinder(-62, 58.5, 2.4, CON_H, 1.6, P, 18), { tone: "mid" })); out.push(D([at([-62, 58.5, CON_H + 1.6])], { size: 0.7, tone: "hi", pulse: true }));
  return out.join("");
}

function slider() {                                                                    // built at the slow end of the slot
  const x = SLOT.x + 4, y = SLOT.y + 2, out = [];
  out.push(S(k.slabOf({ x: x - 3.4, y: y - 4, w: 6.8, d: 8, r: 1.6 }, CON_H, 1.6, P, 3, 0.3), { tone: "mid" }));
  out.push(S(k.cylinder(x, y, 2.7, CON_H + 1.6, 5, P, 22), { tone: "hi", crease: "lo" })); out.push(L(k.knurl(x, y, 2.7, CON_H + 1.6, CON_H + 6.6, 18, P), { tone: "lo" }));
  out.push(L(k.lineOnTop([x, y], [x, y - 2.7], CON_H + 6.6, P), { tone: "hi" })); out.push(D([at([x, y, CON_H + 6.6])], { size: 0.45, tone: "hi" }));
  return out.join("");
}

function posts() {
  const out = [];
  for (const y of [-POST_Y, POST_Y]) { out.push(S(k.cylinder(RAIL_X, y, 4, TOP, 2, P, 24), { tone: "mid" })); out.push(S(k.cylinder(RAIL_X, y, 2.6, TOP + 2, RAIL_Z - TOP - 2, P, 22), { tone: "mid", crease: "none" })); out.push(L(k.sideArc(RAIL_X, y, 2.6, TOP + 12, P, 14), { tone: "faint" })); }
  return out.join("");
}
const RAIL = { x: RAIL_X - 2, y: -POST_Y - 3, w: 4, d: POST_Y * 2 + 6, r: 1.4 };
const rail = () => S(k.slabOf(RAIL, RAIL_Z, RAIL_H, P, 3, 0.4), { tone: "mid" });
const caps = () => [-POST_Y, POST_Y].map((y) => S(k.cylinder(RAIL_X, y, 2.2, RAIL_Z + RAIL_H, 1.2, P, 18), { tone: "mid" }) + D([at([RAIL_X, y, RAIL_Z + RAIL_H + 1.2])], { size: 0.45 })).join("");
const stopsOnRail = () => [-POST_IN, POST_IN - 2].map((y) => S(k.slabOf({ x: RAIL_X - 3.2, y, w: 6.4, d: 2, r: 0.8 }, RAIL_Z - 1.2, RAIL_H + 2.4, P, 2), { tone: "mid", crease: "none" }));

function carriage() {                                                                   // built at y = 0, moved with translateAlong
  const out = [], zt = RAIL_Z + RAIL_H, body = { x: RAIL_X - 5, y: -CAR, w: 10, d: CAR * 2, r: 2 };
  out.push(S(k.slabOf(body, zt, 5, P, 4, 0.6), { tone: "mid" }));
  out.push(D(k.corners(body, 2.4).map(([x, y]) => at([x, y, zt + 5])), { size: 0.4, tone: "lo" }));
  out.push(S(k.slabOf({ x: RAIL_X + 5, y: -2, w: PEN_X - 2.4 - (RAIL_X + 5), d: 4, r: 0.8 }, zt + 1.5, 2.4, P, 2, 0.3), { tone: "mid" }));
  out.push(S(k.cylinder(PEN_X, 0, 0.9, PZ, 42 - PZ, P, 12), { tone: "hi", crease: "none", lit: true }));
  out.push(S(k.cylinder(PEN_X, 0, 2.4, 42, 16, P, 20), { tone: "hi", crease: "lo" })); out.push(L(k.sideArc(PEN_X, 0, 2.4, 46, P, 12) + k.sideArc(PEN_X, 0, 2.4, 54, P, 12), { tone: "faint" }));
  out.push(S(k.cylinder(PEN_X, 0, 1.5, 58, 1.6, P, 14), { tone: "mid" })); out.push(D([at([PEN_X, 0, 59.6])], { size: 0.4, tone: "hi" }));
  return out.join("");
}

// small things that stand on the base: a round level, a stand with two spare pens, two binding posts for the pen drive
function fittings() {
  const out = [];
  out.push(S(k.cylinder(-124, 54, 2.2, 0, 1, P, 16), { tone: "lo" }) + S(k.cylinder(-124, 54, 1.5, 1, 4.6, P, 14), { tone: "mid" }) + L(k.knurl(-124, 54, 1.5, 3, 5.6, 12, P), { tone: "lo" }) + D([at([-124, 54, 5.6])], { size: 0.4, tone: "hi" }));
  out.push(S(k.cylinder(-114, 57, 2.2, 0, 1, P, 16), { tone: "lo" }) + S(k.cylinder(-114, 57, 1.5, 1, 4.6, P, 14), { tone: "mid" }) + L(k.knurl(-114, 57, 1.5, 3, 5.6, 12, P), { tone: "lo" }) + D([at([-114, 57, 5.6])], { size: 0.4, tone: "hi" }));
  const stand = { x: 84, y: 50, w: 20, d: 9, r: 2 };
  out.push(S(k.slabOf(stand, 0, 4, P, 4, 0.5), { tone: "mid" })); out.push(L(k.ring(89, 54.5, 1.7, 4, P, 14), { tone: "lo" }));
  out.push(S(k.cylinder(99, 54.5, 1.5, 4, 13, P, 14), { tone: "mid", crease: "none" }) + L(k.sideArc(99, 54.5, 1.5, 8, P, 10), { tone: "faint" }) + S(k.cylinder(99, 54.5, 1, 17, 1.4, P, 12), { tone: "mid" }));
  out.push(S(k.cylinder(124, 54, 5, 0, 2.2, P, 28, 0.5), { tone: "mid" }) + L(k.ring(124, 54, 3.6, 2.2, P, 24), { tone: "lo" }) + L(k.ring(124.6, 53.4, 1.2, 2.2, P, 12), { tone: "hi" }));
  return out.join("");
}

const paperTop = k.planOutline(PAPER, PZ, P, 2);
const grid = () => { const lines = []; for (let x = PAPER.x + GRID; x < END_X; x += GRID) lines.push(k.lineOnTop([x, -HALF], [x, HALF], PZ, P)); return lines.join(""); };
const bar = () => S(k.slabOf({ x: 90, y: -HALF - 3.4, w: 2.6, d: HALF * 2 + 6.8, r: 1 }, TOP + 1.5, 1.4, P, 2, 0.3), { tone: "mid" }) + D([at([91.3, -HALF - 1.8, TOP + 2.9]), at([91.3, HALF + 1.8, TOP + 2.9])], { size: 0.4 });
const coilAt = (from, to) => k.coil(from, to, [RAIL_X, RAIL_Z + RAIL_H / 2], COIL_R, Math.max(4, Math.round(Math.abs(to - from) / 3.6)), "y", P);
const c0 = coilAt(-POST_IN + 2, -CAR), c1 = coilAt(CAR, POST_IN - 2);

const svg = k.figureSvg({ width: WIDTH, height: HEIGHT, label: "%%label%%", body: [
  `<defs><clipPath id="rec-clip"><path d="${paperTop}"/></clipPath></defs>`,
  base(), roll(-ROLL_X, SUPPLY_R, false), chassis(), roll(ROLL_X, TAKE_R, true),
  S(k.slabOf(PAPER, TOP, 0.5, P, 2), { tone: "hi", crease: "none" }),
  `<g clip-path="url(#rec-clip)"><g data-part="grid">${L(grid(), { tone: "faint" })}</g><path data-part="trace" class="iso-line rec-trace" data-tone="lit" data-free="" d=""/></g>`,
  bar(), posts(),
  `<path data-part="c0b" class="iso-line" data-tone="lo" d="${c0.back}"/><path data-part="c1b" class="iso-line" data-tone="lo" d="${c1.back}"/>`,
  rail(), stopsOnRail().join(""),
  `<path data-part="c0f" class="iso-line" data-tone="mid" d="${c0.front}"/>`,
  `<g data-part="carriage">${carriage()}</g>`,
  `<path data-part="c1f" class="iso-line" data-tone="mid" d="${c1.front}"/>`,
  caps(), consoleDesk(), fittings(), `<g data-part="slider">${slider()}</g>`,
] });

const plate = k.plateHtml({ fig: "%%fig%%", title: "%%title%%", hint: "%%hint%%", readout: "%%readout%%", keys: [{ mark: "lit", label: "%%key1%%" }, { mark: "raised", label: "%%key2%%" }], caption: "%%caption%%",
  body: `<div class="iso-stage" tabindex="0" role="slider" aria-label="%%aria%%" aria-valuemin="0" aria-valuemax="2" aria-valuenow="2">${svg}</div>` });
const css = k.ISO_CSS + `.iso .rec-trace{stroke-width:1.15px}.iso .iso-stage{touch-action:pan-y;outline:none;cursor:ew-resize}.iso .iso-stage:focus-visible{outline:1px solid var(--anatomy-muted);outline-offset:6px}#il-recorder .iso-figure{margin:8px 0 0}#il-recorder .iso-legend{font-size:14.5px;line-height:1.5;color:var(--text-2);max-width:720px}#il-recorder .iso-plate{padding:46px 16px 50px}@media (max-width:560px){#il-recorder .iso-plate{padding:38px 4px 58px}#il-recorder .iso-plate .iso-svg{width:104%;margin:0 -2%}#il-recorder .iso-plate{overflow:hidden}#il-recorder .iso-plate-corner[data-corner="title"]{display:none}}`;
const out = { P, c: { PEN_X, AMP, END_X, X0: PAPER.x, HALF, GRID, PZ, RAIL_X, COIL_Z: RAIL_Z + RAIL_H / 2, COIL_R, CAR, POST_IN: POST_IN - 2, TRAVEL }, plate, css, kit: "/* Anatomy isometric kit (iso-kit), MIT License, Copyright (c) 2026 Ryan. Permission notice: see the Anatomy LICENSE. */\n" + kitScript() };
writeFileSync(join(HERE, "..", "recorder.json"), JSON.stringify(out));
console.log("recorder.json", Math.round(JSON.stringify(out).length / 1024), "KB; svg", Math.round(svg.length / 1024), "KB; solids", (svg.match(/iso-solid/g) || []).length, "paths", (svg.match(/<path/g) || []).length);
