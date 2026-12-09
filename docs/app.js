// Opening Night: the part 2 web model, run fully in the browser.
// The steps mirror src/imdb_score/part2/export.py (class Web) exactly.

import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3";

const ROLES = ["director", "writer", "cast"];
const MAX_GENRES = 3;
const $ = (id) => document.getElementById(id);
const form = $("film");
const state = { model: null, people: null, refFilms: null, refEmb: null, embed: null, picked: new Set() };

const EXAMPLE = {
  title: "The Last Lighthouse",
  year: 2026,
  runtime: 118,
  genres: ["Drama", "Mystery"],
  plot: "A retired lighthouse keeper on a remote northern island starts receiving letters from a sailor who " +
    "drowned forty years ago. As storms cut the island off from the mainland, she follows the letters back " +
    "into a past the village has tried hard to forget.",
  director: "Denis Villeneuve",
  writer: "",
  cast: "Rebecca Ferguson, Oscar Isaac",
};

// ---------- loading ----------

async function loadJSON(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}

async function load() {
  const status = $("status");
  try {
    status.textContent = "Loading the model files...";
    const [model, people, refFilms, refBuf] = await Promise.all([
      loadJSON("model/model.json"),
      loadJSON("model/people.json"),
      loadJSON("model/ref_films.json"),
      fetch("model/ref_emb.bin").then((r) => r.arrayBuffer()),
    ]);
    state.model = model;
    state.refFilms = refFilms;
    state.refEmb = new Int8Array(refBuf);
    state.people = {};
    for (const role of ROLES) {
      const m = new Map();
      for (const [name, v] of Object.entries(people[role] || {})) m.set(name.toLowerCase(), [name, ...v]);
      state.people[role] = m;
    }
    renderGenres(model.genres);
    const t = model.test_metrics["web model (MLP)"];
    $("model-facts").textContent =
      `On ${model.n_films.test.toLocaleString("en-US")} test films from 2021-2025 this model's typical error (RMSE) is ` +
      `${t.rmse.toFixed(2)} points and ${(100 * t.within_1_0).toFixed(0)}% of its estimates are within one point. ` +
      `Predicting the average for every film would give an RMSE of ` +
      `${model.test_metrics["predict the training mean"].rmse.toFixed(2)}.`;
    selfTest();

    status.textContent = "Loading the text encoder (about 35 MB, cached after the first visit)...";
    state.embed = await pipeline("feature-extraction", model.embedding_model, { dtype: "q8" });
    status.textContent = "";
    $("go").disabled = false;
    $("go").textContent = "Estimate the rating";
  } catch (err) {
    console.error(err);
    status.textContent = `Could not load the model: ${err.message}`;
    $("go").textContent = "Unavailable";
  }
}

function renderGenres(genres) {
  const box = $("genres");
  box.innerHTML = "";
  for (const g of genres) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.textContent = g;
    b.setAttribute("aria-pressed", "false");
    b.addEventListener("click", () => toggleGenre(g, b));
    box.appendChild(b);
  }
}

function toggleGenre(g, el) {
  if (state.picked.has(g)) state.picked.delete(g);
  else if (state.picked.size < MAX_GENRES) state.picked.add(g);
  el.setAttribute("aria-pressed", String(state.picked.has(g)));
}

// ---------- the model ----------

// erf, Abramowitz and Stegun 7.1.26 (max error 1.5e-7); PyTorch's GELU is the exact erf form
function erf(x) {
  const s = Math.sign(x);
  x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));

function mlp(input) {
  const layers = state.model.mlp.layers;
  let h = input;
  layers.forEach((layer, k) => {
    const out = new Float64Array(layer.b.length);
    for (let i = 0; i < out.length; i++) {
      const w = layer.w[i];
      let s = layer.b[i];
      for (let j = 0; j < h.length; j++) s += w[j] * h[j];
      out[i] = k < layers.length - 1 ? gelu(s) : s;
    }
    h = out;
  });
  return h[0] + state.model.mlp.output_offset;
}

function ridge(emb) {
  const r = state.model.ridge;
  let s = r.b;
  for (let j = 0; j < emb.length; j++) s += r.w[j] * emb[j];
  return s;
}

function names(text) {
  return text.split(",").map((s) => s.trim()).filter(Boolean);
}

function lookup(role, list) {
  return list.map((name) => {
    const hit = state.people[role].get(name.toLowerCase());
    return hit ? { name: hit[0], n: hit[1], mean: hit[2], found: true } : { name, found: false };
  });
}

// Same as Web.raw(): year, runtime, genre flags, then per role (shrunk mean, log1p(n), known)
function rawFeatures(year, runtime, genres, crew) {
  const m = state.model;
  const rt = Number.isFinite(runtime) ? Math.min(240, Math.max(40, runtime)) : m.runtime_median;
  const raw = [year, rt, ...m.genres.map((g) => (genres.has(g) ? 1 : 0))];
  for (const role of ROLES) {
    const found = crew[role].filter((p) => p.found);
    const n = found.reduce((a, p) => a + p.n, 0);
    const mean = found.length ? found.reduce((a, p) => a + p.mean, 0) / found.length : m.mean_rating;
    raw.push((mean * n + m.mean_rating * m.shrink) / (n + m.shrink), Math.log1p(n), n > 0 ? 1 : 0);
  }
  return raw;
}

function predict(emb, raw) {
  const m = state.model;
  const scaled = raw.map((v, i) => (v - m.scale_mu[i]) / m.scale_sd[i]);
  return { full: mlp([...emb, ...scaled]), plotOnly: ridge(emb) };
}

function similar(emb, k = 6) {
  const d = emb.length;
  const n = state.refFilms.length;
  const scores = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    const off = i * d;
    for (let j = 0; j < d; j++) s += emb[j] * state.refEmb[off + j];
    scores[i] = s / 127;
  }
  return Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a]).slice(0, k)
    .map((i) => ({ film: state.refFilms[i], sim: scores[i] }));
}

// Checks this file against the Python model on three exported test films (see the browser console).
function selfTest() {
  const rows = state.model.self_test || [];
  const diffs = rows.map((r) => {
    const p = predict(r.embedding, r.raw);
    return Math.max(Math.abs(p.full - r.mlp), Math.abs(p.plotOnly - r.ridge));
  });
  console.info("self-test, max |JS - Python| per film:", diffs.map((x) => x.toExponential(1)).join(", "));
}

// ---------- the form ----------

const clamp = (x) => Math.min(10, Math.max(1, x));

function reel(score) {
  const box = $("reel");
  box.innerHTML = "";
  for (let i = 1; i <= 10; i++) {
    const s = document.createElement("span");
    if (score >= i) s.className = "on";
    else if (score >= i - 0.5) s.className = "half";
    box.appendChild(s);
  }
}

function li(left, right, rightClass) {
  const el = document.createElement("li");
  const a = document.createElement("span");
  a.append(...left);
  const b = document.createElement("span");
  b.textContent = right;
  if (rightClass) b.className = rightClass;
  el.append(a, b);
  return el;
}

function tag(text) {
  const t = document.createElement("span");
  t.className = "tag";
  t.textContent = text;
  return t;
}

async function estimate(ev) {
  ev.preventDefault();
  const f = new FormData(form);
  const plot = String(f.get("plot") || "").trim();
  if (state.picked.size === 0) {
    $("status").textContent = "Pick at least one genre.";
    return;
  }
  const genres = state.model.genres.filter((g) => state.picked.has(g));
  $("status").textContent = "Reading the plot...";
  $("go").disabled = true;
  try {
    const text = `Genres: ${genres.join(", ")}. ${plot}`;
    const out = await state.embed(text, { pooling: state.model.pooling, normalize: true });
    const emb = Array.from(out.data);
    const crew = {
      director: lookup("director", names(String(f.get("director") || ""))),
      writer: lookup("writer", names(String(f.get("writer") || ""))),
      cast: lookup("cast", names(String(f.get("cast") || "")).slice(0, 4)),
    };
    const year = Number(f.get("year"));
    const runtime = f.get("runtime") ? Number(f.get("runtime")) : NaN;
    const p = predict(emb, rawFeatures(year, runtime, new Set(genres), crew));
    show(String(f.get("title") || "").trim(), clamp(p.full), clamp(p.plotOnly), crew, similar(emb));
    $("status").textContent = "";
  } catch (err) {
    console.error(err);
    $("status").textContent = `Something went wrong: ${err.message}`;
  } finally {
    $("go").disabled = false;
  }
}

function show(title, score, plotOnly, crew, sims) {
  const m = state.model;
  const rmse = m.test_metrics["web model (MLP)"].rmse;
  $("r-title").textContent = title || "Your film";
  $("score").textContent = score.toFixed(1);
  reel(score);
  $("range").textContent = `likely between ${clamp(score - rmse).toFixed(1)} and ${clamp(score + rmse).toFixed(1)}`;
  $("plot-only").textContent = plotOnly.toFixed(1);
  $("base").textContent = m.mean_rating.toFixed(1);

  const people = $("people");
  people.innerHTML = "";
  let any = false;
  for (const role of ROLES) {
    for (const p of crew[role]) {
      any = true;
      const right = p.found ? `${p.mean.toFixed(1)} avg over ${p.n} films` : "not found, counted as unknown";
      people.appendChild(li([p.name, " ", tag(role)], right, p.found ? "rating" : "tag"));
    }
  }
  if (!any) people.appendChild(li([tag("No names given: the estimate uses the plot, genres, year and runtime only.")], ""));

  const list = $("similar");
  list.innerHTML = "";
  for (const { film } of sims) {
    const [t, y, r, g] = film;
    list.appendChild(li([`${t} (${y}) `, tag(g.replaceAll(",", ", "))], `${r.toFixed(1)}`, "rating"));
  }
  $("result").hidden = false;
  $("result").scrollIntoView({ behavior: "smooth", block: "start" });
}

function fillExample() {
  for (const k of ["title", "year", "runtime", "plot", "director", "writer", "cast"]) form.elements[k].value = EXAMPLE[k];
  state.picked = new Set(EXAMPLE.genres.filter((g) => state.model?.genres.includes(g)));
  for (const chip of document.querySelectorAll(".chip")) chip.setAttribute("aria-pressed", String(state.picked.has(chip.textContent)));
}

form.addEventListener("submit", estimate);
$("example").addEventListener("click", fillExample);
load();
