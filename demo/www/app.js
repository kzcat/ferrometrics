// The demo page: fits a model with the ferrometrics wasm module and, on
// request, with statsmodels in Pyodide, then compares the two results.
//
// The data never leave the page: the CSV text goes to the wasm module and to
// Python running in this tab. Only Pyodide itself is fetched from a CDN.

import init, { describe, ferrometrics_version, fit as ferrometricsFit } from "./pkg/ferrometrics_demo.js";
import { PRESETS } from "./presets.js";

const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
// Subresource Integrity hash of pyodide.js. Pyodide checks every package it
// loads against the SHA-256 sums in its lock file.
const PYODIDE_SRI = "sha384-0Tw0jFeRF+UzB1HbzjzDi5ZNMyMclQPHmYkEquv9V+lAj/rZBHxu1c35Uq28kDPo";
const MAX_FILE_BYTES = 20 * 1024 * 1024;

const FAMILIES = {
  gaussian: "Gaussian",
  binomial: "Binomial",
  poisson: "Poisson",
  gamma: "Gamma",
  inverse_gaussian: "InverseGaussian",
};
// The links each family accepts, in statsmodels and in ferrometrics. The first one is the default.
const LINKS = {
  gaussian: ["identity", "log", "inverse_power"],
  binomial: ["logit", "probit", "cauchy", "log", "cloglog", "loglog", "identity"],
  poisson: ["log", "identity", "sqrt"],
  gamma: ["inverse_power", "log", "identity"],
  inverse_gaussian: ["inverse_squared", "inverse_power", "identity", "log"],
};
const LINK_NAMES = {
  identity: "Identity",
  log: "Log",
  logit: "Logit",
  probit: "Probit",
  cauchy: "Cauchy",
  cloglog: "CLogLog",
  loglog: "LogLog",
  inverse_power: "InversePower",
  inverse_squared: "InverseSquared",
  sqrt: "Sqrt",
};

const $ = (id) => document.getElementById(id);
const state = {
  table: null, // describe() of the current CSV text
  python: null, // { fit, versions } once statsmodels is loaded
  loading: null, // promise while Pyodide loads
  presetRequest: 0,
};

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "text") node.textContent = value;
    else if (key === "class") node.className = value;
    else node.setAttribute(key, value);
  }
  node.append(...children);
  return node;
}

const nextPaint = () => new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)));

function debounce(fn, ms) {
  let timer;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
}

function setStatus(text, isError = false) {
  const status = $("py-status");
  status.textContent = text;
  status.classList.toggle("error", isError);
}

// ---------------------------------------------------------------- controls

async function choosePreset(id) {
  const request = ++state.presetRequest;
  const preset = PRESETS.find((p) => p.id === id);
  const source = $("preset-source");
  source.replaceChildren();
  if (!preset) {
    $("preset-about").textContent = "Paste CSV text below or open a file, then choose a model and a formula.";
    return;
  }
  $("preset-about").textContent = preset.about;
  source.append(`Source: ${preset.source}`);
  if (preset.url) source.append(" ", el("a", { href: preset.url, text: preset.url }));
  let text;
  try {
    const response = await fetch(preset.file);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    text = await response.text();
  } catch (e) {
    showDataError(`Could not load ${preset.file}: ${e.message}`);
    return;
  }
  if (request !== state.presetRequest) return; // another example was chosen meanwhile
  $("csv").value = text;
  readTable();
  setControls(preset.spec);
  await run();
}

function setControls(spec) {
  $("model").value = spec.model;
  if (spec.formula !== undefined) $("formula").value = spec.formula;
  if (spec.model === "glm") {
    $("family").value = spec.family;
    fillLinks(spec.family, spec.link);
  }
  if (spec.model === "arima") {
    fillColumns(spec.column);
    [$("p").value, $("d").value, $("q").value] = spec.order;
    $("steps").value = spec.steps;
  }
  showModelControls();
}

function showModelControls() {
  const model = $("model").value;
  const show = { "for-formula": model !== "arima", "for-glm": model === "glm", "for-arima": model === "arima" };
  for (const [cls, visible] of Object.entries(show)) {
    for (const node of document.getElementsByClassName(cls)) node.hidden = !visible;
  }
}

function fillLinks(family, selected) {
  const select = $("link");
  const links = LINKS[family];
  select.replaceChildren(
    el("option", { value: "", text: `${LINK_NAMES[links[0]]} (default)` }),
    ...links.slice(1).map((link) => el("option", { value: link, text: LINK_NAMES[link] })),
  );
  select.value = selected && links.slice(1).includes(selected) ? selected : "";
}

function fillColumns(selected) {
  const select = $("column");
  const numeric = (state.table?.columns ?? []).filter((c) => c.kind === "int" || c.kind === "float");
  select.replaceChildren(...numeric.map((c) => el("option", { value: c.name, text: c.name })));
  if (numeric.length === 0) select.append(el("option", { value: "", text: "(no numeric column)" }));
  else if (numeric.some((c) => c.name === selected)) select.value = selected;
}

function readTable() {
  const info = $("data-info");
  try {
    state.table = JSON.parse(describe($("csv").value));
    const cols = state.table.columns;
    const listed = cols.slice(0, 12).map((c) => `${c.name} (${c.kind}${c.missing ? `, ${c.missing} missing` : ""})`);
    if (cols.length > 12) listed.push(`and ${cols.length - 12} more`);
    info.textContent = `${state.table.rows} rows, ${cols.length} columns: ${listed.join(", ")}`;
    info.classList.remove("error");
  } catch (e) {
    showDataError(String(e));
  }
  fillColumns($("column").value);
}

function showDataError(message) {
  state.table = null;
  $("data-info").textContent = message;
  $("data-info").classList.add("error");
}

async function openFile() {
  const file = $("file").files[0];
  if (!file) return;
  if (file.size > MAX_FILE_BYTES) {
    showDataError(`${file.name} is larger than ${MAX_FILE_BYTES / 1024 / 1024} MB; this page is meant for small data sets.`);
    return;
  }
  $("csv").value = await file.text();
  $("preset").value = "own";
  await choosePreset("own");
  readTable();
}

function readSpec() {
  const model = $("model").value;
  if (model === "arima") {
    const int = (id) => Math.max(0, Number.parseInt($(id).value, 10) || 0);
    return { model, column: $("column").value, order: [int("p"), int("d"), int("q")], steps: int("steps") };
  }
  const spec = { model, formula: $("formula").value.trim() };
  if (model === "glm") {
    spec.family = $("family").value;
    spec.link = $("link").value || null;
  }
  return spec;
}

// ---------------------------------------------------------------- fitting

function fitOurs(spec, csv) {
  try {
    return JSON.parse(ferrometricsFit(JSON.stringify(spec), csv));
  } catch (e) {
    return { error: String(e) };
  }
}

function fitTheirs(spec, csv) {
  try {
    return JSON.parse(state.python.fit(JSON.stringify(spec), csv));
  } catch (e) {
    return { error: String(e?.message ?? e) };
  }
}

async function run() {
  const spec = readSpec();
  const csv = $("csv").value;
  showCode(spec);
  const ours = fitOurs(spec, csv);
  showResult("ours", ours);
  let theirs = null;
  if (state.python) {
    setStatus("Fitting with statsmodels…");
    await nextPaint();
    theirs = fitTheirs(spec, csv);
    showResult("theirs", theirs);
    setStatus("");
  }
  showComparison(spec, ours, theirs);
}

function loadScript(src, integrity) {
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = src;
    script.integrity = integrity;
    script.crossOrigin = "anonymous";
    script.onload = resolve;
    script.onerror = () => reject(new Error(`could not load ${src}`));
    document.head.append(script);
  });
}

function loadPython() {
  state.loading ??= (async () => {
    const started = performance.now();
    let stage = "Downloading Pyodide";
    const tick = () => setStatus(`${stage}… ${Math.round((performance.now() - started) / 1000)} s`);
    tick();
    const timer = setInterval(tick, 1000);
    try {
      await loadScript(`${PYODIDE_URL}pyodide.js`, PYODIDE_SRI);
      const pyodide = await globalThis.loadPyodide({ indexURL: PYODIDE_URL });
      stage = "Downloading statsmodels, SciPy, pandas and NumPy";
      tick();
      await pyodide.loadPackage("statsmodels", { messageCallback: () => {} });
      const response = await fetch("compare.py");
      if (!response.ok) throw new Error(`compare.py: HTTP ${response.status}`);
      const source = await response.text();
      stage = "Importing statsmodels (the page can freeze for a few seconds)";
      tick();
      await nextPaint();
      pyodide.runPython(source);
      return { fit: pyodide.globals.get("fit"), versions: JSON.parse(pyodide.globals.get("versions")()) };
    } finally {
      clearInterval(timer);
    }
  })();
  return state.loading;
}

async function compare() {
  const button = $("compare");
  button.disabled = true;
  try {
    state.python = await loadPython();
  } catch (e) {
    state.loading = null;
    setStatus(`Could not load statsmodels: ${e?.message ?? e}`, true);
    button.disabled = false;
    return;
  }
  const v = state.python.versions;
  $("theirs-title").textContent = `statsmodels ${v.statsmodels} (Python ${v.python}, Pyodide)`;
  $("theirs-versions").textContent = `SciPy ${v.scipy}, NumPy ${v.numpy}, pandas ${v.pandas}, patsy ${v.patsy}`;
  button.hidden = true;
  $("run").textContent = "Fit with ferrometrics and statsmodels";
  setStatus("");
  await run();
}

// ---------------------------------------------------------------- output

function showResult(side, result) {
  const out = $(`${side}-out`);
  const notes = $(`${side}-notes`);
  out.classList.remove("placeholder", "error");
  notes.replaceChildren();
  if (result.error) {
    out.textContent = result.error;
    out.classList.add("error");
    return;
  }
  out.textContent = result.summary ?? compactTable(result);
  for (const note of result.notes) notes.append(el("li", { text: note }));
}

// Five significant digits, as in a summary table.
function short(x) {
  if (x === null || x === undefined) return "nan";
  if (Number.isInteger(x) && Math.abs(x) < 1e6) return String(x);
  if (x !== 0 && (Math.abs(x) >= 1e6 || Math.abs(x) < 1e-4)) return x.toExponential(4);
  return x.toPrecision(5);
}

// A coefficient table for results without a summary() in ferrometrics yet.
function compactTable(r) {
  const width = Math.max(10, ...r.names.map((n) => n.length + 2));
  const row = (label, ...cells) => label.padEnd(width) + cells.map((c) => c.padStart(12)).join("");
  const lines = [r.model, "", row("", "coef", "std err", "P>|z|")];
  r.names.forEach((name, i) =>
    lines.push(row(name, short(r.params[i]), short(r.bse[i]), r.pvalues[i] === null ? "nan" : r.pvalues[i].toFixed(3))),
  );
  lines.push("");
  for (let i = 0; i < r.stats.length; i += 3) {
    lines.push(r.stats.slice(i, i + 3).map(([k, v]) => `${k} ${short(v)}`.padEnd(26)).join(""));
  }
  if (r.forecast) {
    lines.push("", row("forecast", "mean", "std err"));
    r.forecast.mean.forEach((m, h) => lines.push(row(`  t+${h + 1}`, short(m), short(r.forecast.se[h]))));
  }
  return lines.join("\n");
}

// Up to 12 significant digits, without trailing zeros.
function full(x) {
  if (x === undefined) return "—";
  if (x === null) return "nan";
  if (Number.isInteger(x) && Math.abs(x) < 1e15) return String(x);
  const s = x.toPrecision(12);
  return s.includes("e") ? s : s.replace(/\.?0+$/, "");
}

// `amber` is the largest relative difference shown in amber rather than red.
function difference(a, b, floor, amber) {
  if (a === undefined || b === undefined) return { text: "missing on one side", cls: "bad", value: Infinity };
  if (a === null || b === null) {
    return a === b ? { text: "both nan", cls: "good", value: 0 } : { text: "nan on one side", cls: "bad", value: Infinity };
  }
  if (a === b) return { text: "0", cls: "good", value: 0 };
  const scale = Math.max(Math.abs(a), Math.abs(b));
  if (scale < floor) return { text: "≈ 0", cls: "good", value: 0, title: "both values are below 1e-9 of the largest in this group" };
  const value = Math.abs(a - b) / scale;
  return { text: value.toExponential(1), cls: value < 1e-8 ? "good" : value < amber ? "ok" : "bad", value };
}

// Rows of one group, matched by name (names only one side has come last).
function namedRows(ourNames, ours, theirNames, theirs) {
  const names = [...ourNames, ...theirNames.filter((n) => !ourNames.includes(n))];
  return names.map((name) => {
    const i = ourNames.indexOf(name);
    const j = theirNames.indexOf(name);
    return { name, a: i < 0 ? undefined : ours[i], b: j < 0 ? undefined : theirs[j] };
  });
}

function comparisonGroups(spec, ours, theirs) {
  // ARIMA fits come from two different optimizers (see the page text).
  const amber = spec.model === "arima" ? 1e-3 : 1e-4;
  const groups = [
    ["Coefficients", ours.names, ours.params, theirs.names, theirs.params, true],
    ["Standard errors", ours.names, ours.bse, theirs.names, theirs.bse, true],
    ["p-values", ours.names, ours.pvalues, theirs.names, theirs.pvalues, true],
    ["Model statistics", ours.stats.map((s) => s[0]), ours.stats.map((s) => s[1]),
      theirs.stats.map((s) => s[0]), theirs.stats.map((s) => s[1]), false],
  ];
  if (ours.forecast && theirs.forecast) {
    const steps = (f) => f.mean.map((_, h) => `t+${h + 1}`);
    groups.push(["Forecast mean", steps(ours.forecast), ours.forecast.mean, steps(theirs.forecast), theirs.forecast.mean, true]);
    groups.push(["Forecast standard errors", steps(ours.forecast), ours.forecast.se, steps(theirs.forecast), theirs.forecast.se, true]);
  }
  return groups.map(([title, aNames, a, bNames, b, scaled]) => {
    const rows = namedRows(aNames, a, bNames, b);
    // Rounding noise floor of the group: 1e-9 of its largest value.
    const largest = Math.max(0, ...rows.flatMap((r) => [r.a, r.b]).filter((x) => typeof x === "number").map(Math.abs));
    const floor = scaled ? 1e-9 * largest : 0;
    for (const r of rows) r.diff = difference(r.a, r.b, floor, amber);
    return { title, rows, worst: Math.max(...rows.map((r) => r.diff.value)) };
  });
}

function showComparison(spec, ours, theirs) {
  const table = $("cmp-table");
  const summary = $("cmp-summary");
  table.replaceChildren();
  if (!theirs) {
    summary.textContent = "Press “Compare with statsmodels” to fit the same model with statsmodels and compare every number.";
    return;
  }
  if (ours.error || theirs.error) {
    summary.replaceChildren();
    if (ours.error && theirs.error) {
      summary.append("Both libraries reject this input; their messages are above.");
    } else if (ours.error) {
      summary.append(
        "ferrometrics failed where statsmodels fitted the model. If the input is valid, this is a bug: ",
        el("a", { href: "https://github.com/kzcat/ferrometrics/issues", text: "an issue" }),
        " with the formula and a few rows of data would help.",
      );
    } else {
      summary.append("statsmodels failed where ferrometrics fitted the model; its message is above.");
    }
    return;
  }
  const groups = comparisonGroups(spec, ours, theirs);
  const worst = groups.map((g) => `${g.title.toLowerCase()} ${Number.isFinite(g.worst) ? (g.worst === 0 ? "0" : g.worst.toExponential(1)) : "missing values"}`);
  summary.textContent = `Largest relative difference: ${worst.join(", ")}.`;
  if (spec.model === "arima") {
    summary.append(" The two ARIMA fits come from different optimizers, so differences around 1e-4 are expected (see About this page).");
  }
  table.append(el("thead", {}, el("tr", {},
    el("th", { text: "" }), el("th", { text: "ferrometrics" }), el("th", { text: "statsmodels" }),
    el("th", { text: "Relative difference" }))));
  const body = el("tbody");
  for (const g of groups) {
    body.append(el("tr", { class: "group" }, el("th", { colspan: "4", text: g.title })));
    for (const r of g.rows) {
      const diff = el("td", { class: `num ${r.diff.cls}`, text: r.diff.text });
      if (r.diff.title) diff.title = r.diff.title;
      body.append(el("tr", {},
        el("td", { text: r.name }), el("td", { class: "num", text: full(r.a) }),
        el("td", { class: "num", text: full(r.b) }), diff));
    }
  }
  table.append(body);
}

// ---------------------------------------------------------------- code snippets

const quote = (s) => JSON.stringify(s);

function rustCode(spec) {
  const data = "// df: a formula::DataFrame, for example from DataFrame::from_columns\n";
  switch (spec.model) {
    case "ols":
      return `use ferrometrics::formula;\n\n${data}let res = formula::ols(${quote(spec.formula)}, &df)?.fit()?;\nprintln!("{}", res.summary());`;
    case "glm": {
      const link = spec.link ? `\n    .link(Link::${LINK_NAMES[spec.link]})?` : "";
      return `use ferrometrics::formula;\nuse ferrometrics::genmod::{Family${spec.link ? ", Link" : ""}};\n\n${data}` +
        `let res = formula::glm(${quote(spec.formula)}, &df, Family::${FAMILIES[spec.family]})?${link}\n    .fit()?;\n` +
        `println!("{}", res.summary());`;
    }
    case "logit":
    case "probit":
      return `use ferrometrics::formula;\n\n${data}let res = formula::${spec.model}(${quote(spec.formula)}, &df)?.fit()?;\n` +
        `for (name, coef) in res.exog_names.iter().zip(res.params.iter()) {\n    println!("{name}: {coef}");\n}`;
    case "arima":
      return `use ferrometrics::tsa::Arima;\n\n// y: &[f64], the ${spec.column} column\n` +
        `let res = Arima::new(y, (${spec.order.join(", ")}), (0, 0, 0, 0), None)?.fit()?;\n` +
        `for (name, value) in res.param_names.iter().zip(res.params.iter()) {\n    println!("{name}: {value}");\n}\n` +
        `println!("log-likelihood {}", res.llf);` +
        (spec.steps ? `\nlet fc = res.get_forecast(${spec.steps})?; // fc.predicted_mean, fc.conf_int(0.05)?` : "");
    default:
      return "";
  }
}

function pythonCode(spec) {
  const read = 'df = pd.read_csv("data.csv")\n';
  switch (spec.model) {
    case "ols":
    case "logit":
    case "probit":
      return `import pandas as pd\nimport statsmodels.formula.api as smf\n\n${read}` +
        `res = smf.${spec.model}(${quote(spec.formula)}, data=df).fit()\nprint(res.summary())`;
    case "glm": {
      const link = spec.link ? `link=sm.families.links.${LINK_NAMES[spec.link]}()` : "";
      return `import pandas as pd\nimport statsmodels.api as sm\nimport statsmodels.formula.api as smf\n\n${read}` +
        `res = smf.glm(${quote(spec.formula)}, data=df,\n              family=sm.families.${FAMILIES[spec.family]}(${link})).fit()\nprint(res.summary())`;
    }
    case "arima":
      return `import pandas as pd\nfrom statsmodels.tsa.arima.model import ARIMA\n\n${read}` +
        `res = ARIMA(df[${quote(spec.column)}], order=(${spec.order.join(", ")})).fit()\nprint(res.summary())` +
        (spec.steps ? `\nfc = res.get_forecast(${spec.steps})  # fc.predicted_mean, fc.conf_int()` : "");
    default:
      return "";
  }
}

function showCode(spec) {
  $("code-rust").textContent = rustCode(spec);
  $("code-python").textContent = pythonCode(spec);
}

// ---------------------------------------------------------------- start

async function main() {
  try {
    await init();
  } catch (e) {
    $("ours-out").textContent = `Could not start the WebAssembly module: ${e?.message ?? e}`;
    $("ours-out").classList.add("error");
    return;
  }
  const version = ferrometrics_version();
  for (const node of document.getElementsByClassName("ferrometrics-version")) node.textContent = version;
  $("ours-title").textContent = `ferrometrics ${version} (Rust, WebAssembly)`;

  const preset = $("preset");
  for (const p of PRESETS) preset.append(el("option", { value: p.id, text: p.title }));
  preset.append(el("option", { value: "own", text: "Your own data" }));
  for (const [value, name] of Object.entries(FAMILIES)) $("family").append(el("option", { value, text: name }));
  fillLinks("gaussian", null);

  preset.addEventListener("change", () => choosePreset(preset.value));
  $("model").addEventListener("change", showModelControls);
  $("family").addEventListener("change", () => fillLinks($("family").value, null));
  $("csv").addEventListener("input", debounce(readTable, 300));
  $("file").addEventListener("change", openFile);
  $("formula").addEventListener("keydown", (e) => {
    if (e.key === "Enter") run();
  });
  $("run").addEventListener("click", run);
  $("compare").addEventListener("click", compare);

  preset.value = PRESETS[0].id;
  await choosePreset(PRESETS[0].id);
}

main();
