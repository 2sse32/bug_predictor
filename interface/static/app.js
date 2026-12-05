// Interface Bug Predictor : envoie le code à POST /predict et affiche le classement.
// Format des requêtes et réponses : docs/api_contract.md.

const MOCK = new URLSearchParams(window.location.search).has("mock");

const $ = (id) => document.getElementById(id);

function el(tag, attrs = {}, children = []) {
  // Construit un élément sans innerHTML : les noms de fichiers et de fonctions ne sont jamais
  // interprétés comme du HTML.
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "text") node.textContent = value;
    else node.setAttribute(key, value);
  }
  for (const child of children) node.append(child);
  return node;
}

function riskClass(score) {
  if (score >= 0.6) return "risk-high";
  if (score >= 0.4) return "risk-mid";
  return "risk-low";
}

let activeTab = "tab-code";

function showTab(id) {
  activeTab = id;
  for (const button of document.querySelectorAll("[data-tab]")) {
    button.classList.toggle("active", button.dataset.tab === id);
    $(button.dataset.tab).hidden = button.dataset.tab !== id;
  }
}

function riskCell(score) {
  const bar = el("div", { class: `risk-bar ${riskClass(score)}`, style: `width:${Math.round(score * 100)}%` });
  return el("td", {}, [
    el("div", { class: "risk" }, [
      el("div", { class: "risk-track" }, [bar]),
      el("span", { class: "risk-value small", text: score.toFixed(2) }),
    ]),
  ]);
}

async function collectFiles() {
  if (activeTab === "tab-files") {
    const picked = Array.from($("files").files);
    if (picked.length === 0) throw new Error("Choisissez au moins un fichier .py.");
    return Promise.all(picked.map(async (f) => ({ filename: f.name, code: await f.text() })));
  }
  const code = $("code").value;
  if (!code.trim()) throw new Error("Collez du code Python à analyser.");
  return [{ filename: "code_colle.py", code }];
}

async function callApi(files) {
  if (MOCK) {
    const response = await fetch("/ui/mock_response.json");
    return response.json();
  }
  const response = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ files }),
  });
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || `Erreur ${response.status}`);
  return body;
}

function render(result) {
  const tbody = el("tbody");
  for (const file of result.files) {
    const fileRow = el("tr", { class: "file-row table-light" }, [
      el("td", { class: "fw-semibold", text: file.filename }),
      el("td", { class: "text-secondary small", text: `${file.functions.length} fonction(s)` }),
      el("td"),
      riskCell(file.score),
    ]);
    tbody.append(fileRow);
    const functionRows = file.functions.map((fn) =>
      el("tr", { class: "function-row" }, [
        el("td", { class: "small", text: fn.name }),
        el("td"),
        el("td", { class: "small text-secondary", text: `ligne ${fn.line}` }),
        riskCell(fn.score),
      ])
    );
    tbody.append(...functionRows);
    fileRow.addEventListener("click", () => functionRows.forEach((r) => (r.hidden = !r.hidden)));
  }
  const table = el("table", { class: "table table-sm align-middle mb-0" }, [
    el("thead", {}, [
      el("tr", {}, [
        el("th", { text: "Fichier / fonction" }),
        el("th"),
        el("th", { text: "Ligne" }),
        el("th", { style: "width:35%", text: "Score" }),
      ]),
    ]),
    tbody,
  ]);
  $("results").replaceChildren(table);
  $("empty").hidden = true;
  $("model-info").textContent = `Modèle : ${result.model}`;
}

async function analyze() {
  const button = $("analyze");
  $("error").hidden = true;
  button.disabled = true;
  button.textContent = "Analyse en cours…";
  try {
    render(await callApi(await collectFiles()));
  } catch (err) {
    $("error").textContent = err.message;
    $("error").hidden = false;
  } finally {
    button.disabled = false;
    button.textContent = "Analyser";
  }
}

$("analyze").addEventListener("click", analyze);
for (const button of document.querySelectorAll("[data-tab]")) {
  button.addEventListener("click", () => showTab(button.dataset.tab));
}
$("mock-banner").hidden = !MOCK;
