"use strict";

const catalog = globalThis.MOF_CATALOG;
const byId = (id) => document.getElementById(id);
const count = new Intl.NumberFormat("en");
const pageSize = 25;

function node(tag, text) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  return element;
}

function display(value) {
  return value == null || value === "" ? "" : typeof value === "object" ? JSON.stringify(value) : String(value);
}

function searchable(value) {
  return display(value).normalize("NFKC").toLowerCase().trim();
}

function renderCatalog() {
  const { manifest, records } = catalog;
  const stats = byId("stats");
  for (const [label, value] of [["Material records", manifest.materials], ["Measurements", manifest.measurements], ["Property subsets", manifest.subsets.length]]) {
    const item = node("div");
    item.append(node("dt", label), node("dd", count.format(value)));
    stats.append(item);
  }
  for (const subset of manifest.subsets) {
    const item = node("li");
    const anchor = node("a", subset.name);
    anchor.href = subset.file;
    anchor.download = "";
    anchor.append(node("span", `${count.format(subset.measurements)} rows ↓`));
    item.append(anchor);
    byId("subset-list").append(item);
  }

  const query = byId("query");
  const category = byId("category");
  const conductivity = byId("conductivity");
  const previous = byId("previous");
  const next = byId("next");
  const index = records.map((row) => ({ row, text: row.slice(0, 7).map(searchable).join(" ") }));
  for (const name of [...new Set(records.map((row) => row[6]).filter(Boolean))].sort()) {
    const option = node("option", name);
    option.value = name;
    category.append(option);
  }
  let filtered = index;
  let page = 0;

  function showPage() {
    const pages = Math.max(1, Math.ceil(filtered.length / pageSize));
    const start = page * pageSize;
    const slice = filtered.slice(start, start + pageSize);
    const fragment = document.createDocumentFragment();
    for (const { row } of slice) {
      const [id, name, formula, title, year, doi, classification, , measurements] = row;
      const tr = node("tr");
      const values = measurements.map(([value, unit]) => [display(value), display(unit)].filter(Boolean).join(" ")).join(" · ");
      for (const value of [name || id, formula, classification, year, values]) tr.append(node("td", display(value) || "—"));
      const source = node("td");
      if (doi) {
        const link = node("a", "DOI ↗");
        link.href = doi;
        link.title = display(title) || doi;
        source.append(link);
      } else {
        source.textContent = display(title) || "—";
      }
      tr.append(source);
      fragment.append(tr);
    }
    byId("records").replaceChildren(fragment);
    byId("results-count").textContent = slice.length
      ? `Showing ${count.format(start + 1)}–${count.format(start + slice.length)} of ${count.format(filtered.length)} materials`
      : "No materials match the current filters.";
    byId("page-number").textContent = `${page + 1} / ${pages}`;
    previous.disabled = page === 0;
    next.disabled = page >= pages - 1;
  }

  function applyFilters() {
    const tokens = searchable(query.value).split(/\s+/).filter(Boolean);
    filtered = index.filter(({ row, text }) => tokens.every((token) => text.includes(token))
      && (!category.value || row[6] === category.value) && (!conductivity.checked || row[8].length));
    page = 0;
    showPage();
  }

  byId("filters").addEventListener("submit", (event) => { event.preventDefault(); applyFilters(); });
  query.addEventListener("input", applyFilters);
  category.addEventListener("change", applyFilters);
  conductivity.addEventListener("change", applyFilters);
  previous.addEventListener("click", () => { page -= 1; showPage(); });
  next.addEventListener("click", () => { page += 1; showPage(); });
  showPage();
}

if (catalog) renderCatalog();
else byId("results-count").textContent = "The material catalog could not be loaded.";
