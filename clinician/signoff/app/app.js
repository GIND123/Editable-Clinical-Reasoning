"use strict";
// Clinician sign-off app. All data is rendered with textContent (never as HTML): case reports are untrusted text.

const RATER_RE = /^[A-Z]{2,4}[0-9]?$/;
const CHOICES = [
  ["approve", "Approve as drafted"],
  ["approve_with_changes", "Approve with changes (edit the text below)"],
  ["reject", "Reject"],
  ["defer", "Defer (needs discussion)"],
];
const CHOICE_LABEL = Object.fromEntries(CHOICES.map(([v, l]) => [v, l.split(" (")[0]]));
const STATUS_LABEL = { done: "done", partial: "partial", open: "open", blocked: "blocked", not_started: "not started" };
const S = { boot: null, rater: localStorage.getItem("signoff.rater") || "", packets: {}, reviews: {}, dirty: false };
const $ = (sel) => document.querySelector(sel);

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "value") el.value = v;
    else if (k === "style") el.style.cssText = v; // CSSOM, allowed under the strict CSP (style attributes are not)
    else if (k === "checked") el.checked = !!v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of kids.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

async function api(path, body) {
  const opt = body
    ? { method: "POST", headers: { "Content-Type": "application/json", "X-Signoff": "1" }, body: JSON.stringify(body) }
    : {};
  const r = await fetch(path, opt);
  const j = await r.json().catch(() => ({ error: r.statusText }));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

function flash(msg, bad) {
  const s = $("#status");
  s.textContent = msg;
  s.style.color = bad ? "var(--blocked)" : "var(--done)";
  clearTimeout(flash.t);
  flash.t = setTimeout(() => (s.textContent = ""), 5000);
}

function needRater() {
  if (RATER_RE.test(S.rater)) return true;
  flash("Enter your initials first (top right)", true);
  $("#rater").focus();
  return false;
}

const pill = (status, text) => h("span", { class: `pill s-${status}` }, text || STATUS_LABEL[status] || status);
const fmtTime = (iso) => (iso ? iso.replace("T", " ").replace("Z", " UTC") : "");
const latest = (arr) => (arr && arr.length ? arr[arr.length - 1] : null);
const decisionById = (id) => S.boot.decisions.find((d) => d.id === id);
const readinessById = (id) => S.boot.readiness.find((r) => r.id === id);

function decisionStatus(id) {
  const e = latest(S.boot.decision_log[id]);
  return e ? e.choice : "pending";
}

// ------------------------------------------------------------------------------------------------ routing
function route() {
  const [view, a, b] = (location.hash.slice(1) || "overview").split("/");
  return { view, a: a ? decodeURIComponent(a) : null, b: b ? Number(b) : 0 };
}

function go(hash) {
  if (S.dirty && !confirm("You have an unsaved answer on this item. Leave without saving?")) return;
  S.dirty = false;
  if (location.hash === hash) render(); // no hashchange event for the same hash
  else location.hash = hash;
}

async function render() {
  const r = route();
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.view === r.view));
  const m = $("#main");
  m.replaceChildren();
  try {
    if (r.view === "decisions") viewDecisions(m, r.a);
    else if (r.view === "reviews" && r.a) await viewPacket(m, r.a, r.b);
    else if (r.view === "reviews") viewPackets(m);
    else if (r.view === "results") await viewResults(m);
    else viewOverview(m);
  } catch (e) {
    m.append(h("div", { class: "card note" }, "Could not load: " + e.message));
  }
  window.scrollTo(0, 0);
}

// ------------------------------------------------------------------------------------------------ overview
function viewOverview(m) {
  const B = S.boot;
  const st = B.decision_state;
  const signed = (st.counts.approve || 0) + (st.counts.approve_with_changes || 0) + (st.counts.reject || 0);
  const nItems = B.packets.filter((p) => p.built).reduce((a, p) => a + p.n, 0);
  const mine = RATER_RE.test(S.rater)
    ? Object.values(B.progress).reduce((a, byR) => a + (byR[S.rater] || 0), 0) : null;
  const byStatus = {};
  B.readiness.forEach((r) => (byStatus[r.status] = (byStatus[r.status] || 0) + 1));

  m.append(
    h("h1", {}, "What is left for the NMI submission"),
    h("div", { class: "card" },
      h("p", {}, "As clinical supervisor you have three jobs here:"),
      h("ol", {},
        h("li", {}, h("b", {}, "Decisions: "), "sign off the design choices and safety lists that only a clinician can settle (pre-registration, emergency and must-not-miss lists, reasoning design)."),
        h("li", {}, h("b", {}, "Reviews: "), "rate items blind, to validate the LLM judges (F17), the test-set labels (F16) and the training graphs (Task 2). A second clinician can use the same app with their own initials."),
        h("li", {}, h("b", {}, "Readiness: "), "check the audit below and add notes where you disagree with the status.")),
      h("p", { class: "note" },
        "Only public, openly licensed case reports appear in this app; no MIMIC, DiReCT or ER-Reason text. Answers are saved on this machine in clinician/signoff/responses/ with a timestamped audit log. Nothing is sent elsewhere.")),
    h("div", { class: "tiles" },
      tile(`${signed} / ${st.total}`, "decisions signed", signed / st.total,
        `${st.counts.defer || 0} deferred · ${st.counts.pending || 0} pending`),
      tile(mine === null ? "–" : `${mine} / ${nItems}`, "review items rated by you", mine === null ? 0 : mine / nItems,
        mine === null ? "enter your initials to see your progress" : `${B.packets.filter((p) => p.built).length} packets`),
      tile(`${byStatus.done || 0} / ${B.readiness.length}`, "readiness items done", (byStatus.done || 0) / B.readiness.length,
        `${byStatus.partial || 0} partial · ${byStatus.open || 0} open · ${byStatus.blocked || 0} blocked · ${byStatus.not_started || 0} not started`)),
  );

  const areas = [...new Set(B.readiness.map((r) => r.area))];
  for (const area of areas) {
    m.append(h("h2", {}, area));
    const tbl = h("table", {},
      h("thead", {}, h("tr", {}, ["Item", "Owner", "Status", "Evidence so far", "Next step", "Waiting on", "Your notes"].map((t) => h("th", {}, t)))),
      h("tbody", {}, B.readiness.filter((r) => r.area === area).map(readinessRow)));
    m.append(h("div", { class: "card" }, tbl));
  }
  m.append(h("p", { class: "muted small" }, `Registry updated ${B.updated}. Owners: E engineering, C clinician, PI principal investigator. † = graded by the local LLM judge, exploratory until F17.`));
}

function tile(v, l, frac, sub) {
  return h("div", { class: "tile" }, h("div", { class: "v" }, v), h("div", { class: "l" }, l),
    h("div", { class: "bar" }, h("div", { style: `width:${Math.round(100 * Math.min(1, frac || 0))}%` })),
    h("div", { class: "l small" }, sub));
}

function blockerChip(id) {
  const d = decisionById(id);
  if (d) {
    const s = decisionStatus(id);
    return h("button", { class: "chip", title: d.title, onclick: () => go(`#decisions/${id}`) }, `${id} · `, pill(s, CHOICE_LABEL[s] || s));
  }
  const r = readinessById(id);
  return h("span", { class: "chip", title: r ? r.item : id }, `${id} · `, r ? pill(r.status) : "?");
}

function readinessRow(r) {
  const notes = S.boot.notes[r.id] || [];
  const last = latest(notes);
  const cell = h("td", {});
  const show = () => {
    cell.replaceChildren(...[
      last ? h("div", {}, last.status ? pill(last.status, "you: " + STATUS_LABEL[last.status]) : null, " ", last.text,
        h("div", { class: "muted small" }, `${last.rater}, ${fmtTime(last.saved_at)}`)) : null,
      h("button", { class: "btn small", onclick: edit }, last ? "Update" : "Add note")].filter(Boolean));
  };
  const edit = () => {
    const ta = h("textarea", { placeholder: "Your view on this item", value: last ? last.text : "" });
    const sel = h("select", {}, h("option", { value: "" }, "keep status"),
      Object.entries(STATUS_LABEL).map(([v, l]) => h("option", { value: v }, l)));
    cell.replaceChildren(ta, h("div", { class: "row" }, sel,
      h("button", { class: "btn primary", onclick: async () => {
        if (!needRater()) return;
        try {
          const e = await api("/api/note", { id: r.id, rater: S.rater, text: ta.value, status: sel.value });
          (S.boot.notes[r.id] = S.boot.notes[r.id] || []).push(e);
          flash("Note saved");
          render();
        } catch (err) { flash(err.message, true); }
      } }, "Save"),
      h("button", { class: "btn", onclick: show }, "Cancel")));
    ta.focus();
  };
  show();
  return h("tr", {},
    h("td", {}, h("b", {}, r.item), h("div", { class: "muted small" }, r.id, r.ref ? ` · ${r.ref}` : "")),
    h("td", {}, r.owner), h("td", {}, pill(r.status)), h("td", {}, r.evidence), h("td", {}, r.next),
    h("td", {}, (r.blocked_by || []).length ? r.blocked_by.map(blockerChip) : h("span", { class: "muted" }, "–")),
    cell);
}

// ------------------------------------------------------------------------------------------------ decisions
function viewDecisions(m, id) {
  const B = S.boot;
  id = id || (B.decisions.find((d) => decisionStatus(d.id) === "pending") || B.decisions[0]).id;
  const list = h("div", { class: "list" });
  let grp = null;
  for (const d of B.decisions) {
    if (d.group !== grp) { grp = d.group; list.append(h("div", { class: "grp" }, grp)); }
    const s = decisionStatus(d.id);
    list.append(h("button", { class: d.id === id ? "active" : "", onclick: () => go(`#decisions/${d.id}`) },
      h("span", {}, `${d.id}  ${d.title}`), pill(s, CHOICE_LABEL[s] || s)));
  }
  m.append(h("h1", {}, "Decisions for the clinical supervisor"), h("div", { class: "split" }, list, decisionCard(decisionById(id))));
}

function decisionCard(d) {
  const log = S.boot.decision_log[d.id] || [];
  const last = latest(log);
  let choice = last ? last.choice : "";
  const draft = typeof d.draft === "string" ? d.draft : JSON.stringify(d.draft, null, 1);
  const big = draft.split("\n").length > 6;
  const ta = h("textarea", { class: big ? "big" : "", value: last && last.value ? last.value : draft });
  const why = h("textarea", { placeholder: "Reason or comments (required if you change or reject)", value: last ? last.rationale : "" });
  const radios = h("div", { class: "opts" }, CHOICES.map(([v, l]) =>
    h("label", {}, h("input", { type: "radio", name: "choice", value: v, checked: v === choice, onchange: () => (choice = v) }), h("span", {}, l))));
  const save = async () => {
    if (!needRater()) return;
    if (!choice) return flash("Choose approve, approve with changes, reject or defer", true);
    if (choice === "approve" && ta.value.trim() !== draft.trim()) {
      choice = "approve_with_changes";
      radios.querySelector('input[value="approve_with_changes"]').checked = true;
      if (!why.value.trim()) { why.focus(); return flash("You edited the draft: say briefly what you changed and why", true); }
    }
    try {
      const e = await api("/api/decision", { id: d.id, rater: S.rater, choice, value: ta.value, rationale: why.value });
      (S.boot.decision_log[d.id] = S.boot.decision_log[d.id] || []).push(e);
      S.boot.decision_state = recount();
      flash(`${d.id} signed: ${CHOICE_LABEL[choice]}`);
      render();
    } catch (err) { flash(err.message, true); }
  };
  return h("div", { class: "card" },
    h("div", { class: "muted small" }, `${d.id} · ${d.group}`),
    h("h2", { style: "margin-top:4px" }, d.title),
    h("p", {}, d.why),
    d.context ? h("ul", { class: "ctx" }, d.context.map((c) => h("li", {}, c))) : null,
    d.files ? h("p", { class: "muted small" }, "Files: ", d.files.join(", ")) : null,
    h("h3", {}, "What to decide"), h("p", {}, d.ask),
    h("div", { class: "field" }, h("div", { class: "lab" }, "Your decision"), radios),
    h("div", { class: "field" }, h("div", { class: "lab" }, "Text you are signing (the draft, edited if you change it)"), ta),
    h("div", { class: "field" }, h("div", { class: "lab" }, "Reason / comments"), why),
    h("div", { class: "row" }, h("button", { class: "btn primary", onclick: save }, "Sign and save"),
      h("button", { class: "btn", onclick: () => { ta.value = draft; } }, "Reset text to draft"),
      last ? h("span", { class: "muted small" }, `Last: ${CHOICE_LABEL[last.choice]} by ${last.rater}, ${fmtTime(last.saved_at)}`) : null),
    log.length ? h("div", { class: "hist" }, h("h3", {}, "History"),
      [...log].reverse().map((e) => h("div", {}, `${fmtTime(e.saved_at)} · ${e.rater} · ${CHOICE_LABEL[e.choice]}`, e.rationale ? ` · ${e.rationale}` : ""))) : null);
}

function recount() {
  const counts = {};
  for (const d of S.boot.decisions) { const s = decisionStatus(d.id); counts[s] = (counts[s] || 0) + 1; }
  return { counts, total: S.boot.decisions.length };
}

// ------------------------------------------------------------------------------------------------ reviews
function viewPackets(m) {
  const B = S.boot;
  m.append(h("h1", {}, "Item reviews"),
    h("p", { class: "muted" }, "Rate each item on its own. Where a judge is being validated, its answer is hidden until you have rated every item in the packet."));
  const grid = h("div", { class: "packets" });
  for (const p of B.packets) {
    if (!p.built) { grid.append(h("div", { class: "card" }, h("b", {}, p.id), h("p", { class: "muted" }, "Not built: run scripts/signoff/build_packets.py"))); continue; }
    const done = (B.progress[p.id] || {})[S.rater] || 0;
    grid.append(h("div", { class: "card", tabindex: 0, onclick: () => go(`#reviews/${p.id}/${firstUnrated(p.id, done)}`) },
      h("div", { class: "muted small" }, p.task, p.blinded ? " · blinded" : ""),
      h("h3", { style: "margin-top:2px" }, p.title),
      h("p", { class: "small" }, p.purpose),
      h("div", { class: "small muted" }, `${p.n} items · about ${Math.round(p.n * p.minutes_per_item)} min`),
      h("div", { class: "bar" }, h("div", { style: `width:${Math.round((100 * done) / p.n)}%` })),
      h("div", { class: "small" }, RATER_RE.test(S.rater) ? `You: ${done} / ${p.n}` : "Enter your initials to start")));
  }
  m.append(grid, h("h2", {}, "Not yet available"),
    h("div", { class: "card" }, h("table", {}, h("tbody", {}, B.unavailable.map((u) => h("tr", {}, h("td", {}, h("b", {}, u.task)), h("td", {}, u.reason)))))));
}

function firstUnrated(pid, done) {
  const rv = S.reviews[`${pid}|${S.rater}`];
  const pk = S.packets[pid];
  if (rv && pk) { const i = pk.items.findIndex((it) => !rv[it.id]); return i < 0 ? 0 : i; }
  return done || 0;
}

async function viewPacket(m, pid, idx) {
  if (!needRater()) { m.append(h("div", { class: "card note" }, "Enter your initials (top right) to start rating.")); return; }
  const pk = S.packets[pid] || (S.packets[pid] = await api(`/api/packet?id=${encodeURIComponent(pid)}`));
  const key = `${pid}|${S.rater}`;
  const rv = S.reviews[key] || (S.reviews[key] = await api(`/api/reviews?packet=${encodeURIComponent(pid)}&rater=${S.rater}`));
  const n = pk.items.length;
  idx = Math.max(0, Math.min(n - 1, idx || 0));
  const it = pk.items[idx];
  const prev = rv[it.id] || {};
  const blinded = !!pk.compare;
  const nDone = pk.items.filter((x) => rv[x.id]).length;
  const nextUnrated = () => { for (let k = 1; k <= n; k++) { const j = (idx + k) % n; if (!rv[pk.items[j].id]) return j; } return idx; };

  const form = {};
  const fields = pk.fields.map((f, fi) => {
    if (f.type === "choice") {
      form[f.name] = prev[f.name] || "";
      return h("div", { class: "field" }, h("div", { class: "lab" }, f.label, f.required ? "" : h("span", { class: "muted" }, " (optional)")),
        h("div", { class: "opts" }, f.options.map((o, oi) => h("label", {},
          h("input", { type: "radio", name: `f_${f.name}`, value: o.value, checked: prev[f.name] === o.value,
            onchange: () => { form[f.name] = o.value; S.dirty = true; } }),
          h("span", { class: "key" }, fi === 0 && oi < 9 ? String(oi + 1) : ""), h("span", {}, o.label)))));
    }
    const ta = h("textarea", { value: prev[f.name] || "", oninput: () => { form[f.name] = ta.value; S.dirty = true; } });
    form[f.name] = prev[f.name] || "";
    return h("div", { class: "field" }, h("div", { class: "lab" }, f.label), ta);
  });

  const save = async (advance) => {
    try {
      const e = await api("/api/review", { packet: pid, rater: S.rater, item_id: it.id, response: form });
      rv[it.id] = e;
      S.boot.progress[pid] = S.boot.progress[pid] || {};
      S.boot.progress[pid][S.rater] = Object.keys(rv).length;
      S.dirty = false;
      flash(`Saved item ${idx + 1}`);
      if (advance) go(`#reviews/${pid}/${nextUnrated()}`); else render();
    } catch (err) { flash(err.message, true); }
  };

  m.append(
    h("div", { class: "row" }, h("button", { class: "btn", onclick: () => go("#reviews") }, "← All packets"),
      h("b", {}, pk.title)),
    h("details", { class: "card", open: nDone === 0 ? true : null }, h("summary", {}, "Instructions"),
      h("ul", { class: "ctx" }, pk.instructions.map((x) => h("li", {}, x)))),
    h("div", { class: "row card" },
      h("button", { class: "btn", disabled: idx === 0 ? true : null, onclick: () => go(`#reviews/${pid}/${idx - 1}`) }, "← Previous"),
      h("button", { class: "btn", disabled: idx === n - 1 ? true : null, onclick: () => go(`#reviews/${pid}/${idx + 1}`) }, "Next →"),
      h("button", { class: "btn", onclick: () => go(`#reviews/${pid}/${nextUnrated()}`) }, "Next unrated"),
      h("span", {}, "Go to ", h("input", { class: "jump", type: "number", min: 1, max: n, value: idx + 1,
        onchange: (ev) => go(`#reviews/${pid}/${Number(ev.target.value) - 1}`) }), ` of ${n}`),
      h("span", { class: "muted" }, ` · ${nDone} rated`),
      h("div", { class: "bar", style: "flex:1;min-width:120px" }, h("div", { style: `width:${Math.round((100 * nDone) / n)}%` }))),
    h("div", { class: "card" },
      h("div", { class: "muted small" }, `Item ${idx + 1} of ${n}`, blinded ? "" : ` · ${it.id}`, rv[it.id] ? ` · saved ${fmtTime(rv[it.id].saved_at)}` : " · not yet rated"),
      it.blocks.map(renderBlock)),
    h("div", { class: "card" }, fields,
      h("div", { class: "row" }, h("button", { class: "btn primary", onclick: () => save(true) }, "Save and next unrated"),
        h("button", { class: "btn", onclick: () => save(false) }, "Save"),
        h("span", { class: "muted small" }, "Keys: 1-9 choose in the first question · Ctrl+Enter save and next · ← → move"))));

  document.onkeydown = (ev) => {
    if (route().view !== "reviews" || !route().a) { document.onkeydown = null; return; }
    const typing = ["TEXTAREA", "INPUT", "SELECT"].includes(document.activeElement.tagName) && document.activeElement.type !== "radio";
    if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") { ev.preventDefault(); save(true); return; }
    if (typing) return;
    const f0 = pk.fields.find((f) => f.type === "choice");
    if (f0 && /^[1-9]$/.test(ev.key) && Number(ev.key) <= f0.options.length) {
      const inp = document.querySelector(`input[name="f_${f0.name}"][value="${CSS.escape(f0.options[Number(ev.key) - 1].value)}"]`);
      if (inp) { inp.checked = true; inp.dispatchEvent(new Event("change")); }
    } else if (ev.key === "ArrowRight" && idx < n - 1) go(`#reviews/${pid}/${idx + 1}`);
    else if (ev.key === "ArrowLeft" && idx > 0) go(`#reviews/${pid}/${idx - 1}`);
  };
}

function renderBlock(b) {
  const lab = h("div", { class: "lab" }, b.label);
  if (b.list) return h("div", { class: "blk" }, lab, b.list.length ? h("ol", {}, b.list.map((x) => h("li", {}, x))) : h("span", { class: "muted" }, "(empty)"));
  if (b.pre !== undefined) return h("div", { class: "blk" }, lab, h("pre", {}, b.pre));
  if (b.long !== undefined) {
    const box = h("div", { class: "long" }, b.long || "(empty)");
    return h("div", { class: "blk" }, lab, box,
      (b.long || "").length > 1200 ? h("button", { class: "btn small", onclick: (ev) => { box.classList.toggle("open"); ev.target.textContent = box.classList.contains("open") ? "Collapse" : "Show all"; } }, "Show all") : null);
  }
  return h("div", { class: "blk" }, lab, h("div", { class: b.emph ? "emph" : "" }, b.text));
}

// ------------------------------------------------------------------------------------------------ results
async function viewResults(m) {
  m.append(h("h1", {}, "Results"));
  if (!needRater()) { m.append(h("div", { class: "card note" }, "Enter your initials to see your results.")); return; }
  const R = await api(`/api/results?rater=${S.rater}`);
  const st = S.boot.decision_state;
  m.append(h("div", { class: "card" }, h("h2", { style: "margin-top:0" }, "Decisions"),
    h("p", {}, Object.entries(st.counts).map(([k, v]) => [pill(k, `${CHOICE_LABEL[k] || k}: ${v}`), " "])),
    h("p", { class: "muted small" }, "For the record in the repository, engineering runs: python scripts/signoff/report.py --write (writes docs/CLINICAL_SIGNOFF.md).")));
  for (const p of S.boot.packets.filter((x) => x.built)) {
    const r = R[p.id];
    if (!r) continue;
    const labels = Object.fromEntries(p.fields.filter((f) => f.type === "choice").map((f) => [f.name, Object.fromEntries(f.options.map((o) => [o.value, o.label]))]));
    const card = h("div", { class: "card" }, h("h2", { style: "margin-top:0" }, p.title), h("div", { class: "muted" }, `${r.rated} of ${r.total} rated`));
    if (r.judge) card.append(judgeBlock(r.judge));
    if (r.inter_rater) {
      card.append(h("h3", {}, "Agreement with other raters"));
      for (const [o, x] of Object.entries(r.inter_rater))
        card.append(h("div", {}, `${o}: `, x.locked ? h("span", { class: "muted" }, x.locked) : `κ ${x.kappa} [${x.ci.join(", ")}], raw agreement ${pct(x.agreement)}, n = ${x.n}`));
    }
    const fs = Object.entries(r.fields).filter(([, s]) => s.n);
    if (fs.length) {
      card.append(h("h3", {}, "Your answers"));
      card.append(h("table", {}, h("tbody", {}, fs.map(([name, s]) => h("tr", {},
        h("td", {}, p.fields.find((f) => f.name === name).label),
        h("td", {}, s.mean !== undefined ? `mean ${s.mean}; ` : "", Object.entries(s.counts).filter(([, c]) => c).map(([v, c]) => `${(labels[name][v] || v).split(":")[0]}: ${c}`).join(" · ")))))));
    }
    m.append(card);
  }
}

const pct = (x) => (x === null || x === undefined ? "–" : `${Math.round(100 * x)}%`);

function judgeBlock(j) {
  if (j.locked) return h("p", { class: "note" }, "Agreement with the judge is ", j.locked, ".");
  const out = h("div", {}, h("h3", {}, `Agreement with the LLM judge (n = ${j.n})`));
  if (j.kappa) out.append(h("div", {}, `κ (${j.kappa.weights} weights) ${j.kappa.value} [${j.kappa.ci.join(", ")}], raw agreement ${pct(j.kappa.agreement)}`));
  if (j.binary) {
    const b = j.binary;
    out.append(h("div", {}, `"${b.name}": κ ${b.kappa} [${b.ci.join(", ")}], agreement ${pct(b.agreement)}; when you said yes the judge said yes ${pct(b.judge_positive_when_clinician_positive)}; when you said no the judge said no ${pct(b.judge_negative_when_clinician_negative)}`),
      h("div", { class: "muted small" }, `both yes ${b.table.both_positive} · you only ${b.table.clinician_only} · judge only ${b.table.judge_only} · both no ${b.table.both_negative}`));
    if (j.population_estimate) {
      out.append(h("div", { class: "small" }, "Rate in the full judged population, re-weighted for the stratified sample (your rating vs the judge's):"),
        h("ul", { class: "ctx small" }, Object.entries(j.population_estimate).map(([src, e]) => h("li", {}, `${src}: you ${pct(e.clinician_rate)} vs judge ${pct(e.judge_rate)} (${e.rated} rated)`))));
    }
  }
  return out;
}

// ------------------------------------------------------------------------------------------------ start
async function start() {
  const inp = $("#rater");
  inp.value = S.rater;
  inp.addEventListener("change", () => {
    const v = inp.value.trim().toUpperCase();
    inp.value = v;
    if (v && !RATER_RE.test(v)) { flash("Initials: 2-4 capital letters, optionally one digit", true); return; }
    S.rater = v;
    localStorage.setItem("signoff.rater", v);
    flash(v ? `Signed in as ${v}` : "");
    render();
  });
  document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => go(`#${b.dataset.view}`)));
  window.addEventListener("hashchange", render);
  window.addEventListener("beforeunload", (ev) => { if (S.dirty) { ev.preventDefault(); ev.returnValue = ""; } });
  try {
    S.boot = await api("/api/bootstrap");
  } catch (e) {
    $("#main").replaceChildren(h("div", { class: "card note" }, "Could not reach the sign-off server: " + e.message));
    return;
  }
  render();
}
start();
