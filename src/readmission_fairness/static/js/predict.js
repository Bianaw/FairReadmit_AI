/* Multi-step prediction form.
   All steps live in ONE <form>, so values persist while moving between steps.
   The checks here mirror service.Predictor.validate (ranges and allowed values
   come from #form-schema); the server repeats them and remains authoritative. */
(function () {
  const { pageData, icons } = window.FR;
  const schema = pageData("form-schema");
  const serverErrors = pageData("server-errors") || {};
  const form = document.getElementById("predictForm");
  if (!schema || !form) return;

  const F = schema.fields;
  const names = Object.keys(F);
  const panels = [...form.querySelectorAll(".step-panel")];
  const stepBtns = [...document.querySelectorAll(".step-btn")];
  const REVIEW = panels.length - 1;
  const $ = (id) => document.getElementById(id);
  const prevBtn = $("prevBtn"), nextBtn = $("nextBtn"), reviewBtn = $("reviewBtn");
  const touched = new Set();      // steps whose errors are shown
  let current = 0;

  // ------------------------------------------------------------ values
  function ctrl(f) { return form.elements[f]; }
  // Radios: a medication with ONE allowed value renders a single <input>, which
  // form.elements returns directly (not as a RadioNodeList); use .checked for it.
  function radios(el) {
    if (typeof RadioNodeList !== "undefined" && el instanceof RadioNodeList) return [...el];
    return el && el.type === "radio" ? [el] : null;
  }
  function getValue(f) {
    const el = ctrl(f);
    if (!el) return "";
    const rs = radios(el);
    if (rs) { const on = rs.find((r) => r.checked); return on ? on.value : ""; }
    return String(el.value || "").trim();
  }
  function setValue(f, v) {
    const el = ctrl(f);
    if (!el) return;
    const rs = radios(el);
    if (rs) {
      rs.forEach((r) => { r.checked = r.value === v; });
    } else if (el.tagName === "SELECT") {
      if (v === "" || v == null) el.selectedIndex = 0; else el.value = v;
      el.classList.toggle("placeholder", !el.value);
    } else {
      el.value = v == null ? "" : v;
    }
  }
  const stepOf = (f) => schema.steps.indexOf(F[f].step);
  const fieldsOf = (i) => names.filter((f) => stepOf(f) === i);
  const isMed = (f) => !!form.querySelector(`.med-row[data-med="${CSS.escape(f)}"]`);

  // ------------------------------------------------------------ validation
  function check(f) {
    const spec = F[f], v = getValue(f);
    if (v === "") return isMed(f) ? "Select a status" : "This field is required";
    if (spec.type === "number") {
      const n = Number(v);
      if (!Number.isFinite(n) || !Number.isInteger(n)) return "Enter a whole number";
      if (n < spec.min || n > spec.max) return `Must be between ${spec.min} and ${spec.max}`;
    } else if (!(v in spec.options)) {
      return "Value not in the list the model was trained on";
    }
    return null;
  }
  function showError(f, msg) {
    const box = form.querySelector(`[data-field="${CSS.escape(f)}"]`);
    if (!box) return;
    box.classList.toggle("invalid", !!msg);
    const m = box.querySelector(".err-msg span") || box.querySelector(".med-err");
    if (m) {
      if (msg) m.textContent = msg;
      if (m.classList.contains("med-err")) m.hidden = !msg;
    }
    const input = box.querySelector("input:not([type=radio]), select");
    if (input) input.setAttribute("aria-invalid", msg ? "true" : "false");
  }
  function validateStep(i, show = true) {
    const bad = [];
    fieldsOf(i).forEach((f) => {
      const msg = check(f);
      if (msg) bad.push(f);
      if (show) showError(f, msg);
    });
    return bad;
  }
  function focusField(f) {
    const box = form.querySelector(`[data-field="${CSS.escape(f)}"]`);
    if (!box) return;
    const acc = box.closest("details");
    if (acc) acc.open = true;
    box.scrollIntoView({ behavior: "smooth", block: "center" });
    const input = box.querySelector("input, select");
    if (input) setTimeout(() => input.focus({ preventScroll: true }), 250);
  }

  // ------------------------------------------------------------ status / progress
  function refreshStatus() {
    let filled = 0;
    names.forEach((f) => { if (!check(f)) filled++; });
    $("completeText").textContent = `${filled} of ${names.length} fields completed`;
    stepBtns.forEach((b, i) => {
      if (i === REVIEW) { b.classList.toggle("done", filled === names.length && current === REVIEW); return; }
      const bad = validateStep(i, false).length;
      b.classList.toggle("done", bad === 0 && i !== current);
      b.classList.toggle("has-error", bad > 0 && touched.has(i) && i !== current);
      const dot = b.querySelector(".step-dot .n");
      if (dot) dot.textContent = bad === 0 && i !== current ? "✓" : String(i + 1);
    });
    medCounts();
  }

  function go(i) {
    current = Math.max(0, Math.min(REVIEW, i));
    panels.forEach((p, k) => p.classList.toggle("active", k === current));
    stepBtns.forEach((b, k) => { b.classList.toggle("current", k === current); b.setAttribute("aria-selected", k === current); });
    $("progressBar").style.width = `${((current + 1) / panels.length) * 100}%`;
    $("progressText").textContent = current === REVIEW ? `Review · step ${panels.length} of ${panels.length}`
      : `Step ${current + 1} of ${panels.length}`;
    prevBtn.disabled = current === 0;
    nextBtn.hidden = current >= REVIEW;
    reviewBtn.hidden = current >= REVIEW;
    if (current === REVIEW) buildReview();
    refreshStatus();
    const top = document.getElementById("wizard");
    if (top && top.getBoundingClientRect().top < 0) top.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function next() {
    touched.add(current);
    const bad = validateStep(current);
    if (bad.length) { refreshStatus(); return focusField(bad[0]); }
    go(current + 1);
  }
  function toReview() {
    for (let i = 0; i < REVIEW; i++) {
      touched.add(i);
      const bad = validateStep(i);
      if (bad.length) { go(i); validateStep(i); return focusField(bad[0]); }
    }
    go(REVIEW);
  }

  // ------------------------------------------------------------ review summary
  function display(f) {
    const v = getValue(f), spec = F[f];
    if (v === "") return null;
    if (spec.type === "number") return f === "time_in_hospital" ? `${v} days` : v;
    return spec.options[v] || v;
  }
  function buildReview() {
    const grid = $("reviewGrid");
    grid.innerHTML = "";
    const titles = stepBtns.slice(0, REVIEW).map((b) => b.querySelector(".step-txt b").textContent);
    titles.forEach((title, i) => {
      const sec = document.createElement("div");
      sec.className = "review-sec";
      const h = document.createElement("h3");
      h.textContent = title;
      const edit = document.createElement("button");
      edit.type = "button"; edit.className = "btn btn-ghost btn-sm"; edit.dataset.goto = i;
      edit.innerHTML = '<i data-lucide="pencil"></i>Edit';
      h.appendChild(edit);
      const dl = document.createElement("dl");
      const add = (label, value, missing) => {
        const dt = document.createElement("dt"); dt.textContent = label;
        const dd = document.createElement("dd"); dd.textContent = value; if (missing) dd.className = "missing";
        dl.append(dt, dd);
      };
      const meds = [];
      fieldsOf(i).forEach((f) => {
        const d = display(f);
        if (isMed(f)) { meds.push([f, d]); return; }
        let text = d == null ? "Missing" : d;
        if (f === "age" && d) text += ` → threshold group ${schema.age_groups[getValue(f)]}`;
        add(F[f].label, text, d == null);
      });
      if (meds.length) {
        const used = meds.filter(([f, d]) => d && getValue(f) !== "No");
        const notGiven = meds.filter(([f]) => getValue(f) === "No").length;
        const missing = meds.filter(([, d]) => !d).length;
        used.forEach(([f, d]) => add(F[f].label, d));
        add("Not prescribed", `${notGiven} medication${notGiven === 1 ? "" : "s"}`);
        if (missing) add("Status missing", `${missing} medication${missing === 1 ? "" : "s"}`, true);
      }
      sec.append(h, dl);
      grid.appendChild(sec);
    });
    const s = $("sampleField").value;
    if (s && schema.samples[s]) {
      const note = document.createElement("p");
      note.className = "small muted"; note.style.gridColumn = "1 / -1"; note.style.margin = "0";
      note.textContent = `Values originate from ${schema.samples[s].title} (synthetic demonstration record).`;
      grid.appendChild(note);
    }
    icons();
  }

  // ------------------------------------------------------------ medications
  const medRows = [...form.querySelectorAll(".med-row")];
  function medCounts() {
    let used = 0, open = 0;
    form.querySelectorAll("details.acc").forEach((d) => {
      let u = 0, o = 0;
      d.querySelectorAll(".med-row").forEach((r) => {
        const v = getValue(r.dataset.med);
        if (!v) o++; else if (v !== "No") u++;
      });
      used += u; open += o;
      const badge = d.querySelector("[data-class-count]");
      badge.textContent = o ? `${o} unanswered` : (u ? `${u} in use` : "none in use");
      badge.classList.toggle("active", !o && u > 0);
    });
    const c = $("medCount");
    if (c) c.textContent = `${used} in use · ${open} unanswered`;
  }
  const search = $("medSearch");
  if (search) {
    search.addEventListener("input", () => {
      const q = search.value.trim().toLowerCase();
      form.querySelectorAll("details.acc").forEach((d) => {
        let any = false;
        d.querySelectorAll(".med-row").forEach((r) => {
          const hit = !q || r.dataset.med.toLowerCase().includes(q) || d.dataset.class.toLowerCase().includes(q);
          r.hidden = !hit; any = any || hit;
        });
        d.hidden = !any;
        if (q && any) d.open = true;
      });
    });
  }
  const fillNo = $("medFillNo");
  if (fillNo) fillNo.addEventListener("click", () => {
    medRows.forEach((r) => {
      const f = r.dataset.med;
      if (!getValue(f) && "No" in F[f].options) { setValue(f, "No"); showError(f, null); }
    });
    refreshStatus();
  });
  const expand = $("medExpand");
  if (expand) expand.addEventListener("click", () => {
    const acc = [...form.querySelectorAll("details.acc")];
    const openAll = acc.some((d) => !d.open);
    acc.forEach((d) => { d.open = openAll; });
    expand.lastChild.textContent = openAll ? "Collapse all" : "Expand all";
  });

  // ------------------------------------------------------------ samples & reset
  const menu = $("sampleMenu"), sampleBtn = $("sampleBtn");
  sampleBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    menu.hidden = !menu.hidden;
    sampleBtn.setAttribute("aria-expanded", String(!menu.hidden));
  });
  document.addEventListener("click", (e) => { if (!e.target.closest(".dropdown")) menu.hidden = true; });
  menu.addEventListener("click", (e) => {
    const b = e.target.closest("[data-sample]");
    if (!b) return;
    const s = schema.samples[b.dataset.sample];
    names.forEach((f) => { setValue(f, s.record[f] ?? ""); showError(f, null); });
    $("sampleField").value = b.dataset.sample;
    $("sampleTitle").textContent = `${s.title} loaded – synthetic demonstration data.`;
    $("sampleSummary").textContent = s.summary;
    $("sampleBanner").hidden = false;
    const se = $("serverErrors"); if (se) se.hidden = true;
    menu.hidden = true;
    touched.clear();
    go(0);
  });

  $("resetBtn").addEventListener("click", () => {
    const any = names.some((f) => getValue(f) !== "");
    if (any && !window.confirm("Clear all entered values?")) return;
    names.forEach((f) => { setValue(f, ""); showError(f, null); });
    $("sampleField").value = "";
    $("sampleBanner").hidden = true;
    const se = $("serverErrors"); if (se) se.hidden = true;
    if (search) { search.value = ""; search.dispatchEvent(new Event("input")); }
    touched.clear();
    go(0);
  });

  // ------------------------------------------------------------ events
  prevBtn.addEventListener("click", () => go(current - 1));
  nextBtn.addEventListener("click", next);
  reviewBtn.addEventListener("click", toReview);
  document.addEventListener("click", (e) => {
    const b = e.target.closest("[data-goto]");
    if (!b) return;
    const i = Number(b.dataset.goto);
    if (i === REVIEW) toReview(); else go(i);
  });
  form.addEventListener("input", onEdit);
  form.addEventListener("change", onEdit);
  function onEdit(e) {
    const f = e.target.name;
    if (!f || !F[f]) return;
    if (e.target.tagName === "SELECT") e.target.classList.toggle("placeholder", !e.target.value);
    const box = form.querySelector(`[data-field="${CSS.escape(f)}"]`);
    if (box && box.classList.contains("invalid")) showError(f, check(f));
    refreshStatus();
  }
  form.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && e.target.tagName === "INPUT" && e.target.type !== "search") {
      e.preventDefault();
      if (current < REVIEW) next();
    }
    if (e.key === "Enter" && e.target.type === "search") e.preventDefault();
  });
  form.addEventListener("submit", (e) => {
    for (let i = 0; i < REVIEW; i++) {
      if (validateStep(i, false).length) {
        e.preventDefault();
        touched.add(i); go(i); const bad = validateStep(i);
        return focusField(bad[0]);
      }
    }
    const btn = $("submitBtn");
    btn.disabled = true;
    btn.innerHTML = '<i data-lucide="loader-circle"></i>Predicting…';
    icons();
  });

  // ------------------------------------------------------------ initial state
  const errFields = Object.keys(serverErrors).filter((f) => F[f]);
  if (errFields.length) {
    errFields.forEach((f) => touched.add(stepOf(f)));
    go(Math.min(...errFields.map(stepOf)));
    errFields.forEach((f) => showError(f, serverErrors[f]));
    focusField(errFields.find((f) => stepOf(f) === current));
  } else {
    // Deep links: #step-1 … #step-4, #review
    const m = /^#(?:step-(\d)|(review))$/.exec(location.hash);
    if (m && m[2]) toReview();
    else go(m ? Number(m[1]) - 1 : 0);
  }
})();
