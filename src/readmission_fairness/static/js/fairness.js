/* Fairness Analysis page. Values come from #page-data (stage-C result files). */
(function () {
  const { COLORS, fmt, group, nearlySame, pageData, chart, segmented, naBox } = window.FR;
  const d = pageData();
  if (!d) return;
  const metrics = Object.fromEntries(d.metrics.map((m) => [m.key, m]));
  const attrs = Object.entries(d.attributes);
  const state = { split: "test", scope: "stable groups", metric: d.metrics[0].key,
                  gsplit: "test", rattr: attrs[0][0], rate: "recall", rsplit: "test" };

  // ---------------------------------------------------- metric chart
  function improved(m, b, f) {
    if (b == null || f == null) return null;
    if (m.better === "one") return Math.abs(1 - f) < Math.abs(1 - b) ? true : Math.abs(1 - f) > Math.abs(1 - b) ? false : null;
    return f < b ? true : f > b ? false : null;
  }
  function drawMetric() {
    const m = metrics[state.metric];
    const sum = (((d.summary || {})[state.split] || {})[state.scope] || {})[state.metric];
    document.getElementById("metricHelp").textContent = `${m.label}: ${m.help}`;
    document.getElementById("fBetter").textContent = m.better === "one"
      ? "Closer to 1.0 is fairer (1.0 = equal flag rates)." : "Lower is fairer (0 = no gap).";
    if (!sum) return naBox("fChart");
    const labels = attrs.map(([, l]) => l);
    const base = attrs.map(([a]) => sum[a] && sum[a].baseline);
    const fin = attrs.map(([a]) => sum[a] && sum[a].final);
    const lines = m.better === "one" ? [{ value: 1, label: "Parity (1.0)", color: COLORS.text2 }] : [];
    chart("fChart", {
      type: "bar",
      data: { labels, datasets: [
        { label: "Baseline Model", data: base, backgroundColor: COLORS.baseline },
        { label: "Final Model", data: fin, backgroundColor: COLORS.final },
      ] },
      options: {
        scales: { y: { beginAtZero: true, suggestedMax: m.better === "one" ? 1.05 : undefined,
                       ticks: { callback: (v) => fmt.num(v, 2) } }, x: { grid: { display: false } } },
        plugins: { tooltip: { callbacks: { label: (c) => ` ${c.dataset.label}: ${fmt.num(c.raw, nearlySame(base[c.dataIndex], fin[c.dataIndex]) ? 4 : 3)}` } },
                   refLine: { lines } },
      },
    });
    attrs.forEach(([a], i) => {
      const badge = document.getElementById(`delta-${a}`);
      const vals = document.getElementById(`fvals-${a}`);
      const near = nearlySame(base[i], fin[i]);     // equal once rounded: say so and add a digit
      const ok = near ? null : improved(m, base[i], fin[i]);
      vals.textContent = `${fmt.num(base[i], near ? 4 : 3)} → ${fmt.num(fin[i], near ? 4 : 3)}`;
      badge.className = "badge " + (ok === true ? "ok" : ok === false ? "bad" : "");
      badge.textContent = ok === true ? "Improved" : ok === false ? "Worsened" : (base[i] == null ? "n/a" : near ? "Nearly unchanged" : "Unchanged");
    });
  }

  // ---------------------------------------------------- per-group rates chart
  function drawRates() {
    const rows = ((d.groups || {})[state.rsplit] || []).filter((r) => r.attribute === state.rattr);
    if (!rows.length) return naBox("rChart");
    const key = state.rate === "recall" ? ["recall_baseline", "recall_final"] : ["fpr_baseline", "fpr_final"];
    chart("rChart", {
      type: "bar",
      data: {
        labels: rows.map((r) => group(r.group) + (r.stable ? "" : " *")),
        datasets: [
          { label: "Baseline Model", data: rows.map((r) => r[key[0]]), backgroundColor: COLORS.baseline },
          { label: "Final Model", data: rows.map((r) => r[key[1]]), backgroundColor: COLORS.final },
        ],
      },
      options: {
        scales: { y: { beginAtZero: true, max: 1, ticks: { callback: (v) => fmt.pct(v, 0) } }, x: { grid: { display: false } } },
        plugins: {
          tooltip: { callbacks: {
            label: (c) => ` ${c.dataset.label}: ${fmt.pct(c.raw)}`,
            afterBody: (c) => { const r = rows[c[0].dataIndex]; return [`n = ${fmt.int(r.n)}, positives = ${fmt.int(r.positives)}`, r.stable ? "Stable: enough cases" : "Unstable: too few cases, interpret with caution"]; },
          } },
        },
      },
    });
  }

  // ---------------------------------------------------- group table
  function drawTable() {
    const tb = document.querySelector("#groupTable tbody");
    const rows = (d.groups || {})[state.gsplit] || [];
    tb.innerHTML = "";
    if (!rows.length) { tb.innerHTML = '<tr><td colspan="10" class="muted">Not available</td></tr>'; return; }
    rows.forEach((r) => {
      const tr = document.createElement("tr");
      if (!r.stable) tr.className = "dim";
      const cells = [
        r.attribute_label, group(r.group), fmt.int(r.n), fmt.int(r.positives),
        fmt.pct(r.recall_baseline), fmt.pct(r.recall_final),
        r.recall_ci && r.recall_ci[0] != null ? `${fmt.pct(r.recall_ci[0], 0)}–${fmt.pct(r.recall_ci[1], 0)}` : "n/a",
        fmt.pct(r.fpr_baseline), fmt.pct(r.fpr_final),
      ];
      cells.forEach((c, i) => {
        const td = document.createElement("td");
        td.textContent = c;
        if (i >= 2) td.className = "num";
        tr.appendChild(td);
      });
      const st = document.createElement("td");
      st.innerHTML = r.stable ? '<span class="badge ok">Stable</span>' : '<span class="badge warn">Unstable</span>';
      tr.appendChild(st);
      tb.appendChild(tr);
    });
  }

  segmented("#fSplit", (v) => { state.split = v; drawMetric(); });
  segmented("#fScope", (v) => { state.scope = v; drawMetric(); });
  segmented("#fMetric", (v) => { state.metric = v; drawMetric(); });
  segmented("#gSplit", (v) => { state.gsplit = v; drawTable(); });
  segmented("#rAttr", (v) => { state.rattr = v; drawRates(); });
  segmented("#rRate", (v) => { state.rate = v; drawRates(); });
  segmented("#rSplit", (v) => { state.rsplit = v; drawRates(); });
  drawMetric(); drawRates(); drawTable();
})();

/* Majority vs. Minority Group Comparison. Values come from #page-data.gc
   (stage-C per-group result files, read by results.group_comparison). */
(function () {
  const { COLORS, fmt, group, pageData, chart, segmented, naBox } = window.FR;
  const d = pageData();
  const gc = d && d.gc;
  if (!gc || !gc.data || !document.getElementById("mChart")) return;
  const metrics = Object.fromEntries(gc.metrics.map((m) => [m.key, m]));
  const roleLabel = { majority: "Majority", minority: "Minority", intermediate: "Intermediate",
                      minority_combined: "Minorities combined", missing: "Missing data" };
  const roleBadge = { majority: "dark", minority: "teal", intermediate: "", minority_combined: "teal", missing: "warn" };
  const sel = (id) => document.getElementById(id);
  const state = { attr: Object.keys(d.attributes)[0], split: "test",
                  metric: sel("mMetric").value, model: sel("mModel").value,
                  before: sel("mBefore") ? sel("mBefore").value : "baseline" };
  const EPS = 0.005;   // |change| below half a percentage point counts as unchanged

  function rowsFor(approach) {
    return (((gc.data[state.split] || {})[approach] || {})[state.attr]) || [];
  }
  function verdict(m, delta) {
    if (delta == null) return null;
    if (Math.abs(delta) < EPS) return 0;
    return (m.better === "higher" ? delta > 0 : delta < 0) ? 1 : -1;
  }
  function label(r) {
    const role = gc.roles[state.attr] || {};
    let s = group(r.group);
    if (state.attr === "gender" && role.balanced) s += r.role === "majority" ? " (larger)" : " (smaller)";
    return s + (r.stable ? "" : " *");
  }

  function draw() {
    const m = metrics[state.metric];
    const before = rowsFor(state.before);
    const after = rowsFor(state.model);
    const nameOf = (k) => (gc.models.find((x) => x.approach === k) || {}).name || k;
    const modelName = nameOf(state.model);
    const beforeName = nameOf(state.before);
    sel("mNote").textContent = gc.notes[state.attr] || "";
    if (!before.length || !after.length) { naBox("mChart"); return; }
    const aft = Object.fromEntries(after.map((r) => [r.group, r]));

    chart("mChart", {
      type: "bar",
      data: { labels: before.map(label), datasets: [
        { label: `Before: ${beforeName}`, data: before.map((r) => r[state.metric]), backgroundColor: COLORS.baseline },
        { label: `After: ${modelName}`, data: before.map((r) => (aft[r.group] || {})[state.metric]), backgroundColor: COLORS.final },
      ] },
      options: {
        scales: { y: { beginAtZero: true, max: 1, ticks: { callback: (v) => fmt.pct(v, 0) } }, x: { grid: { display: false } } },
        plugins: { tooltip: { callbacks: {
          label: (c) => ` ${c.dataset.label}: ${fmt.pct(c.raw)}`,
          afterBody: (c) => { const r = before[c[0].dataIndex]; return [`${roleLabel[r.role]} · n = ${fmt.int(r.n)}, positives = ${fmt.int(r.positives)}`, r.stable ? "Stable: enough cases" : "Unstable: too few cases, interpret with caution"]; },
        } } },
      },
    });

    // ---- gaps: each minority (and the combined row) against the majority
    const maj = before.find((r) => r.role === "majority");
    const majA = maj && aft[maj.group];
    sel("mGapHelp").textContent = `${m.label}, minority minus majority (${maj ? group(maj.group) : "n/a"}). Closer to 0 = smaller gap.`;
    const gapBox = sel("mGaps"); gapBox.innerHTML = "";
    before.filter((r) => r.role === "minority" || r.role === "minority_combined").forEach((r) => {
      const a = aft[r.group];
      const g0 = (maj && r[state.metric] != null && maj[state.metric] != null) ? r[state.metric] - maj[state.metric] : null;
      const g1 = (majA && a && a[state.metric] != null && majA[state.metric] != null) ? a[state.metric] - majA[state.metric] : null;
      const ch = g0 == null || g1 == null ? null : Math.abs(g1) - Math.abs(g0);
      const tone = ch == null ? "" : Math.abs(ch) < EPS ? "" : ch < 0 ? "ok" : "bad";
      const word = ch == null ? "n/a" : Math.abs(ch) < EPS ? "Nearly unchanged" : ch < 0 ? "Gap narrowed" : "Gap widened";
      const div = document.createElement("div");
      div.className = "tiny";
      div.style.cssText = "display:flex;justify-content:space-between;gap:8px;padding:4px 0;border-top:1px solid var(--border, #eee)";
      div.innerHTML = `<span>${label(r)}</span><span class="num">${g0 == null ? "n/a" : fmt.pp(g0)} → ${g1 == null ? "n/a" : fmt.pp(g1)} <span class="badge ${tone}">${word}</span></span>`;
      gapBox.appendChild(div);
    });

    // ---- per-group change
    const chBox = sel("mChanges"); chBox.innerHTML = "";
    before.forEach((r) => {
      const a = aft[r.group];
      const delta = a && a[state.metric] != null && r[state.metric] != null ? a[state.metric] - r[state.metric] : null;
      const v = verdict(m, delta);
      const div = document.createElement("div");
      div.className = "tiny";
      div.style.cssText = "display:flex;justify-content:space-between;gap:8px;padding:4px 0;border-top:1px solid var(--border, #eee)";
      div.innerHTML = `<span>${label(r)}</span><span class="num">${fmt.pct(r[state.metric])} → ${fmt.pct(a && a[state.metric])} <span class="badge ${v === 1 ? "ok" : v === -1 ? "bad" : ""}">${v === 1 ? "Improved" : v === -1 ? "Worsened" : v === 0 ? "Nearly unchanged" : "n/a"} ${delta == null ? "" : fmt.pp(delta)}</span></span>`;
      chBox.appendChild(div);
    });

    // ---- table: Before / After rows per group
    const rep = ((gc.roles[state.attr] || {}).representation) || {};
    const tb = document.querySelector("#mTable tbody"); tb.innerHTML = "";
    before.forEach((r) => {
      [["Before", r], ["After", aft[r.group]]].forEach(([when, x], i) => {
        const tr = document.createElement("tr");
        if (!r.stable || r.role === "missing") tr.className = "dim";
        const share = rep[r.group] ? rep[r.group].share
          : (r.role === "minority_combined" ? (gc.roles[state.attr].minorities || []).reduce((s, g) => s + ((rep[g] || {}).share || 0), 0) : null);
        const cells = i === 0
          ? [label(r), `<span class="badge ${roleBadge[r.role]}">${roleLabel[r.role]}</span>`]
          : ["", ""];
        cells.push(when);
        cells.push(x ? fmt.int(x.n) : "n/a", i === 0 ? fmt.pct(share) : "",
                   x ? `${fmt.int(x.positives)} / ${fmt.int(x.negatives)}` : "n/a");
        ["accuracy", "balanced_accuracy", "recall_TPR", "precision", "FPR", "FNR", "f1"].forEach((k) => cells.push(x ? fmt.pct(x[k]) : "n/a"));
        cells.push(i === 0 ? (r.role === "missing" ? '<span class="badge warn">Not a group</span>'
          : r.stable ? '<span class="badge ok">Stable</span>' : '<span class="badge warn">Unstable</span>') : "");
        cells.forEach((c, j) => {
          const td = document.createElement("td");
          td.innerHTML = c;
          if (j >= 3 && j <= 12) td.className = "num";
          if (j >= 6 && j <= 12 && i === 1 && x && r[["accuracy", "balanced_accuracy", "recall_TPR", "precision", "FPR", "FNR", "f1"][j - 6]] != null) {
            const k = ["accuracy", "balanced_accuracy", "recall_TPR", "precision", "FPR", "FNR", "f1"][j - 6];
            const v = verdict(metrics[k], x[k] - r[k]);
            if (v === 1) td.style.color = "#15803D";
            if (v === -1) td.style.color = "#B91C1C";
          }
          tr.appendChild(td);
        });
        tb.appendChild(tr);
      });
    });
  }

  segmented("#mAttr", (v) => { state.attr = v; draw(); });
  segmented("#mSplit", (v) => { state.split = v; draw(); });
  sel("mMetric").addEventListener("change", (e) => { state.metric = e.target.value; draw(); });
  sel("mModel").addEventListener("change", (e) => { state.model = e.target.value; draw(); });
  if (sel("mBefore")) sel("mBefore").addEventListener("change", (e) => { state.before = e.target.value; draw(); });
  draw();
})();
