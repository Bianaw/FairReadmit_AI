/* Dataset Analysis charts. Values come from #page-data (stage-A/C result files). */
(function () {
  const { COLORS, fmt, group, pageData, chart, segmented, naBox } = window.FR;
  const d = pageData();
  if (!d) return;
  const MAIN = COLORS.secondary;
  const pos = (d.classes || []).find((c) => c.positive);
  const overall = pos ? pos.share : null;
  const xNoGrid = { grid: { display: false } };

  function countChart(id, rows, opts = {}) {
    if (!rows || !rows.length) return naBox(id);
    chart(id, {
      type: "bar",
      data: { labels: rows.map((r) => opts.label ? opts.label(r) : group(r.group)),
              datasets: [{ label: "Encounters", data: rows.map((r) => r.n), backgroundColor: opts.colors || MAIN }] },
      options: {
        indexAxis: opts.horizontal ? "y" : "x",
        scales: { [opts.horizontal ? "y" : "x"]: xNoGrid,
                  [opts.horizontal ? "x" : "y"]: { beginAtZero: true, ticks: { callback: (v) => fmt.int(v) } } },
        plugins: { legend: { display: false },
                   tooltip: { callbacks: { label: (c) => ` ${fmt.int(c.raw)} encounters (${fmt.pct(rows[c.dataIndex].share)})` } } },
      },
    });
  }

  function rateChart(id, rows, opts = {}) {
    if (!rows || !rows.length) return naBox(id);
    chart(id, {
      type: "bar",
      data: { labels: rows.map((r) => opts.label ? opts.label(r) : group(r.group)),
              datasets: [{ label: "Readmission rate", data: rows.map((r) => r.rate), backgroundColor: COLORS.primary }] },
      options: {
        scales: { x: xNoGrid, y: { beginAtZero: true, ticks: { callback: (v) => fmt.pct(v, 0) } } },
        plugins: {
          legend: { display: false },
          refLine: { lines: overall == null ? [] : [{ value: overall, label: `Overall ${fmt.pct(overall)}`, color: COLORS.warning }] },
          tooltip: { callbacks: { label: (c) => {
            const r = rows[c.dataIndex];
            return [` Rate ${fmt.pct(r.rate)} (95% CI ${fmt.pct(r.ci[0])}–${fmt.pct(r.ci[1])})`, ` n = ${fmt.int(r.n)}, readmitted = ${fmt.int(r.positives)}`];
          } } },
        },
      },
    });
  }

  const ageLabel = (r) => r.group.replace(/[\[\)]/g, "");

  // Target classes
  if (d.classes && d.classes.length) {
    chart("targetChart", {
      type: "bar",
      data: { labels: d.classes.map((c) => c.label),
              datasets: [{ data: d.classes.map((c) => c.n), backgroundColor: d.classes.map((c) => (c.positive ? COLORS.primary : "#A9D3D1")) }] },
      options: { indexAxis: "y", scales: { y: xNoGrid, x: { beginAtZero: true, ticks: { callback: (v) => fmt.int(v) } } },
                 plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => ` ${fmt.int(c.raw)} (${fmt.pct(d.classes[c.dataIndex].share)})` } } } },
    });
  } else naBox("targetChart");

  // Splits: encounters per set (stacked by class)
  if (d.splits && d.splits.length) {
    chart("splitChart", {
      type: "bar",
      data: { labels: d.splits.map((s) => `${s.split} (${fmt.pct(s.share, 0)})`), datasets: [
        { label: "Not readmitted", data: d.splits.map((s) => s.encounters - s.positives), backgroundColor: "#A9D3D1", stack: "s" },
        { label: "Readmitted < 30 days", data: d.splits.map((s) => s.positives), backgroundColor: COLORS.primary, stack: "s" },
      ] },
      options: { scales: { x: { ...xNoGrid, stacked: true }, y: { stacked: true, beginAtZero: true, ticks: { callback: (v) => fmt.int(v) } } },
                 plugins: { tooltip: { callbacks: { afterBody: (c) => { const s = d.splits[c[0].dataIndex]; return [`Patients: ${fmt.int(s.patients)}`, `Readmission rate: ${fmt.pct(s.base_rate, 2)}`]; } } } } },
    });
  } else naBox("splitChart");

  countChart("ageChart", d.age_decades, { label: ageLabel });
  let ageMode = "age_decades";
  const drawAgeRate = () => rateChart("ageRateChart", d[ageMode], { label: ageMode === "age_decades" ? ageLabel : null });
  drawAgeRate();
  segmented("#ageMode", (v) => { ageMode = v; drawAgeRate(); });
  countChart("raceChart", d.race, { horizontal: true });
  rateChart("raceRateChart", d.race);
  countChart("genderChart", d.gender);
  rateChart("genderRateChart", d.gender);

  // Missing values
  const miss = (d.missing || []).filter((m) => m.pct_before > 0);
  if (miss.length) {
    chart("missingChart", {
      type: "bar",
      data: { labels: miss.map((m) => m.column), datasets: [{ data: miss.map((m) => m.pct_before / 100),
        backgroundColor: miss.map((m) => (m.status_after === "column dropped" ? COLORS.danger : MAIN)) }] },
      options: { indexAxis: "y", scales: { y: xNoGrid, x: { beginAtZero: true, max: 1, ticks: { callback: (v) => fmt.pct(v, 0) } } },
                 plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => ` ${fmt.pct(c.raw, 2)} missing`, afterLabel: (c) => miss[c.dataIndex].handling } } } },
      plugins: [],
    });
  } else naBox("missingChart");

  // Resampling before / after
  const rs = { idx: 0, attr: "all" };
  function drawResample() {
    const a = (d.resampling || [])[rs.idx];
    if (!a) return naBox("resampleChart");
    const rows = a.groups.filter((g) => g.attribute === rs.attr);
    if (!rows.length) return naBox("resampleChart", "Not available for this attribute");
    const labels = rows.map((g) => (g.group === "all" ? "All training data" : group(g.group)));
    chart("resampleChart", {
      type: "bar",
      data: { labels, datasets: [
        { label: "Not readmitted · before", data: rows.map((g) => g.neg_before), backgroundColor: "#C9C7EE", stack: "before" },
        { label: "Readmitted · before", data: rows.map((g) => g.pos_before), backgroundColor: COLORS.baseline, stack: "before" },
        { label: "Not readmitted · after", data: rows.map((g) => g.neg_after), backgroundColor: "#A9D3D1", stack: "after" },
        { label: "Readmitted · after", data: rows.map((g) => g.pos_after), backgroundColor: COLORS.final, stack: "after" },
      ] },
      options: {
        scales: { x: { ...xNoGrid, stacked: true }, y: { stacked: true, beginAtZero: true, ticks: { callback: (v) => fmt.int(v) } } },
        plugins: { tooltip: { callbacks: {
          label: (c) => ` ${c.dataset.label}: ${fmt.int(c.raw)}`,
          afterBody: (c) => { const g = rows[c[0].dataIndex];
            const rb = g.pos_before / (g.pos_before + g.neg_before), ra = g.pos_after / (g.pos_after + g.neg_after);
            return [`Positive share: ${fmt.pct(rb)} → ${fmt.pct(ra)}`]; },
        } } },
      },
    });
  }
  segmented("#rsApproach", (v) => { rs.idx = Number(v); drawResample(); });
  segmented("#rsAttr", (v) => { rs.attr = v; drawResample(); });
  drawResample();
})();
