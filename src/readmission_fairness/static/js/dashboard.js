/* Dashboard charts. All values come from #page-data (rendered from outputs/tables). */
(function () {
  const { COLORS, fmt, nearlySame, pageData, chart, segmented, naBox } = window.FR;
  const d = pageData();
  if (!d) return;

  // ---- Class distribution (doughnut)
  if (d.classes && d.classes.length) {
    chart("classChart", {
      type: "doughnut",
      data: {
        labels: d.classes.map((c) => c.label),
        datasets: [{
          data: d.classes.map((c) => c.n),
          backgroundColor: d.classes.map((c) => (c.positive ? COLORS.primary : "#A9D3D1")),
          borderColor: "#fff", borderWidth: 3, hoverOffset: 6,
        }],
      },
      options: {
        cutout: "66%",
        plugins: {
          legend: { position: "bottom", align: "center" },
          tooltip: { callbacks: { label: (c) => ` ${fmt.int(c.raw)} encounters (${fmt.pct(d.classes[c.dataIndex].share)})` } },
        },
      },
      plugins: [{
        id: "center",
        afterDraw(ch) {
          const pos = d.classes.find((c) => c.positive);
          if (!pos) return;
          const { ctx, chartArea: a } = ch;
          const x = (a.left + a.right) / 2, y = (a.top + a.bottom) / 2;
          ctx.save(); ctx.textAlign = "center";
          ctx.fillStyle = COLORS.text; ctx.font = "700 22px Inter, system-ui";
          ctx.fillText(fmt.pct(pos.share), x, y + 2);
          ctx.fillStyle = COLORS.text2; ctx.font = "500 11px Inter, system-ui";
          ctx.fillText("readmitted < 30 days", x, y + 20);
          ctx.restore();
        },
      }],
    });
  } else naBox("classChart");

  // ---- Fairness improvement (grouped bars)
  function drawEO(split) {
    const rows = (d.eo && d.eo[split]) || [];
    if (!rows.length || rows.every((r) => r.baseline == null)) return naBox("eoChart");
    chart("eoChart", {
      type: "bar",
      data: {
        labels: rows.map((r) => r.label),
        datasets: [
          { label: "Baseline Model", data: rows.map((r) => r.baseline), backgroundColor: COLORS.baseline },
          { label: "Final Model", data: rows.map((r) => r.final), backgroundColor: COLORS.final },
        ],
      },
      options: {
        scales: { y: { beginAtZero: true, ticks: { callback: (v) => fmt.num(v, 2) } }, x: { grid: { display: false } } },
        plugins: { tooltip: { callbacks: { label: (c) => ` ${c.dataset.label}: ${fmt.num(c.raw, nearlySame(rows[c.dataIndex].baseline, rows[c.dataIndex].final) ? 4 : 3)}`,
          afterBody: (c) => (nearlySame(rows[c[0].dataIndex].baseline, rows[c[0].dataIndex].final) ? "Nearly unchanged" : "") } } },
      },
    });
  }

  // ---- Model performance (grouped bars, percentages)
  function drawPerf(split) {
    const rows = d.performance || [];
    if (!rows.length || rows.every((r) => r[split][0] == null)) return naBox("perfChart");
    chart("perfChart", {
      type: "bar",
      data: {
        labels: rows.map((r) => r.label),
        datasets: [
          { label: "Baseline Model", data: rows.map((r) => r[split][0]), backgroundColor: COLORS.baseline },
          { label: "Final Model", data: rows.map((r) => r[split][1]), backgroundColor: COLORS.final },
        ],
      },
      options: {
        scales: { y: { beginAtZero: true, max: 1, ticks: { callback: (v) => fmt.pct(v, 0) } }, x: { grid: { display: false } } },
        plugins: { tooltip: { callbacks: { label: (c) => ` ${c.dataset.label}: ${fmt.pct(c.raw)}` } } },
      },
    });
  }

  drawEO("test"); drawPerf("test");
  segmented("#eoSplit", drawEO);
  segmented("#perfSplit", drawPerf);
})();
