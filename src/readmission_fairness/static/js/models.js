/* Model Comparison page. Tables are rendered by the server; this file draws the
   stage C accuracy-vs-fairness chart (#page-data.comparison.validation, from
   mitigation_comparison_validation.csv) and wires the Validation / Test switch
   of the Final Model Results section. */
(function () {
  const { COLORS, fmt, pageData, chart, naBox, segmented } = window.FR;
  const d = pageData();

  // ------------------------------------------------ Validation / Test switch
  segmented("#resSplit", (split) => {
    document.querySelectorAll(".mc-split").forEach((el) => { el.hidden = el.dataset.split !== split; });
  });

  // ------------------------------------------------ Parameter Experiments: one method at a time
  const px = document.getElementById("pxMethod");
  if (px) {
    const show = () => document.querySelectorAll(".px-method").forEach((el) => { el.hidden = el.dataset.method !== px.value; });
    px.addEventListener("change", show);
    show();      // the browser may restore an earlier choice after a reload
  }

  // ------------------------------------------------ stage C trade-off chart
  if (!d || !document.getElementById("tradeoffChart")) return;
  const rows = (d.comparison || {}).validation || [];
  if (!rows.length) { naBox("tradeoffChart"); return; }
  const BASE = "#475569";
  const color = (r) => (r.final_model ? COLORS.final : r.approach === "baseline" ? BASE : COLORS.neutral);
  const short = (n) => n.replace("Group and Class ", "").replace("Fairlearn ", "").replace("Group Threshold Adjustment", "Group Threshold");
  const c0 = d.criteria || {};
  const lines = c0.min_accuracy == null ? [] : [
    { axis: "y", value: c0.min_accuracy, label: `Accuracy ≥ ${fmt.pct(c0.min_accuracy, 0)}`, color: COLORS.secondary || COLORS.final, align: "right", below: true },
    { axis: "x", value: c0.max_eo, label: `Gap ≤ ${fmt.num(c0.max_eo, 2)}`, color: COLORS.secondary || COLORS.final }];

  chart("tradeoffChart", {
    type: "scatter",
    data: { datasets: [{
      data: rows.map((r) => ({ x: r.metrics.worst_EO_stable, y: r.metrics.accuracy })),
      backgroundColor: rows.map(color), borderColor: "#fff", borderWidth: 2,
      pointRadius: rows.map((r) => (r.final_model ? 10 : 7)), pointHoverRadius: 11,
    }] },
    options: {
      layout: { padding: { top: 24, right: 12 } },
      scales: {
        x: { title: { display: true, text: "Worst-case Equalized Odds gap (lower = fairer)" }, beginAtZero: true, ticks: { callback: (v) => fmt.num(v, 2) } },
        y: { title: { display: true, text: "Accuracy" }, ticks: { callback: (v) => fmt.pct(v, 0) } },
      },
      plugins: {
        legend: { display: false },
        refLine: { lines },
        tooltip: { callbacks: {
          title: (c) => rows[c[0].dataIndex].name,
          label: (c) => [` Accuracy ${fmt.pct(c.raw.y)}`, ` Gap ${fmt.num(c.raw.x)}`, ` Recall ${fmt.pct(rows[c.dataIndex].metrics.recall_TPR)}`],
        } },
      },
    },
    plugins: [{
      id: "pointLabels",
      afterDatasetsDraw(ch) {
        const meta = ch.getDatasetMeta(0);
        const { ctx } = ch;
        ctx.save(); ctx.font = "600 11px Inter, system-ui"; ctx.fillStyle = COLORS.text;
        rows.forEach((r, i) => {
          if (!(r.final_model || r.approach === "baseline" || r.approach === "threshold_optimizer")) return;
          const p = meta.data[i];
          const text = r.final_model ? "Selected" : r.approach === "baseline" ? "No mitigation" : short(r.name);
          const right = p.x > ch.chartArea.right - 110;
          ctx.textAlign = right ? "right" : "left";
          const dy = r.final_model ? 20 : r.approach === "baseline" ? -10 : 4;
          ctx.fillText(text, p.x + (right ? -13 : 13), p.y + dy);
        });
        ctx.restore();
      },
    }],
  });
})();
