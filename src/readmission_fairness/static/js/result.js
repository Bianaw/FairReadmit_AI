/* Results page: animate the score indicators and draw the TreeSHAP chart. */
(function () {
  const { fmt, pageData, chart, naBox } = window.FR;
  const d = pageData();

  requestAnimationFrame(() => setTimeout(() => {
    const arc = document.getElementById("gaugeArc");
    if (arc) arc.style.strokeDashoffset = arc.dataset.target;
    const fill = document.getElementById("scaleFill");
    if (fill) fill.style.width = fill.dataset.width + "%";
  }, 80));

  const UP = "#C8553D", DOWN = "#3A7BD5";
  const factors = (d && d.factors) || [];
  if (!factors.length) return naBox("shapChart", "No explanation available");
  const max = Math.max(...factors.map((f) => Math.abs(f.contribution))) || 1;
  chart("shapChart", {
    type: "bar",
    data: {
      labels: factors.map((f) => f.label),
      datasets: [{
        label: "Contribution (log-odds)",
        data: factors.map((f) => f.contribution),
        backgroundColor: factors.map((f) => (f.contribution >= 0 ? UP : DOWN)),
        borderSkipped: false, borderRadius: 4, maxBarThickness: 22,
      }],
    },
    options: {
      indexAxis: "y",
      scales: {
        x: { suggestedMin: -max * 1.1, suggestedMax: max * 1.1,
             title: { display: true, text: "Contribution to the score (log-odds units)" },
             ticks: { callback: (v) => fmt.signed(v, 2) },
             grid: { color: (c) => (c.tick && c.tick.value === 0 ? "#94A3B8" : "#EDF2F5") } },
        y: { grid: { display: false }, ticks: { color: "#1E293B", font: { weight: "500" } } },
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            title: (c) => factors[c[0].dataIndex].label,
            label: (c) => {
              const f = factors[c.dataIndex];
              return [` Value: ${f.display}`, ` ${f.contribution >= 0 ? "Raises" : "Lowers"} the score by ${fmt.num(Math.abs(f.contribution))} log-odds`];
            },
          },
        },
      },
    },
  });
})();
