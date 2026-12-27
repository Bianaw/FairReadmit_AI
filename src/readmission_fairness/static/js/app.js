/* FairReadmit AI — shared front-end helpers (no data lives here). */
(function () {
  "use strict";

  // Series colours. Validated with the dataviz palette checker (light surface):
  // lightness band, chroma floor, CVD separation and contrast all pass.
  const COLORS = {
    baseline: "#8E8BD8",
    final: "#00949A",
    primary: "#153D4A",
    secondary: "#237F83",
    neutral: "#B8C4CE",
    grid: "#EDF2F5",
    text: "#1E293B",
    text2: "#64748B",
    danger: "#DC2626",
    warning: "#D97706",
    success: "#16A34A",
    categorical: ["#00979C", "#C8742A", "#6C6FD4", "#C9507C", "#5E9E3A", "#9A6FB0"],
  };

  const fmt = {
    pct(v, d = 1) { return v == null || Number.isNaN(v) ? "n/a" : (v * 100).toFixed(d) + "%"; },
    num(v, d = 3) { return v == null || Number.isNaN(v) ? "n/a" : Number(v).toFixed(d); },
    int(v) { return v == null ? "n/a" : Math.round(v).toLocaleString("en-US"); },
    signed(v, d = 3) { return v == null ? "n/a" : (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(d); },
    // difference of two rates in percentage points
    pp(v, d = 1) { return v == null || Number.isNaN(v) ? "n/a" : (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v * 100).toFixed(d) + " pp"; },
  };

  // Group name for the screen: the "30-60" key holds ages 30 to 59.
  const group = (g) => (g === "30-60" ? "30–59" : g);
  // Two different values that look identical after rounding.
  const nearlySame = (a, b, d = 3) => a != null && b != null && a !== b && fmt.num(a, d) === fmt.num(b, d);

  function pageData(id = "page-data") {
    const el = document.getElementById(id);
    return el ? JSON.parse(el.textContent) : null;
  }

  function icons() { if (window.lucide) window.lucide.createIcons(); }

  // ------------------------------------------------------------ Chart.js defaults
  if (window.Chart) {
    const C = window.Chart;
    C.defaults.font.family = '"Inter", system-ui, -apple-system, "Segoe UI", sans-serif';
    C.defaults.font.size = 12;
    C.defaults.color = COLORS.text2;
    C.defaults.borderColor = COLORS.grid;
    C.defaults.maintainAspectRatio = false;
    C.defaults.animation.duration = 700;
    C.defaults.plugins.legend.labels.usePointStyle = true;
    C.defaults.plugins.legend.labels.pointStyle = "rectRounded";
    C.defaults.plugins.legend.labels.boxWidth = 10;
    C.defaults.plugins.legend.labels.boxHeight = 10;
    C.defaults.plugins.legend.labels.padding = 16;
    C.defaults.plugins.legend.labels.color = COLORS.text;
    C.defaults.plugins.legend.position = "top";
    C.defaults.plugins.legend.align = "end";
    Object.assign(C.defaults.plugins.tooltip, {
      backgroundColor: "#0F2F39", titleColor: "#fff", bodyColor: "#E2EEF0", padding: 10,
      cornerRadius: 8, boxPadding: 4, usePointStyle: true, titleFont: { weight: "600" },
    });
    C.defaults.elements.bar.borderRadius = 4;
    C.defaults.elements.bar.borderSkipped = "start";
    C.defaults.datasets.bar.maxBarThickness = 38;
    C.defaults.datasets.bar.categoryPercentage = 0.72;
    C.defaults.datasets.bar.barPercentage = 0.9;
    C.defaults.scale.grid.drawTicks = false;
    C.defaults.scale.border = { display: false };
    C.defaults.scale.ticks.padding = 8;
  }

  /** Horizontal / vertical dashed reference line (e.g. a criterion). */
  const refLine = {
    id: "refLine",
    afterDatasetsDraw(chart, _args, opts) {
      if (!opts || !opts.lines) return;
      const { ctx, chartArea: a } = chart;
      opts.lines.forEach((l) => {
        const scale = chart.scales[l.axis || "y"];
        if (!scale) return;
        const p = scale.getPixelForValue(l.value);
        ctx.save();
        ctx.strokeStyle = l.color || COLORS.primary;
        ctx.setLineDash([5, 4]);
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        if ((l.axis || "y") === "y") { ctx.moveTo(a.left, p); ctx.lineTo(a.right, p); }
        else { ctx.moveTo(p, a.top); ctx.lineTo(p, a.bottom); }
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = l.color || COLORS.primary;
        ctx.font = '600 11px Inter, system-ui, sans-serif';
        if ((l.axis || "y") === "y") {
          const left = l.align === "left";
          ctx.textAlign = left ? "left" : "right";
          ctx.fillText(l.label, left ? a.left + 6 : a.right - 4, l.below ? p + 15 : p - 6);
        } else {
          // above the plot area, centred on the line, kept inside the canvas
          const w = ctx.measureText(l.label).width;
          const x = Math.min(Math.max(p, a.left + w / 2), chart.width - w / 2 - 2);
          ctx.textAlign = "center"; ctx.fillText(l.label, x, a.top - 8);
        }
        ctx.restore();
      });
    },
  };
  if (window.Chart) window.Chart.register(refLine);

  const charts = {};
  /** Create or replace a chart on a canvas id. */
  function chart(id, config) {
    const el = document.getElementById(id);
    if (!el || !window.Chart) return null;
    if (charts[id]) charts[id].destroy();
    charts[id] = new window.Chart(el, config);
    return charts[id];
  }

  /** Wire a segmented control: buttons with data-value; calls onChange(value). */
  function segmented(root, onChange) {
    const el = typeof root === "string" ? document.querySelector(root) : root;
    if (!el) return;
    el.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-value]");
      if (!b) return;
      el.querySelectorAll("button").forEach((x) => { x.classList.toggle("on", x === b); x.setAttribute("aria-pressed", x === b); });
      onChange(b.dataset.value);
    });
    const on = el.querySelector("button.on") || el.querySelector("button");
    if (on) on.setAttribute("aria-pressed", "true");
  }

  function naBox(canvasId, text = "Not available in the output files") {
    const el = document.getElementById(canvasId);
    if (!el) return;
    const box = document.createElement("div");
    box.className = "na-box";
    box.textContent = text;
    el.replaceWith(box);
  }

  // ------------------------------------------------------------ navigation
  document.addEventListener("click", (e) => {
    if (e.target.closest("[data-open-nav]")) document.body.classList.add("nav-open");
    if (e.target.closest("[data-close-nav]")) document.body.classList.remove("nav-open");
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") document.body.classList.remove("nav-open"); });
  document.addEventListener("DOMContentLoaded", icons);

  window.FR = { COLORS, fmt, group, nearlySame, pageData, chart, segmented, naBox, icons };
})();
