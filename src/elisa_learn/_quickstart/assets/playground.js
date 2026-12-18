"use strict";

const byId = (id) => document.getElementById(id);
const recordings = JSON.parse(byId("recordings").textContent);
const form = byId("experiment");
const runButton = byId("run");
const download = byId("download");
const chart = byId("chart");
const percent = new Intl.NumberFormat(undefined, {style: "percent", maximumFractionDigits: 1});
const context = chart.getContext("2d");
let result;

function labelInputs() {
  const delay = Number(form.elements.delay.value);
  byId("delay-value").value = delay;
  byId("episodes-value").value = form.elements.episodes.value;
  byId("wait-step").textContent = delay === 1 ? "Wait 1 step" : `Wait ${delay} steps`;
}

function replay(delay, episodes) {
  const report = recordings[delay];
  const crop = (curve) => curve.slice(0, episodes + 1);
  return {
    ...report,
    settings: {...report.settings, episodes},
    series: report.series.map(({trace_decay, mean_probability, probability_by_seed}) => ({
      trace_decay,
      mean_probability: crop(mean_probability),
      probability_by_seed: probability_by_seed.map(crop),
    })),
    source: "recorded-preview",
  };
}

function drawChart() {
  if (!result) return;
  const width = chart.clientWidth;
  const height = chart.clientHeight;
  if (!width || !height) return;
  const scale = window.devicePixelRatio || 1;
  chart.width = Math.round(width * scale);
  chart.height = Math.round(height * scale);
  context.setTransform(scale, 0, 0, scale, 0, 0);

  const left = 44;
  const top = 16;
  const bottom = height - 38;
  const right = width - 14;
  const count = result.settings.episodes;
  const x = (trial) => left + (trial / count) * (right - left);
  const y = (probability) => bottom - probability * (bottom - top);

  context.font = "12px system-ui";
  context.textAlign = "right";
  context.textBaseline = "middle";
  for (const fraction of [0, .25, .5, .75, 1]) {
    context.fillStyle = "#b2c2cc";
    context.fillText(percent.format(fraction), left - 7, y(fraction));
    context.strokeStyle = fraction === .5 ? "#64778a" : "#384754";
    context.setLineDash(fraction === .5 ? [3, 4] : []);
    context.beginPath();
    context.moveTo(left, y(fraction));
    context.lineTo(right, y(fraction));
    context.stroke();
  }
  context.setLineDash([]);
  context.textAlign = "center";
  for (const trial of new Set([0, Math.round(count / 2), count])) {
    context.fillText(trial, x(trial), bottom + 12);
  }
  context.fillText("Training trials", (left + right) / 2, height - 7);
  const [baseline, trace] = result.series;
  for (const [curve, color, dashed] of [[trace, "#b9f57f", false], [baseline, "#a2c4e5", true]]) {
    context.lineWidth = 2.5;
    context.lineJoin = "round";
    context.lineCap = "round";
    context.setLineDash(dashed ? [5, 5] : []);
    context.strokeStyle = color;
    context.beginPath();
    curve.mean_probability.forEach((probability, trial) => {
      if (trial === 0) context.moveTo(x(trial), y(probability));
      else context.lineTo(x(trial), y(probability));
    });
    context.stroke();
  }
}

function show(report) {
  result = report;
  const [baseline, trace] = report.series;
  const {delay, episodes} = report.settings;
  const last = (series) => percent.format(series.mean_probability[episodes]);
  byId("trace-score").textContent = last(trace);
  byId("zero-score").textContent = last(baseline);
  byId("trace-label").textContent = `(λ ${trace.trace_decay})`;
  byId("run-detail").textContent = `${episodes} trials per seed · ${delay} waits · seeds ${report.seeds[0]}–${report.seeds.at(-1)}`;
  chart.setAttribute("aria-label", `Chance of choosing the rewarding door over ${episodes} trials. Both start at 50%. With a trace ends at ${last(trace)}. Without a trace ends at ${last(baseline)}.`);
  byId("status").textContent = recordings ? "Showing recorded Elisa Learn runs." : "Training complete on this computer.";
  download.disabled = false;
  drawChart();
}

async function run() {
  runButton.disabled = true;
  byId("results").setAttribute("aria-busy", "true");
  byId("status").dataset.error = "false";
  byId("status").textContent = recordings ? "Opening recorded comparison…" : "Training both learners…";
  const settings = new URLSearchParams(new FormData(form));
  try {
    if (recordings) {
      show(replay(Number(settings.get("delay")), Number(settings.get("episodes"))));
      return;
    }
    const response = await fetch(`/run?${settings}`);
    const report = await response.json();
    if (!response.ok) throw new Error(report.error);
    show(report);
  } catch (error) {
    byId("status").textContent = error.message;
    byId("status").dataset.error = "true";
  } finally {
    runButton.disabled = false;
    byId("results").setAttribute("aria-busy", "false");
  }
}

form.addEventListener("input", labelInputs);
form.addEventListener("submit", (event) => {
  event.preventDefault();
  run();
  if (matchMedia("(max-width: 760px)").matches) byId("results").scrollIntoView({block: "start"});
});
download.addEventListener("click", () => {
  const url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], {type: "application/json"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "elisa-learn-delayed-reward.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
new ResizeObserver(drawChart).observe(chart);

byId("mode").textContent = recordings ? "Recorded experiment" : "Live experiment";
byId("mode-detail").textContent = recordings
  ? "Explore real runs recorded with Elisa Learn. The Python quickstart runs the experiment on your machine."
  : "Both learners start at 50%. They see the same task using the same five seeds.";
byId("advanced").hidden = Boolean(recordings);
if (recordings) runButton.firstChild.textContent = "Show comparison ";
labelInputs();
run();
