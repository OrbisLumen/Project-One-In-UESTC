const traces = [
  {canvas: document.getElementById("steer-plot"), key: "steering", color: "#89e1cb"},
  {canvas: document.getElementById("cte-plot"), key: "cte", color: "#ffad66"}
];
let samples = [];
const span = 20000;

export function resetTraces() {
  samples = [];
  render();
}

export function sample(metrics) {
  const time = performance.now();
  if (!Number.isFinite(metrics?.steering) || !Number.isFinite(metrics?.cte)) return;
  if (samples.length && time - samples.at(-1).time < 100) return;
  samples.push({time, steering: metrics.steering, cte: metrics.cte});
  while (samples.length && samples[0].time < time - span) samples.shift();
  render();
}

function render() {
  for (const {canvas, key, color} of traces) {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) continue;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    const left = 36, right = width - 6, top = 8, bottom = height - 20;
    const limit = key === "steering" ? 1 : Math.max(1, ...samples.map(s => Math.ceil(Math.abs(s.cte))));
    ctx.fillStyle = "#101a16";
    ctx.fillRect(left, top, right-left, bottom-top);
    ctx.font = "11px Consolas, monospace";
    ctx.fillStyle = "#b0bfbb";
    for (let i = 0; i <= 4; i++) {
      const x = left + i * (right-left)/4, y = top + i*(bottom-top)/4;
      ctx.strokeStyle = "#32443b";
      ctx.beginPath();
      ctx.moveTo(x, top); ctx.lineTo(x, bottom);
      ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.stroke();
      if (i % 2 === 0) ctx.fillText(String(limit*(1-i/2)), 4, y+4);
    }
    const zero = (top + bottom) / 2;
    ctx.strokeStyle = "#5c6d5c";
    ctx.beginPath();
    ctx.moveTo(left, zero); ctx.lineTo(right, zero);
    for (let tick = 0; tick <= 40; tick++) {
      const x = left + tick * (right-left) / 40;
      ctx.moveTo(x, zero - 2); ctx.lineTo(x, zero + 2);
    }
    ctx.stroke();
    ctx.fillText("−20 s", left, height-4);
    ctx.fillText("0 s", right-20, height-4);
    if (!samples.length) {
      ctx.fillText("等待遥测", left+12, top+17);
      continue;
    }
    const end = samples.at(-1).time;
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    let previous;
    for (const point of samples) {
      const x = right - (end-point.time)/span*(right-left);
      const y = top + (1-point[key]/limit)*(bottom-top)/2;
      if (!previous || point.time-previous.time > 1000) ctx.moveTo(x,y);
      else ctx.lineTo(x,y);
      previous = point;
    }
    ctx.stroke();
    const latestY = top + (1 - samples.at(-1)[key] / limit) * (bottom-top) / 2;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(right, latestY, 2.5, 0, 2 * Math.PI);
    ctx.fill();
  }
}

const resize = new ResizeObserver(render);
for (const {canvas} of traces) resize.observe(canvas);
