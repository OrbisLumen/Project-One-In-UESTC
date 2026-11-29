// The stacked, individually lit cathodes are adapted from TTigges/MMM-Nixie.
// See MMM-Nixie-LICENSE.txt. The clock and the standby test card run locally.
const clock = document.getElementById("lab-clock");
const tubes = [];
clock.replaceChildren();
for (let place = 0; place < 6; place++) {
  const tube = document.createElement("span");
  tube.className = "tube";
  tube.style.setProperty("--place", place);
  tube.setAttribute("aria-hidden", "true");
  for (let digit = 0; digit < 10; digit++) {
    const cathode = document.createElement("span");
    cathode.className = "cathode";
    cathode.textContent = digit;
    tube.append(cathode);
  }
  if (place === 2 || place === 4) {
    const separator = document.createElement("span");
    separator.className = "clock-separator";
    separator.setAttribute("aria-hidden", "true");
    separator.textContent = ":";
    clock.append(separator);
  }
  clock.append(tube);
  tubes.push(tube);
}

function setClock() {
  const now = new Date();
  const parts = [now.getHours(), now.getMinutes(), now.getSeconds()]
    .map(value => String(value).padStart(2, "0"));
  clock.dateTime = parts.join(":");
  clock.setAttribute("aria-label", "本地时间 " + clock.dateTime);
  const digits = parts.join("");
  tubes.forEach((tube, place) => {
    const next = tube.children[Number(digits[place])];
    if (!next.classList.contains("lit")) {
      tube.querySelector(".lit")?.classList.remove("lit");
      next.classList.add("lit");
    }
  });
}

setClock();
setInterval(setClock, 1000);

// A fixed X/Z projection of the Lorenz attractor, drawn once as a CRT test card.
const card = document.getElementById("test-card");
const pen = card.getContext("2d");
let x = 0.1, y = 1, z = 20;
const dt = 0.008;
pen.lineWidth = 1.25;
pen.strokeStyle = "rgba(135, 222, 197, .48)";
pen.beginPath();
for (let step = 0; step < 2600; step++) {
  const dx = 10 * (y - x);
  const dy = x * (28 - z) - y;
  const dz = x * y - (8 / 3) * z;
  x += dx * dt;
  y += dy * dt;
  z += dz * dt;
  const px = card.width / 2 + x * 15;
  const py = card.height / 2 - (z - 27) * 7.2 + x * 1.3;
  if (step === 2450) {
    pen.stroke();
    pen.beginPath();
    pen.strokeStyle = "#f3ad6d";
    pen.lineWidth = 2;
    pen.moveTo(px, py);
  }
  pen.lineTo(px, py);
}
pen.stroke();

// The pivot sits below the dial window, like a moving-coil panel meter.
const dial = document.getElementById("dial-scale");
const scale = dial.getContext("2d");
scale.translate(dial.width / 2, dial.height * 1.5);
const radius = dial.height * 1.3;
scale.font = "19px Consolas, monospace";
scale.textAlign = "center";
scale.textBaseline = "middle";
for (let tick = -20; tick <= 20; tick++) {
  const value = tick / 20;
  const angle = value * 48 * Math.PI / 180;
  const major = tick % 5 === 0;
  const inner = radius - (major ? 19 : 9);
  const dx = Math.sin(angle), dy = -Math.cos(angle);
  scale.strokeStyle = Math.abs(value) >= .85 ? "#9c4830" : "#4b4b3d";
  scale.lineWidth = major ? 3 : 1.5;
  scale.beginPath();
  scale.moveTo(inner * dx, inner * dy);
  scale.lineTo(radius * dx, radius * dy);
  scale.stroke();
  if (tick % 10 === 0) {
    scale.fillStyle = "#403e33";
    scale.fillText(value > 0 ? "+" + value : String(value), (radius + 21) * dx, (radius + 21) * dy);
  }
}
scale.strokeStyle = "#67624c";
scale.beginPath();
scale.arc(0, 0, radius - 19, -138 * Math.PI / 180, -42 * Math.PI / 180);
scale.stroke();
