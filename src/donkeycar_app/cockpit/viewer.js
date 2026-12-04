import { resetTraces, sample } from "./traces.js";
const el = id => document.getElementById(id);
const model = el("model"), camera = el("camera");
const maxSteps = el("max-steps"), seedInput = el("seed-input");
const screen = el("screen"), share = el("share");
const windowFeed = el("window-feed"), video = el("window-share");
let localCapture, windowEvents, driveActive, filledRoadSeed;

function updateCameraLabel() {
  if (screen.classList.contains("shared")) return;
  el("feed-state").textContent = !driveActive && camera.hasAttribute("src") ? "车载相机 · 定格" : "车载相机";
  el("resolution").textContent = camera.hasAttribute("src") && camera.naturalWidth
    ? `${camera.naturalWidth} × ${camera.naturalHeight}` : "—";
}
camera.onload = updateCameraLabel;

const statusLabels = {
  Ready: "待命", Driving: "驾驶中", Stopped: "已停止",
  "Switching road": "正在换地图", "Road ready": "地图已切换",
  "Loading checkpoint": "载入模型中", "Connecting to DonkeySim on 9091": "正在连接模拟器"
};

async function connect() {
  const [models, view] = await Promise.all([
    fetch("/models").then(response => response.json()),
    fetch("/window-view").then(response => response.json())
  ]);
  localCapture = view.localCapture;
  share.disabled = false;
  for (const key of models) {
    const [run, weights] = key.replace("resnet50_single_frame_", "").split("/");
    const [family, ...stamp] = run.split("-");
    // Put the selectable recipe first so the narrow panel can show it.
    model.add(new Option(`${family} · ${weights} · ${stamp.join("-")}`, key));
  }
  const events = new EventSource("/live");
  events.onmessage = ({data}) => {
    const state = JSON.parse(data);
    const busy = state.active || state.switching_road;
    const canChangeRoad = typeof state.switching_road === "boolean";
    const canSetDriveOptions = Number.isInteger(state.max_steps);
    document.body.classList.toggle("driving", state.status === "Driving");
    if (state.status === "Loading checkpoint" || state.switching_road) resetTraces();
    if (state.status === "Driving") sample(state.metrics);
    if (state.image) camera.src = "data:image/png;base64," + state.image;
    if (state.image === null) {
      camera.removeAttribute("src");
    }
    driveActive = state.active;
    updateCameraLabel();
    if (state.active) model.value = state.model;
    model.disabled = busy || !models.length;
    let status = state.status === "Ready" && !models.length
      ? "未找到单帧模型权重" : (statusLabels[state.status] ?? state.status);
    if (!canSetDriveOptions && !state.active) status = "请重启驾驶舱服务以启用驾驶参数";
    if (el("status").textContent !== status) el("status").textContent = status;
    el("start").disabled = busy || !canSetDriveOptions || !models.length;
    el("stop").disabled = !state.active;
    el("change-road").disabled = busy || !canChangeRoad;
    maxSteps.disabled = seedInput.disabled = busy || !canSetDriveOptions;
    const readySeed = state.status === "Road ready" ? state.road_seed : null;
    if (readySeed != null && readySeed !== filledRoadSeed) seedInput.value = readySeed;
    filledRoadSeed = readySeed;
    const seed = state.road_seed == null ? "" : ` · 种子 ${state.road_seed}`;
    if (el("road-seed").textContent !== seed) el("road-seed").textContent = seed;
    for (const key of ["speed","cte","steering","inference_ms"]) {
      el(key).textContent = state.metrics?.[key]?.toFixed(2) ?? "—";
    }
    const steering = state.metrics?.steering;
    el("needle").hidden = !Number.isFinite(steering);
    if (Number.isFinite(steering)) el("needle").style.transform = `rotate(${steering * 48}deg)`;
  };
  events.onerror = () => {
    document.body.classList.remove("driving");
    el("status").textContent = "连接中断，正在重连…";
    el("start").disabled = el("stop").disabled = el("change-road").disabled = true;
    maxSteps.disabled = seedInput.disabled = true;
  };
}
for (const action of ["start","stop","change-road"]) {
  el(action).onclick = async () => {
    try {
      let body;
      if (action === "start") {
        if (!maxSteps.reportValidity() || !seedInput.reportValidity()) return;
        body = JSON.stringify({
          model: model.value,
          max_steps: maxSteps.value === "" ? undefined : maxSteps.valueAsNumber,
          road_seed: seedInput.value === "" ? null : seedInput.valueAsNumber
        });
      }
      const result = await fetch("/" + action, {method: "POST", body});
      if (!result.ok) {
        const page = new DOMParser().parseFromString(await result.text(), "text/html");
        const detail = [...page.querySelectorAll("p")].map(p => p.textContent.trim())
          .find(text => text.startsWith("Message: "));
        throw Error(detail ? detail.slice("Message: ".length).replace(/\.$/, "") : result.statusText);
      }
    } catch (error) { el("status").textContent = error.message; }
  };
}
function endWindowView() {
  windowEvents?.close();
  windowEvents = null;
  windowFeed.removeAttribute("src");
  video.srcObject?.getTracks().forEach(track => track.stop());
  video.srcObject = null;
  video.classList.remove("active");
  screen.classList.remove("shared");
  share.textContent = "模拟器窗口";
  updateCameraLabel();
}

function showWindowView(width, height) {
  if (!screen.classList.contains("shared")) {
    screen.classList.add("shared");
    el("feed-state").textContent = "模拟器窗口";
    el("view-status").textContent = "";
  }
  const size = `${width} × ${height}`;
  if (el("resolution").textContent !== size) el("resolution").textContent = size;
}
windowFeed.onload = () => {
  if (windowEvents) showWindowView(windowFeed.naturalWidth, windowFeed.naturalHeight);
};

share.onclick = async () => {
  el("view-status").textContent = "";
  if (windowEvents || video.srcObject) return endWindowView();
  if (localCapture) {
    const events = new EventSource("/window-stream");
    windowEvents = events;
    share.textContent = "返回车载相机";
    el("view-status").textContent = "正在连接模拟器窗口…";
    events.onmessage = ({data}) => {
      if (windowEvents === events) windowFeed.src = "data:image/jpeg;base64," + data;
    };
    const fail = message => {
      if (windowEvents !== events) return;
      endWindowView();
      el("view-status").textContent = message;
    };
    events.addEventListener("capture-error", ({data}) => fail(data));
    events.onerror = () => fail("模拟器窗口串流已断开，请重试。");
    return;
  }
  if (!navigator.mediaDevices?.getDisplayMedia) {
    el("view-status").textContent = "请在 Edge 或 Chrome 中打开驾驶舱，再选择 DonkeySim 窗口。";
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getDisplayMedia({
      video: {displaySurface:"window", frameRate:{ideal:30}}, audio:false
    });
    video.srcObject = stream;
    stream.getVideoTracks()[0].onended = endWindowView;
    await video.play();
    video.classList.add("active");
    showWindowView(video.videoWidth, video.videoHeight);
    share.textContent = "返回车载相机";
  } catch (error) {
    endWindowView();
    el("view-status").textContent = error.name === "NotAllowedError"
      ? "窗口共享已取消或被浏览器拦截，可在 Edge 或 Chrome 中重新选择 DonkeySim。"
      : error.message;
  }
};
el("full").onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await el("stage").requestFullscreen();
  } catch { el("view-status").textContent = "当前浏览器无法切换全屏。"; }
};
document.addEventListener("fullscreenchange", () => {
  el("full").textContent = document.fullscreenElement ? "退出全屏" : "全屏 ↗";
});
connect().catch(error => { el("status").textContent = error.message; });
