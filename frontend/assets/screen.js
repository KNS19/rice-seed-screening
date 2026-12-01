const button = document.querySelector("#screen");
const statusText = document.querySelector("#status");
const preview = document.querySelector("#preview");
const photo = document.querySelector("#photo-preview");
const markers = document.querySelector("#markers");
const results = document.querySelector("#results");
const empty = document.querySelector("#empty");
const filter = document.querySelector("#grain-filter");
let scanMode = "single";
const placeholder = document.querySelector("#placeholder");
const video = document.querySelector("#video-preview");
const videoStage = document.querySelector("#video-stage");
const liveMarkers = document.querySelector("#live-markers");
const liveBadge = document.querySelector("#live-badge");
const liveToggle = document.querySelector("#toggle-live");
const frameButton = document.querySelector("#capture-frame");
const closeCamera = document.querySelector("#close-camera");
const recordCamera = document.querySelector("#record-camera");
const cameraButton = document.querySelector("#open-camera");
const cameraLabel = cameraButton.querySelector("span");
function setControlLabel(button, label) {
  button.querySelector(".control-label").textContent = label;
  button.title = label;
}
const labels = {
  rd6: "กข6", kdml105: "หอมมะลิ 105", good: "สภาพดี",
  bad: "พบลักษณะผิดปกติ", uncertain: "ไม่แน่ใจ"
};
let selected;
let pageUrl;
let videoUrl;
let stream;
let recorder;
let sequence = 0;
let liveSession;
const liveInterval = 600;

function stopLive() {
  if (liveSession) {
    clearTimeout(liveSession.timer);
    liveSession.controller.abort();
    liveSession = undefined;
    results.hidden = true;
    empty.hidden = false;
  }
  liveMarkers.replaceChildren();
  liveBadge.hidden = true;
  liveToggle.setAttribute("aria-pressed", "false");
  setControlLabel(liveToggle, "วิเคราะห์สด");
}

function releaseVideo() {
  stopLive();
  const active = recorder;
  recorder = undefined;
  if (active?.state === "recording") active.stop();
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = undefined;
  video.pause();
  video.srcObject = null;
  video.removeAttribute("src");
  video.load();
  if (videoUrl) URL.revokeObjectURL(videoUrl);
  videoUrl = undefined;
  videoStage.hidden = true;
  videoStage.closest(".source").classList.remove("media-open");
  videoStage.closest(".source").classList.remove("camera-open");
  cameraLabel.textContent = "เปิดกล้อง";
  cameraButton.disabled = false;
  frameButton.hidden = true;
  frameButton.disabled = true;
  closeCamera.hidden = true;
  recordCamera.hidden = true;
  liveToggle.hidden = true;
}

function clearPhoto() {
  selected = undefined;
  button.disabled = true;
  statusText.textContent = "";
  results.hidden = true;
  empty.hidden = false;
  preview.hidden = true;
  markers.replaceChildren();
  placeholder.hidden = false;
  if (pageUrl) URL.revokeObjectURL(pageUrl);
  pageUrl = undefined;
}

async function encodeFrame(source, width, height) {
  if (!width || !height) throw new Error("frame");
  const scale = Math.min(1, 1200 / Math.max(width, height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  const context = canvas.getContext("2d");
  context.fillStyle = "white";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(source, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", .88));
  if (!blob) throw new Error("encode");
  return blob;
}

function showFrame(blob) {
  selected = blob;
  pageUrl = URL.createObjectURL(blob);
  photo.src = pageUrl;
  preview.hidden = false;
  placeholder.hidden = true;
  button.disabled = false;
}

for (const input of document.querySelectorAll("#file, #camera")) {
  input.addEventListener("change", async () => {
    const file = input.files[0];
    input.value = "";
    if (!file) return;
    const current = ++sequence;
    releaseVideo();
    clearPhoto();
    try {
      const bitmap = await createImageBitmap(file);
      try {
        const compressed = await encodeFrame(bitmap, bitmap.width, bitmap.height);
        if (sequence === current) showFrame(compressed);
      } finally {
        bitmap.close();
      }
    } catch {
      if (sequence === current) statusText.textContent = "เปิดภาพไม่ได้ ลองเลือกไฟล์ JPEG หรือ PNG";
    }
  });
}

function showVideo() {
  placeholder.hidden = true;
  videoStage.hidden = false;
  videoStage.closest(".source").classList.add("media-open");
  frameButton.hidden = false;
  closeCamera.hidden = false;
}

function openClip(blob) {
  releaseVideo();
  clearPhoto();
  video.controls = true;
  videoUrl = URL.createObjectURL(blob);
  video.src = videoUrl;
  setControlLabel(closeCamera, "ปิดวิดีโอ");
  showVideo();
  statusText.textContent = "เลื่อนไปยังช่วงที่เห็นเมล็ดชัด แล้วเลือกเฟรม";
}

for (const input of document.querySelectorAll("#video-file, #record-video")) {
  input.addEventListener("change", () => {
    const file = input.files[0];
    input.value = "";
    if (!file) return;
    ++sequence;
    openClip(file);
  });
}

video.addEventListener("loadeddata", () => {
  if (!videoStage.hidden) frameButton.disabled = false;
});
video.addEventListener("seeking", () => { frameButton.disabled = true; });
video.addEventListener("seeked", () => { if (!videoStage.hidden) frameButton.disabled = false; });
video.addEventListener("error", () => {
  if (videoStage.hidden) return;
  releaseVideo();
  placeholder.hidden = false;
  statusText.textContent = "เปิดวิดีโอไม่ได้ ลองไฟล์ MP4 หรือ WebM ที่เบราว์เซอร์รองรับ";
});

cameraButton.addEventListener("click", async () => {
  if (stream) {
    frameButton.click();
    return;
  }
  const current = ++sequence;
  releaseVideo();
  clearPhoto();
  statusText.textContent = "กำลังขออนุญาตใช้กล้อง";
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      statusText.textContent = "เปิดกล้องผ่านหน้า HTTPS หรือใช้ปุ่มถ่ายภาพ";
      return;
    }
    const camera = await navigator.mediaDevices.getUserMedia({
      video: {facingMode: {ideal: "environment"}}, audio: false
    });
    if (sequence !== current) {
      camera.getTracks().forEach(track => track.stop());
      return;
    }
    stream = camera;
    video.controls = false;
    video.srcObject = camera;
    videoStage.closest(".source").classList.add("camera-open");
    cameraLabel.textContent = "ถ่ายเฟรม";
    setControlLabel(closeCamera, "ปิดกล้อง");
    showVideo();
    await video.play();
    if (sequence === current) {
      recordCamera.hidden = typeof MediaRecorder === "undefined";
      recordCamera.disabled = false;
      setControlLabel(recordCamera, "บันทึกคลิป");
      liveToggle.hidden = false;
      startLive();
    }
  } catch {
    if (sequence !== current) return;
    releaseVideo();
    placeholder.hidden = false;
    statusText.textContent = "เปิดกล้องไม่ได้ ตรวจสิทธิ์กล้องหรือเลือกอัปโหลดรูป";
  }
});

recordCamera.addEventListener("click", () => {
  if (!stream) return;
  if (recorder?.state === "recording") {
    recordCamera.disabled = true;
    recorder.stop();
    return;
  }
  try {
    const active = new MediaRecorder(stream);
    const chunks = [];
    active.addEventListener("dataavailable", event => {
      if (event.data.size) chunks.push(event.data);
    });
    active.addEventListener("stop", () => {
      if (recorder !== active) return;
      const blob = new Blob(chunks, {type: active.mimeType});
      if (blob.size) openClip(blob);
      else {
        recordCamera.disabled = false;
        setControlLabel(recordCamera, "บันทึกคลิป");
        frameButton.disabled = false;
        cameraButton.disabled = false;
        liveToggle.hidden = false;
        statusText.textContent = "คลิปสั้นเกินไป ลองบันทึกอีกครั้ง";
      }
    });
    active.start();
    recorder = active;
    cameraButton.disabled = true;
    stopLive();
    liveToggle.hidden = true;
    frameButton.disabled = true;
    setControlLabel(recordCamera, "หยุดบันทึก");
    statusText.textContent = "กำลังบันทึกวิดีโอ";
  } catch {
    statusText.textContent = "บันทึกในหน้านี้ไม่ได้ ลองใช้ปุ่มถ่ายวิดีโอ";
  }
});

closeCamera.addEventListener("click", () => {
  ++sequence;
  releaseVideo();
  clearPhoto();
});

frameButton.addEventListener("click", async () => {
  if (video.readyState < 2 || video.seeking || recorder?.state === "recording") return;
  const current = ++sequence;
  frameButton.disabled = true;
  stopLive();
  video.pause();
  try {
    const blob = await encodeFrame(video, video.videoWidth, video.videoHeight);
    if (sequence !== current) return;
    if (stream) releaseVideo();
    else frameButton.disabled = false;
    clearPhoto();
    showFrame(blob);
    statusText.textContent = "เลือกเฟรมแล้ว กดวิเคราะห์ภาพเพื่อดูผล";
  } catch {
    if (sequence !== current) return;
    frameButton.disabled = false;
    if (stream) video.play().catch(() => {});
    statusText.textContent = "เลือกเฟรมไม่ได้ ลองเลื่อนตำแหน่งแล้วเลือกใหม่";
  }
});
window.addEventListener("pagehide", releaseVideo);

async function requestScreen(blob, signal) {
  const form = new FormData();
  form.append("photo", blob, "paddy.jpg");
  form.append("mode", scanMode);
  const response = await fetch("/api/screen", {method: "POST", body: form, signal});
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error);
  return payload.grains;
}

function startLive() {
  if (!stream || liveSession) return;
  const session = {controller: new AbortController(), timer: undefined};
  liveSession = session;
  liveBadge.hidden = false;
  liveToggle.setAttribute("aria-pressed", "true");
  setControlLabel(liveToggle, "พักวิเคราะห์");
  statusText.textContent = "กำลังวิเคราะห์จากกล้อง";

  const tick = async () => {
    if (liveSession !== session) return;
    const started = performance.now();
    if (!document.hidden && video.readyState >= 2 && !video.paused) {
      const timeout = setTimeout(() => {
        if (liveSession !== session) return;
        stopLive();
        statusText.textContent = "การวิเคราะห์ใช้เวลานาน ลองเปิดวิเคราะห์สดอีกครั้ง";
      }, 8000);
      try {
        const frame = await encodeFrame(video, video.videoWidth, video.videoHeight);
        if (liveSession !== session) return;
        const grains = await requestScreen(frame, session.controller.signal);
        if (liveSession !== session) return;
        displayResults(grains, true);
        statusText.textContent = "";
      } catch (error) {
        if (liveSession !== session) return;
        stopLive();
        statusText.textContent = error.message || "วิเคราะห์สดไม่ได้ ลองอีกครั้ง";
        return;
      } finally {
        clearTimeout(timeout);
      }
    }
    if (liveSession === session) {
      const delay = Math.max(0, liveInterval - (performance.now() - started));
      session.timer = setTimeout(tick, delay);
    }
  };
  tick();
}

liveToggle.addEventListener("click", () => {
  if (liveSession) {
    stopLive();
    statusText.textContent = "พักการวิเคราะห์สดแล้ว";
  } else {
    startLive();
  }
});

for (const option of document.querySelectorAll("[data-scan-mode]")) {
  option.addEventListener("click", () => {
    if (option.dataset.scanMode === scanMode) return;
    const wasLive = Boolean(liveSession);
    stopLive();
    if (selected) {
      ++sequence;
      button.disabled = false;
    }
    scanMode = option.dataset.scanMode;
    for (const mode of document.querySelectorAll("[data-scan-mode]")) {
      mode.setAttribute("aria-pressed", String(mode === option));
    }
    document.querySelector("#capture-tip").textContent = scanMode === "batch"
      ? "วางเมล็ดให้แยกกันบนพื้นขาว แล้วถ่ายให้เห็นทุกเมล็ด"
      : "วางเมล็ดบนพื้นเรียบ แล้วถ่ายจากด้านบน";
    document.querySelector(".sample").hidden = scanMode === "batch";
    document.querySelector(".batch-example").hidden = scanMode !== "batch";
    filter.value = "all";
    markers.replaceChildren();
    results.hidden = true;
    empty.hidden = false;
    statusText.textContent = selected ? "กดวิเคราะห์ภาพอีกครั้งเพื่อดูผลโหมดนี้" : "";
    if (wasLive) startLive();
  });
}

function filterGrains() {
  const mode = filter.value;
  for (const row of document.querySelectorAll("#rows tr")) {
    row.hidden = mode !== "all" && row.dataset.condition !== mode &&
      !(mode === "uncertain" && row.dataset.variety === "uncertain");
    if (row.hidden && row.classList.contains("active")) {
      row.querySelector(".grain-number").click();
    }
  }
}
filter.addEventListener("change", filterGrains);

function displayResults(grains, live = false) {
  const rows = document.querySelector("#rows");
  const overlay = live ? liveMarkers : markers;
  overlay.classList.toggle("dense", grains.length > 5);
  rows.replaceChildren();
  overlay.replaceChildren();
  const totals = {rd6: 0, kdml105: 0, uncertain: 0};
  grains.forEach((grain, i) => {
    totals[grain.variety]++;
    const row = rows.insertRow();
    row.dataset.condition = grain.quality;
    row.dataset.variety = grain.variety;
    const number = document.createElement("button");
    number.type = "button";
    number.className = "grain-number";
    number.textContent = i + 1;
    number.setAttribute("aria-label", `เน้นกรอบเมล็ดที่ ${i+1}`);
    number.setAttribute("aria-pressed", "false");
    const numberCell = row.insertCell();
    if (live) numberCell.textContent = i + 1;
    else numberCell.append(number);
    row.insertCell().textContent = labels[grain.variety];
    const condition = document.createElement("span");
    condition.className = `condition ${grain.quality}`;
    condition.textContent = labels[grain.quality];
    row.insertCell().append(condition);

    const mark = document.createElement("div");
    mark.className = "mark";
    if (grain.variety === "uncertain") mark.classList.add("unknown");
    if (grain.box[0] > .54) mark.classList.add("align-right");
    if (grain.box[1] < .09) mark.classList.add("label-inside");
    const [left, top, width, height] = grain.box.map(value => `${value * 100}%`);
    Object.assign(mark.style, {left, top, width, height});
    const badge = document.createElement("span");
    badge.textContent = i+1;
    const label = document.createElement("span");
    label.className = "mark-variety";
    label.textContent = ` · ${labels[grain.variety]}`;
    badge.append(label);
    mark.append(badge);
    overlay.append(mark);
    number.addEventListener("click", () => {
      const wasSelected = number.getAttribute("aria-pressed") === "true";
      rows.querySelector("[aria-pressed='true']")?.setAttribute("aria-pressed", "false");
      rows.querySelector(".active")?.classList.remove("active");
      markers.querySelector(".active")?.classList.remove("active");
      if (!wasSelected) {
        number.setAttribute("aria-pressed", "true");
        row.classList.add("active");
        mark.classList.add("active");
      }
    });
  });
  const count = document.createElement("strong");
  count.textContent = grains.length;
  document.querySelector("#count").replaceChildren("ตรวจพบ ", count, " เมล็ด");
  for (const [label, total] of Object.entries(totals)) {
    document.querySelector(`#total-${label}`).textContent = total;
  }
  document.querySelector("#grain-detail").hidden = grains.length === 0;
  document.querySelector("#row-hint").hidden = live;
  document.querySelector("#result-mode").hidden = scanMode !== "batch";
  filter.closest("label").hidden = scanMode !== "batch";
  filterGrains();
  document.querySelector("#variety-counts").hidden = grains.length === 0;
  results.hidden = false;
  empty.hidden = true;
}

button.addEventListener("click", async () => {
  if (!selected) return;
  const current = ++sequence;
  button.disabled = true;
  statusText.textContent = "กำลังวิเคราะห์ภาพ";
  try {
    const grains = await requestScreen(selected);
    if (sequence !== current) return;
    displayResults(grains);
    statusText.textContent = grains.length ? "วิเคราะห์เสร็จแล้ว" :
      "ยังไม่พบเมล็ด ลองถ่ายใหม่บนพื้นขาวและเพิ่มแสง";
  } catch (error) {
    if (sequence === current) statusText.textContent = error.message || "วิเคราะห์ไม่ได้ ลองอีกครั้ง";
  } finally {
    if (sequence === current) button.disabled = false;
  }
});
