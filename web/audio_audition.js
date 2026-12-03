import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const MIN_LOOP_SPAN = 0.1;

function ensureStyles() {
  if (document.getElementById("h3-audition-styles")) return;
  const style = document.createElement("style");
  style.id = "h3-audition-styles";
  style.textContent = `
    .h3-aud-root {
      display: flex;
      flex-direction: column;
      gap: 6px;
      padding: 6px;
      box-sizing: border-box;
      width: 100%;
      height: 100%;
      min-height: 0;
      overflow: hidden;
      background: #14161b;
      border: 1px solid #2a2f3a;
      border-radius: 6px;
      color: #e4e7ee;
      font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
      font-size: 11px;
      user-select: none;
    }
    .h3-aud-video-wrap {
      position: relative;
      flex: 1 1 0;
      width: 100%;
      min-height: 90px;
      background: #0b0d11;
      border-radius: 4px;
      overflow: hidden;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .h3-aud-video {
      width: 100%;
      height: 100%;
      display: block;
      object-fit: contain;
      pointer-events: none;
    }
    .h3-aud-placeholder {
      padding: 28px 10px;
      color: #7d8597;
      text-align: center;
      font-size: 11px;
    }
    .h3-aud-badge {
      position: absolute;
      top: 6px;
      padding: 2px 6px;
      border-radius: 4px;
      background: rgba(12, 14, 18, 0.78);
      border: 1px solid rgba(255, 255, 255, 0.1);
      color: #e4e7ee;
      font-size: 10px;
      font-variant-numeric: tabular-nums;
      pointer-events: none;
    }
    .h3-aud-badge-left { left: 6px; }
    .h3-aud-badge-right { right: 6px; }
    .h3-aud-track {
      position: relative;
      flex: 0 0 auto;
      height: 22px;
      background: #1d212b;
      border: 1px solid #2e3443;
      border-radius: 4px;
      cursor: pointer;
      touch-action: none;
    }
    .h3-aud-loop-fill {
      position: absolute;
      top: 2px;
      bottom: 2px;
      background: rgba(77, 159, 255, 0.25);
      border-top: 1px solid rgba(77, 159, 255, 0.7);
      border-bottom: 1px solid rgba(77, 159, 255, 0.7);
      pointer-events: none;
    }
    .h3-aud-playhead {
      position: absolute;
      top: 0;
      bottom: 0;
      width: 2px;
      background: #f5f7ff;
      box-shadow: 0 0 4px rgba(255, 255, 255, 0.7);
      transform: translateX(-1px);
      pointer-events: none;
    }
    .h3-aud-handle {
      position: absolute;
      top: -1px;
      bottom: -1px;
      width: 10px;
      margin-left: -5px;
      background: #4d9fff;
      border: 1px solid #d4e8ff;
      border-radius: 3px;
      cursor: ew-resize;
      display: flex;
      align-items: center;
      justify-content: center;
      color: #091320;
      font-weight: 700;
      font-size: 9px;
      z-index: 2;
    }
    .h3-aud-handle:hover {
      background: #77b7ff;
    }
    .h3-aud-controls {
      display: flex;
      flex: 0 0 auto;
      flex-wrap: wrap;
      align-items: center;
      gap: 4px;
    }
    .h3-aud-btn {
      background: #232834;
      border: 1px solid #353c4d;
      color: #e4e7ee;
      border-radius: 4px;
      padding: 3px 7px;
      font-size: 11px;
      cursor: pointer;
      line-height: 1.2;
    }
    .h3-aud-btn:hover {
      background: #2d3444;
      border-color: #4a546b;
    }
    .h3-aud-btn.active {
      background: #255899;
      border-color: #4d9fff;
      color: #ffffff;
    }
    .h3-aud-range-text {
      margin-left: auto;
      color: #9ba5b8;
      font-size: 10px;
      font-variant-numeric: tabular-nums;
    }
    .h3-aud-takes {
      display: flex;
      flex: 0 0 auto;
      flex-wrap: wrap;
      gap: 4px;
      align-items: center;
    }
    .h3-aud-takes-label {
      color: #9ba5b8;
      font-size: 10px;
      margin-right: 2px;
    }
    .h3-aud-take-pill {
      min-width: 26px;
      height: 22px;
      padding: 0 6px;
      border-radius: 4px;
      border: 1px solid #353c4d;
      background: #1d212b;
      color: #cfd6e6;
      font-size: 11px;
      font-variant-numeric: tabular-nums;
      cursor: pointer;
      text-align: center;
      line-height: 20px;
    }
    .h3-aud-take-pill:hover {
      background: #2a3040;
      border-color: #556079;
    }
    .h3-aud-take-pill.selected {
      background: #2f7df6;
      border-color: #82b5ff;
      color: #ffffff;
      font-weight: 600;
    }
    .h3-aud-take-pill.loading {
      opacity: 0.65;
    }
  `;
  document.head.appendChild(style);
}

function viewUrl(entry) {
  const params = new URLSearchParams({
    filename: entry.filename,
    subfolder: entry.subfolder || "",
    type: entry.type || "temp",
  });
  return api.apiURL(`/view?${params.toString()}`);
}

function formatSec(t) {
  return `${Math.max(0, t).toFixed(2)}s`;
}

function stopCanvasPointer(el) {
  for (const ev of ["pointerdown", "mousedown", "wheel"]) {
    el.addEventListener(ev, (e) => e.stopPropagation());
  }
}

function createAuditionController(node) {
  ensureStyles();

  const root = document.createElement("div");
  root.className = "h3-aud-root";
  stopCanvasPointer(root);

  const videoWrap = document.createElement("div");
  videoWrap.className = "h3-aud-video-wrap";
  videoWrap.title = "Click to play / pause";

  const video = document.createElement("video");
  video.className = "h3-aud-video";
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.style.display = "none";

  const placeholder = document.createElement("div");
  placeholder.className = "h3-aud-placeholder";
  placeholder.textContent = "Run workflow to preview video & audition audio takes";

  const badgeLeft = document.createElement("div");
  badgeLeft.className = "h3-aud-badge h3-aud-badge-left";
  badgeLeft.textContent = "Take 0";

  const badgeRight = document.createElement("div");
  badgeRight.className = "h3-aud-badge h3-aud-badge-right";
  badgeRight.textContent = "0.00s / 0.00s";

  videoWrap.append(video, placeholder, badgeLeft, badgeRight);

  // Timeline + persistent loop handles
  const track = document.createElement("div");
  track.className = "h3-aud-track";
  track.title = "Click/drag to seek; drag blue handles to set persistent audition loop range";

  const loopFill = document.createElement("div");
  loopFill.className = "h3-aud-loop-fill";

  const playhead = document.createElement("div");
  playhead.className = "h3-aud-playhead";

  const handleStart = document.createElement("div");
  handleStart.className = "h3-aud-handle h3-aud-handle-start";
  handleStart.textContent = "[";
  handleStart.title = "Drag loop start time";

  const handleEnd = document.createElement("div");
  handleEnd.className = "h3-aud-handle h3-aud-handle-end";
  handleEnd.textContent = "]";
  handleEnd.title = "Drag loop end time";

  track.append(loopFill, playhead, handleStart, handleEnd);

  // Transport controls
  const controls = document.createElement("div");
  controls.className = "h3-aud-controls";

  const playBtn = document.createElement("button");
  playBtn.type = "button";
  playBtn.className = "h3-aud-btn";
  playBtn.textContent = "Play";
  playBtn.title = "Play / Pause";

  const loopBtn = document.createElement("button");
  loopBtn.type = "button";
  loopBtn.className = "h3-aud-btn active";
  loopBtn.textContent = "Loop";
  loopBtn.title = "Toggle looping within the [In, Out] window";

  const setInBtn = document.createElement("button");
  setInBtn.type = "button";
  setInBtn.className = "h3-aud-btn";
  setInBtn.textContent = "[ In";
  setInBtn.title = "Set loop start to current playhead";

  const setOutBtn = document.createElement("button");
  setOutBtn.type = "button";
  setOutBtn.className = "h3-aud-btn";
  setOutBtn.textContent = "Out ]";
  setOutBtn.title = "Set loop end to current playhead";

  const resetLoopBtn = document.createElement("button");
  resetLoopBtn.type = "button";
  resetLoopBtn.className = "h3-aud-btn";
  resetLoopBtn.textContent = "Full";
  resetLoopBtn.title = "Reset loop range to full clip";

  const rangeText = document.createElement("span");
  rangeText.className = "h3-aud-range-text";
  rangeText.textContent = "0.00s - 0.00s";

  controls.append(playBtn, loopBtn, setInBtn, setOutBtn, resetLoopBtn, rangeText);

  // One-click take pills
  const takesRow = document.createElement("div");
  takesRow.className = "h3-aud-takes";

  root.append(videoWrap, track, controls, takesRow);

  const state = {
    audioCtx: null,
    sourceNode: null,
    bufferCache: new Map(),
    audioUrls: [],
    numTakes: 0,
    selectedTake: 0,
    duration: 0,
    videoDuration: 0,
    aspect: 16 / 9,
    loopStart: 0,
    loopEnd: 0,
    loopEnabled: true,
    hasCustomLoop: false,
    isPlaying: false,
    playAnchorCtxTime: 0,
    playAnchorPos: 0,
    currentTime: 0,
    rafId: null,
    loadToken: 0,
  };

  function getSelectedTakeWidget() {
    return node.widgets?.find((w) => w.name === "selected_take");
  }

  function syncWidgetValue(idx) {
    const w = getSelectedTakeWidget();
    if (!w) return;
    if (w.value !== idx) {
      w.value = idx;
      w.callback?.(idx);
      node.setDirtyCanvas(true, true);
    }
  }

  function ensureAudioCtx(fromGesture = false) {
    if (!state.audioCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      state.audioCtx = new Ctx();
    }
    if (fromGesture && state.audioCtx.state === "suspended") {
      state.audioCtx.resume();
    }
    return state.audioCtx;
  }

  async function loadTakeBuffer(idx, fromGesture = false) {
    const url = state.audioUrls[idx];
    if (!url) return null;
    if (state.bufferCache.has(url)) {
      return state.bufferCache.get(url);
    }
    const ctx = ensureAudioCtx(fromGesture);
    const promise = fetch(url)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.arrayBuffer();
      })
      .then((buf) => ctx.decodeAudioData(buf));
    state.bufferCache.set(url, promise);
    try {
      const decoded = await promise;
      state.bufferCache.set(url, decoded);
      return decoded;
    } catch (err) {
      state.bufferCache.delete(url);
      console.error("[H3MultiTakeAudio] Failed to decode take", idx, err);
      return null;
    }
  }

  function stopSource() {
    if (state.sourceNode) {
      try {
        state.sourceNode.onended = null;
        state.sourceNode.stop();
        state.sourceNode.disconnect();
      } catch (_) {}
      state.sourceNode = null;
    }
  }

  function effectiveLoopEnd() {
    if (state.duration <= 0) return 0;
    return Math.min(state.duration, Math.max(state.loopStart + Math.min(MIN_LOOP_SPAN, state.duration), state.loopEnd));
  }

  function computePlaybackPos() {
    if (!state.isPlaying || !state.audioCtx) return state.currentTime;
    const elapsed = Math.max(0, state.audioCtx.currentTime - state.playAnchorCtxTime);
    const lStart = state.loopStart;
    const lEnd = effectiveLoopEnd();
    if (state.loopEnabled && lEnd > lStart + 1e-4) {
      const span = lEnd - lStart;
      if (state.playAnchorPos >= lStart && state.playAnchorPos < lEnd) {
        return lStart + ((state.playAnchorPos - lStart + elapsed) % span);
      }
      const raw = state.playAnchorPos + elapsed;
      if (raw >= lEnd) {
        return lStart + ((raw - lStart) % span);
      }
      return raw;
    }
    return Math.min(state.duration, state.playAnchorPos + elapsed);
  }

  function syncVideoToTime(t, forceSeek = false) {
    if (!video.src || video.readyState < 1 || state.videoDuration <= 0) return;
    const vt = Math.min(Math.max(0, t), Math.max(0, state.videoDuration - 0.001));
    if (forceSeek || Math.abs(video.currentTime - vt) > 0.08) {
      video.currentTime = vt;
    }
    if (state.isPlaying && t < state.videoDuration - 0.02) {
      if (video.paused) {
        video.play().catch(() => {});
      }
    } else if (!video.paused) {
      video.pause();
    }
  }

  function updateUI() {
    const dur = Math.max(state.duration, 0.001);
    const lStart = Math.max(0, Math.min(state.loopStart, dur));
    const lEnd = Math.max(lStart, Math.min(effectiveLoopEnd(), dur));
    const cur = Math.max(0, Math.min(state.currentTime, dur));

    const pStart = (lStart / dur) * 100;
    const pEnd = (lEnd / dur) * 100;
    const pCur = (cur / dur) * 100;

    loopFill.style.left = `${pStart}%`;
    loopFill.style.width = `${Math.max(0, pEnd - pStart)}%`;
    handleStart.style.left = `${pStart}%`;
    handleEnd.style.left = `${pEnd}%`;
    playhead.style.left = `${pCur}%`;

    badgeLeft.textContent = state.numTakes > 0 ? `Take ${state.selectedTake} / ${state.numTakes}` : "Take 0";
    badgeRight.textContent = `${formatSec(state.currentTime)} / ${formatSec(state.duration)}`;
    rangeText.textContent = `${formatSec(lStart)} - ${formatSec(lEnd)}`;
    playBtn.textContent = state.isPlaying ? "Pause" : "Play";
    playBtn.classList.toggle("active", state.isPlaying);
    loopBtn.classList.toggle("active", state.loopEnabled);

    const pills = takesRow.querySelectorAll(".h3-aud-take-pill");
    for (const pill of pills) {
      pill.classList.toggle("selected", Number(pill.dataset.index) === state.selectedTake);
    }
  }

  function stopRaf() {
    if (state.rafId !== null) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
  }

  function tick() {
    if (!state.isPlaying) {
      state.rafId = null;
      return;
    }
    state.currentTime = computePlaybackPos();
    syncVideoToTime(state.currentTime, false);
    updateUI();
    state.rafId = requestAnimationFrame(tick);
  }

  async function startPlaybackFrom(pos) {
    if (state.numTakes <= 0) return;
    const token = ++state.loadToken;
    const ctx = ensureAudioCtx(true);
    const buffer = await loadTakeBuffer(state.selectedTake, true);
    if (!buffer || token !== state.loadToken) return;
    stopSource();

    const lStart = state.loopStart;
    const lEnd = Math.min(buffer.duration, effectiveLoopEnd());
    let startPos = Math.max(0, Math.min(pos, buffer.duration));
    if (state.loopEnabled && lEnd > lStart + 1e-4 && (startPos < lStart || startPos >= lEnd)) {
      startPos = lStart;
    }

    const src = ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(ctx.destination);
    if (state.loopEnabled && lEnd > lStart + 1e-4) {
      src.loop = true;
      src.loopStart = lStart;
      src.loopEnd = lEnd;
      src.start(0, startPos);
    } else {
      src.loop = false;
      src.start(0, startPos);
      src.onended = () => {
        if (state.sourceNode === src && state.isPlaying) {
          state.isPlaying = false;
          state.currentTime = state.duration;
          stopSource();
          stopRaf();
          if (!video.paused) video.pause();
          updateUI();
        }
      };
    }

    state.sourceNode = src;
    state.isPlaying = true;
    state.playAnchorCtxTime = ctx.currentTime;
    state.playAnchorPos = startPos;
    state.currentTime = startPos;

    syncVideoToTime(startPos, true);
    updateUI();
    stopRaf();
    state.rafId = requestAnimationFrame(tick);
  }

  function pausePlayback() {
    if (state.isPlaying) {
      state.currentTime = computePlaybackPos();
    }
    state.loadToken++;
    state.isPlaying = false;
    stopSource();
    stopRaf();
    if (!video.paused) video.pause();
    updateUI();
  }

  function seekTo(pos) {
    const clamped = Math.max(0, Math.min(pos, state.duration));
    state.currentTime = clamped;
    syncVideoToTime(clamped, true);
    if (state.isPlaying) {
      startPlaybackFrom(clamped);
    } else {
      updateUI();
    }
  }

  function applyLoopRange(newStart, newEnd, markCustom = true) {
    if (state.duration <= 0) return;
    const minSpan = Math.min(MIN_LOOP_SPAN, state.duration);
    let s = Math.max(0, Math.min(newStart, state.duration - minSpan));
    let e = Math.min(state.duration, Math.max(newEnd, s + minSpan));
    state.loopStart = s;
    state.loopEnd = e;
    if (markCustom) {
      state.hasCustomLoop = !(s <= 0.005 && e >= state.duration - 0.005);
    }
    if (state.isPlaying) {
      const cur = computePlaybackPos();
      startPlaybackFrom(cur);
    } else {
      updateUI();
    }
  }

  function setSelectedTake(idx, fromUserClick) {
    if (state.numTakes <= 0) {
      state.selectedTake = Math.max(0, idx | 0);
      updateUI();
      return;
    }
    const clamped = Math.max(0, Math.min(idx | 0, state.numTakes - 1));
    state.selectedTake = clamped;
    if (fromUserClick) {
      syncWidgetValue(clamped);
    }
    if (state.isPlaying) {
      const cur = computePlaybackPos();
      startPlaybackFrom(cur);
    } else {
      loadTakeBuffer(clamped);
      updateUI();
    }
  }

  function rebuildTakePills() {
    takesRow.innerHTML = "";
    if (state.numTakes <= 0) return;
    const label = document.createElement("span");
    label.className = "h3-aud-takes-label";
    label.textContent = "Takes:";
    takesRow.appendChild(label);

    for (let i = 0; i < state.numTakes; i++) {
      const pill = document.createElement("button");
      pill.type = "button";
      pill.className = "h3-aud-take-pill";
      pill.dataset.index = String(i);
      pill.textContent = String(i);
      pill.title = `Audition & select Take ${i}`;
      pill.addEventListener("click", (e) => {
        e.stopPropagation();
        setSelectedTake(i, true);
      });
      takesRow.appendChild(pill);
    }
  }

  // Wire UI events
  const togglePlay = (e) => {
    e?.stopPropagation();
    if (state.numTakes <= 0) return;
    if (state.isPlaying) {
      pausePlayback();
    } else {
      const resumePos =
        state.loopEnabled && (state.currentTime < state.loopStart || state.currentTime >= effectiveLoopEnd())
          ? state.loopStart
          : state.currentTime >= state.duration
            ? state.loopStart
            : state.currentTime;
      startPlaybackFrom(resumePos);
    }
  };

  video.addEventListener("loadedmetadata", () => {
    if (video.videoWidth > 0 && video.videoHeight > 0) {
      state.aspect = Math.max(0.5, Math.min(3.0, video.videoWidth / video.videoHeight));
      domWidget.width = undefined;
      const minSize = node.computeSize();
      node.setSize([
        Math.max(node.size?.[0] || 0, 340),
        Math.max(node.size?.[1] || 0, minSize[1]),
      ]);
      node.setDirtyCanvas(true, true);
    }
  });

  videoWrap.addEventListener("click", togglePlay);
  playBtn.addEventListener("click", togglePlay);

  loopBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    state.loopEnabled = !state.loopEnabled;
    if (state.isPlaying) {
      startPlaybackFrom(computePlaybackPos());
    } else {
      updateUI();
    }
  });

  setInBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const cur = state.isPlaying ? computePlaybackPos() : state.currentTime;
    const minSpan = Math.min(MIN_LOOP_SPAN, state.duration);
    applyLoopRange(Math.min(cur, state.loopEnd - minSpan), state.loopEnd, true);
  });

  setOutBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const cur = state.isPlaying ? computePlaybackPos() : state.currentTime;
    const minSpan = Math.min(MIN_LOOP_SPAN, state.duration);
    applyLoopRange(state.loopStart, Math.max(cur, state.loopStart + minSpan), true);
  });

  resetLoopBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    state.hasCustomLoop = false;
    applyLoopRange(0, state.duration, false);
  });

  function timeFromPointer(clientX) {
    const rect = track.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    return frac * state.duration;
  }

  let dragMode = null;
  track.addEventListener("pointerdown", (e) => {
    e.stopPropagation();
    if (state.duration <= 0) return;
    if (e.target === handleStart) {
      dragMode = "start";
    } else if (e.target === handleEnd) {
      dragMode = "end";
    } else {
      dragMode = "seek";
      seekTo(timeFromPointer(e.clientX));
    }
    track.setPointerCapture(e.pointerId);
  });

  track.addEventListener("pointermove", (e) => {
    if (!dragMode || state.duration <= 0) return;
    const t = timeFromPointer(e.clientX);
    const minSpan = Math.min(MIN_LOOP_SPAN, state.duration);
    if (dragMode === "seek") {
      seekTo(t);
    } else if (dragMode === "start") {
      applyLoopRange(Math.min(t, state.loopEnd - minSpan), state.loopEnd, true);
    } else if (dragMode === "end") {
      applyLoopRange(state.loopStart, Math.max(t, state.loopStart + minSpan), true);
    }
  });

  const endDrag = (e) => {
    if (!dragMode) return;
    dragMode = null;
    try {
      track.releasePointerCapture(e.pointerId);
    } catch (_) {}
  };
  track.addEventListener("pointerup", endDrag);
  track.addEventListener("pointercancel", endDrag);

  // Hook selected_take widget edits from the node form
  const takeWidget = getSelectedTakeWidget();
  if (takeWidget) {
    const origCb = takeWidget.callback;
    takeWidget.callback = function (val) {
      const res = origCb?.apply(this, arguments);
      setSelectedTake(Number(val) || 0, false);
      return res;
    };
  }

  function loadMedia(payload) {
    const wasPlaying = state.isPlaying;
    const prevPos = state.isPlaying ? computePlaybackPos() : state.currentTime;
    const prevDuration = state.duration;

    pausePlayback();

    const nextUrls = (payload.audios || []).map(viewUrl);
    state.audioUrls = nextUrls;
    state.numTakes = Number(payload.num_takes || nextUrls.length || 0);
    state.videoDuration = Number(payload.video_duration || 0);
    state.duration = Number(payload.duration || state.videoDuration || 0);

    // Preserve custom loop range across runs when clip duration matches
    if (!state.hasCustomLoop || Math.abs(prevDuration - state.duration) > 0.05) {
      state.loopStart = 0;
      state.loopEnd = state.duration;
      state.hasCustomLoop = false;
    } else {
      state.loopStart = Math.max(0, Math.min(state.loopStart, Math.max(0, state.duration - MIN_LOOP_SPAN)));
      state.loopEnd = Math.min(state.duration, Math.max(state.loopStart + Math.min(MIN_LOOP_SPAN, state.duration), state.loopEnd));
    }

    const widgetVal = getSelectedTakeWidget()?.value;
    const initialTake = widgetVal !== undefined ? Number(widgetVal) : Number(payload.selected_take || 0);
    state.selectedTake = Math.max(0, Math.min(initialTake | 0, Math.max(0, state.numTakes - 1)));

    if (payload.video) {
      const nextVideoUrl = viewUrl(payload.video);
      if (video.dataset.srcUrl !== nextVideoUrl) {
        video.dataset.srcUrl = nextVideoUrl;
        video.src = nextVideoUrl;
      }
      video.style.display = "block";
      placeholder.style.display = "none";
    }

    rebuildTakePills();

    // Pre-decode all takes in the background so switching takes is instantaneous
    for (let i = 0; i < state.numTakes; i++) {
      loadTakeBuffer(i);
    }

    state.currentTime = Math.max(0, Math.min(prevPos, state.duration));
    updateUI();

    if (wasPlaying) {
      startPlaybackFrom(state.currentTime);
    }

    domWidget.width = undefined;
    const minSize = node.computeSize();
    node.setSize([
      Math.max(node.size?.[0] || 0, 340),
      Math.max(node.size?.[1] || 0, minSize[1]),
    ]);
    node.setDirtyCanvas(true, true);
  }

  function destroy() {
    pausePlayback();
    if (state.audioCtx) {
      state.audioCtx.close().catch(() => {});
      state.audioCtx = null;
    }
    state.bufferCache.clear();
  }

  const domWidget = node.addDOMWidget("h3_audition_player", "h3_audition_player", root, {
    serialize: false,
    hideOnZoom: false,
    afterResize: () => {
      domWidget.width = undefined;
    },
    getMinHeight: () => {
      const availW = Math.max(240, (node.size?.[0] || 340) - 24);
      const videoH = Math.max(110, Math.min(640, Math.round(availW / state.aspect)));
      const cols = Math.max(1, Math.floor((availW - 44) / 30));
      const rows = Math.max(1, Math.ceil(Math.max(1, state.numTakes) / cols));
      return videoH + 92 + (rows - 1) * 26;
    },
  });

  return { loadMedia, setSelectedTake, destroy, domWidget };
}

app.registerExtension({
  name: "ComfyUI.H3MultiTakeAudio.Audition",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "MiniMaxH3AudioAudition") return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const res = onNodeCreated?.apply(this, arguments);
      this.__h3Audition = createAuditionController(this);
      return res;
    };

    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      onExecuted?.apply(this, arguments);
      const list = message?.h3_audition;
      const payload = Array.isArray(list) ? list[0] : list;
      if (payload && this.__h3Audition) {
        this.__h3Audition.loadMedia(payload);
      }
    };

    const onRemoved = nodeType.prototype.onRemoved;
    nodeType.prototype.onRemoved = function () {
      this.__h3Audition?.destroy();
      return onRemoved?.apply(this, arguments);
    };

    const onResize = nodeType.prototype.onResize;
    nodeType.prototype.onResize = function (size) {
      if (this.__h3Audition?.domWidget) {
        this.__h3Audition.domWidget.width = undefined;
      }
      const res = onResize?.apply(this, arguments);
      this.setDirtyCanvas(true, true);
      return res;
    };
  },
});
