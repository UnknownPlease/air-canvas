// 공중 그림판 (웹 / 모바일 버전) — PC 버전(air_canvas.py)과 같은 손동작 규칙
import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/vision_bundle.mjs";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm";
const MODEL_URL = "hand_landmarker.task";

// ───────── 조정값 ─────────
const PINCH_ON = 0.30;           // 이보다 가까우면 붙음 → 그리기 시작
const PINCH_OFF = 0.38;          // 이보다 멀어지면 뗌 → 펜 듦
const PINCH_RELEASE_JUMP = 0.10; // 가장 가까웠던 거리보다 이만큼만 벌어져도 바로 뗌
const RATIO_SMOOTH = 0.3;
const POS_SMOOTH = 0.5;
const TAIL_FRAMES = 3;           // 뗄 때 생기는 꼬리 제거용 지연 프레임
const FIST_HOLD = 250;           // ms, 주먹 유지 시 지우개
const FIST_INDEX_MAX = 0.65;
const ERASER_SCALE = 0.6;
const GESTURE_GRACE = 300;       // ms
const GESTURE_SHOW_DELAY = 500;  // ms, 이만큼 유지해야 카운트 표시

// 엄지: null = 상관없음 / 검지, 중지, 약지, 새끼: 폈는지
const GESTURES = [
  { thumb: null,  f: [1, 0, 0, 0], name: "검정", css: "#000000", sec: 2, desc: "검지" },
  { thumb: null,  f: [1, 1, 0, 0], name: "흰색", css: "#ffffff", sec: 2, desc: "검지+중지" },
  { thumb: null,  f: [1, 1, 1, 0], name: "빨강", css: "#e62828", sec: 3, desc: "검지+중지+약지" },
  { thumb: false, f: [1, 1, 1, 1], name: "파랑", css: "#1e78e6", sec: 2, desc: "엄지 빼고 4개" },
  { thumb: true,  f: [1, 1, 1, 1], name: "분홍", css: "#ff69b4", sec: 2, desc: "5개 모두" },
];

{
  const $ = (id) => document.getElementById(id);
  const video = $("video"), view = $("view"), ctx = view.getContext("2d");
  const ink = document.createElement("canvas"), ictx = ink.getContext("2d");

  $("colorList").innerHTML = GESTURES.map(
    (g) => `<li>${g.desc} · ${g.sec}초 → ${g.name}<span class="dot" style="background:${g.css}"></span></li>`
  ).join("");

  let landmarker = null, stream = null, facing = "user", started = false;
  let color = "#000000", colorName = "검정", thick = 6;
  let drawing = false, ratio = null, pinchMin = 1, sx = null, sy = null, last = null;
  let pending = [];
  let fistSince = null, holdKey = null, holdStart = 0, holdSeen = 0, holdDone = false;
  let lastVideoTime = -1, lastTs = 0, flashTimer = null, lastState = "";

  // ───────── 시작 ─────────
  const msg = (t, err = false) => { $("msg").textContent = t; $("msg").classList.toggle("err", err); };

  async function loadModel() {
    const res = await fetch(MODEL_URL);
    if (!res.ok) throw new Error("모델 파일을 불러오지 못했어요");
    const total = +res.headers.get("Content-Length") || 7819105;
    const reader = res.body.getReader();
    const chunks = []; let got = 0;
    $("prog").classList.add("on");
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); got += value.length;
      $("progBar").style.width = Math.min(100, (got / total) * 100) + "%";
      msg(`손 인식 모델 불러오는 중… ${(got / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB`);
    }
    const buf = new Uint8Array(got); let o = 0;
    for (const c of chunks) { buf.set(c, o); o += c.length; }

    msg("손 인식 준비 중…");
    const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
    const opts = (delegate) => ({
      baseOptions: { modelAssetBuffer: buf, delegate },
      runningMode: "VIDEO", numHands: 1,
      minHandDetectionConfidence: 0.7, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
    });
    try { return await HandLandmarker.createFromOptions(fileset, opts("GPU")); }
    catch { return await HandLandmarker.createFromOptions(fileset, opts("CPU")); }
  }

  async function openCamera() {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: facing, width: { ideal: 640 }, height: { ideal: 480 } },
    });
    video.srcObject = stream;
    await video.play();
  }

  async function start() {
    if (started) { $("help").hidden = true; return; }
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      msg("이 브라우저에서는 카메라를 쓸 수 없어요. https 주소를 Safari나 Chrome으로 열어 주세요. (카카오톡 등 앱 안의 브라우저는 안 될 수 있어요)", true);
      return;
    }
    $("startBtn").disabled = true;
    try {
      msg("카메라를 켜는 중… (권한을 허용해 주세요)");
      await openCamera();
      landmarker = landmarker || (await loadModel());
      started = true;
      $("help").hidden = true;
      $("prog").classList.remove("on");
      $("startBtn").textContent = "확인";
      $("startBtn").disabled = false;
      msg("");
      document.body.classList.remove("hide-ui");
      requestAnimationFrame(loop);
    } catch (e) {
      $("startBtn").disabled = false;
      const denied = e && (e.name === "NotAllowedError" || e.name === "SecurityError");
      msg(denied ? "카메라 권한이 거부됐어요. 브라우저 설정에서 카메라를 허용한 뒤 새로고침해 주세요."
                 : "시작하지 못했어요: " + (e?.message || e), true);
    }
  }

  // ───────── 화면 / 캔버스 크기 ─────────
  function fitCanvas(w, h) {
    if (view.width === w && view.height === h) return;
    const old = ink.width ? ink : null;
    let copy = null;
    if (old) { copy = document.createElement("canvas"); copy.width = old.width; copy.height = old.height; copy.getContext("2d").drawImage(old, 0, 0); }
    view.width = ink.width = w; view.height = ink.height = h;
    if (copy) ictx.drawImage(copy, 0, 0, w, h); // 카메라 전환 시 그림 유지
  }

  // ───────── 메인 루프 ─────────
  function loop() {
    requestAnimationFrame(loop);
    if (video.readyState < 2 || !landmarker) return;
    if (video.currentTime === lastVideoTime) return;
    lastVideoTime = video.currentTime;

    const w = video.videoWidth, h = video.videoHeight;
    fitCanvas(w, h);
    const scale = w / 640;
    const mirror = facing === "user";
    const now = performance.now();
    const ts = Math.max(Math.round(now), lastTs + 1); lastTs = ts;
    const res = landmarker.detectForVideo(video, ts);

    let mode = "none", eraser = null, holdInfo = null;
    const lineW = thick * scale;

    if (res.landmarks && res.landmarks.length) {
      const P = res.landmarks[0].map((p) => [(mirror ? 1 - p.x : p.x) * w, p.y * h, p.z * w]);
      const d = (a, b) => Math.hypot(P[a][0] - P[b][0], P[a][1] - P[b][1], P[a][2] - P[b][2]);
      const hand = d(0, 9) + 1e-6;
      const ids = [0, 5, 9, 13, 17];
      const center = [0, 1, 2].map((k) => ids.reduce((s, i) => s + P[i][k], 0) / ids.length);

      const fingers = [[8, 6], [12, 10], [16, 14], [20, 18]];
      const ext = fingers.map(([t, p]) => d(0, t) > d(0, p) * 1.1);
      const folded = fingers.every(([t, p]) => d(0, t) < d(0, p));
      const distIdxCenter = Math.hypot(P[8][0] - center[0], P[8][1] - center[1], P[8][2] - center[2]);
      const fistNow = folded && distIdxCenter < FIST_INDEX_MAX * hand;
      const thumb = d(4, 9) > d(2, 9) * 1.2 && d(4, 5) / hand > 0.5;

      const raw = d(4, 8) / hand;
      ratio = ratio === null ? raw : ratio * RATIO_SMOOTH + raw * (1 - RATIO_SMOOTH);

      fistSince = fistNow ? (fistSince ?? now) : null;
      if (fistSince !== null && now - fistSince >= FIST_HOLD) {
        // ── 주먹 → 지우개 ──
        drawing = false; last = null; pending = []; holdKey = null;
        const r = hand * ERASER_SCALE;
        ictx.save();
        ictx.globalCompositeOperation = "destination-out";
        ictx.beginPath(); ictx.arc(center[0], center[1], r, 0, Math.PI * 2); ictx.fill();
        ictx.restore();
        eraser = [center[0], center[1], r];
        mode = "erase";
      } else {
        // ── 엄지 + 검지 → 그리기 ──
        if (!drawing && ratio < PINCH_ON && !fistNow) {
          drawing = true; pinchMin = ratio; last = null; pending = []; sx = null;
        } else if (drawing) {
          pinchMin = Math.min(pinchMin, ratio);
          if (ratio > PINCH_OFF || ratio > pinchMin + PINCH_RELEASE_JUMP) {
            drawing = false; last = null; pending = [];
          }
        }
        const x = (P[4][0] + P[8][0]) / 2, y = (P[4][1] + P[8][1]) / 2;
        if (sx === null) { sx = x; sy = y; }
        sx = sx * POS_SMOOTH + x * (1 - POS_SMOOTH);
        sy = sy * POS_SMOOTH + y * (1 - POS_SMOOTH);

        if (drawing) {
          pending.push([sx, sy]);
          while (pending.length > TAIL_FRAMES) {
            const p = pending.shift();
            if (last) stroke(ictx, last, p, color, lineW);
            last = p;
          }
          mode = "draw";
        } else mode = "up";

        // ── 손가락 개수 유지 → 색 바꾸기 ──
        let g = null;
        if (!drawing && ratio > PINCH_OFF) {
          g = GESTURES.find((G) => G.f.every((v, i) => !!v === ext[i]) && (G.thumb === null || G.thumb === thumb)) || null;
        }
        if (g) {
          if (holdKey !== g) { holdKey = g; holdStart = now; holdDone = false; }
          holdSeen = now;
        } else if (holdKey && now - holdSeen > GESTURE_GRACE) holdKey = null;

        if (holdKey && !drawing) {
          const prog = Math.min((now - holdStart) / (holdKey.sec * 1000), 1);
          if (prog >= 1 && !holdDone) {
            color = holdKey.css; colorName = holdKey.name; holdDone = true;
            flash(`색 변경: ${holdKey.name}`);
          }
          if (!holdDone && now - holdStart >= GESTURE_SHOW_DELAY) { holdInfo = [prog, holdKey]; mode = "color"; }
        }
      }
    } else {
      drawing = false; last = null; sx = sy = null; ratio = null; fistSince = null; holdKey = null; pending = [];
    }

    // ── 그리기: 카메라 → 그림 → 미리보기 → 커서 ──
    ctx.save();
    if (mirror) { ctx.translate(w, 0); ctx.scale(-1, 1); }
    ctx.drawImage(video, 0, 0, w, h);
    ctx.restore();
    ctx.drawImage(ink, 0, 0);
    if (drawing && pending.length) {
      const pts = (last ? [last] : []).concat(pending);
      for (let i = 1; i < pts.length; i++) stroke(ctx, pts[i - 1], pts[i], color, lineW);
    }
    if (eraser) {
      ring(ctx, eraser[0], eraser[1], eraser[2], "#fff", 2 * scale);
      ring(ctx, eraser[0], eraser[1], eraser[2] + 2 * scale, "#000", 1 * scale);
    } else if (sx !== null) {
      const r = Math.max(lineW / 2, 5 * scale);
      if (drawing) {
        ctx.fillStyle = color; ctx.beginPath(); ctx.arc(sx, sy, r, 0, Math.PI * 2); ctx.fill();
        ring(ctx, sx, sy, r + 2 * scale, color === "#000000" ? "#fff" : "#000", 2 * scale);
      } else ring(ctx, sx, sy, r + 2 * scale, "#fff", 2 * scale);
    }

    // ── HTML 표시 ──
    const state = { draw: "그리는 중", up: "펜 든 상태", erase: "지우개", color: "색 선택 중", none: "손을 보여 주세요" }[mode];
    if (state !== lastState) { $("state").textContent = state; lastState = state; }
    const cnt = $("count");
    if (holdInfo) {
      const [prog, g] = holdInfo;
      cnt.classList.add("on");
      $("ring").setAttribute("stroke-dashoffset", (138.2 * (1 - prog)).toFixed(1));
      $("cdot").setAttribute("fill", g.css);
      $("ctext").textContent = `${g.name}으로 바꾸는 중`;
    } else cnt.classList.remove("on");
  }

  function stroke(c, a, b, col, wdt) {
    c.strokeStyle = col; c.lineWidth = wdt; c.lineCap = "round"; c.lineJoin = "round";
    c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); c.stroke();
  }
  function ring(c, x, y, r, col, wdt) {
    c.strokeStyle = col; c.lineWidth = wdt; c.beginPath(); c.arc(x, y, r, 0, Math.PI * 2); c.stroke();
  }
  function flash(t) {
    const f = $("flash"); f.textContent = t; f.classList.add("on");
    clearTimeout(flashTimer); flashTimer = setTimeout(() => f.classList.remove("on"), 1500);
  }
  function updateSwatch() {
    $("swatch").style.background = color; $("cname").textContent = colorName; $("size").textContent = thick;
  }
  setInterval(updateSwatch, 200);

  // ───────── 버튼 / 키보드 ─────────
  const clearAll = () => { ictx.clearRect(0, 0, ink.width, ink.height); flash("전체 지움"); };
  const size = (dv) => { thick = Math.min(30, Math.max(2, thick + dv)); updateSwatch(); };
  async function flip() {
    facing = facing === "user" ? "environment" : "user";
    try { await openCamera(); lastVideoTime = -1; flash(facing === "user" ? "전면 카메라" : "후면 카메라"); }
    catch { facing = facing === "user" ? "environment" : "user"; await openCamera().catch(() => {}); flash("카메라를 바꿀 수 없어요"); }
  }
  async function save() {
    const name = "air-canvas-" + new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-") + ".png";
    const blob = await new Promise((r) => view.toBlob(r, "image/png"));
    if (!blob) return flash("저장하지 못했어요");
    const file = new File([blob], name, { type: "image/png" });
    if (navigator.canShare?.({ files: [file] })) {
      try { await navigator.share({ files: [file] }); return; } catch (e) { if (e.name === "AbortError") return; }
    }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    flash("저장됨");
  }

  $("startBtn").addEventListener("click", start);
  $("helpBtn").addEventListener("click", () => { $("help").hidden = false; });
  $("clearBtn").addEventListener("click", clearAll);
  $("minusBtn").addEventListener("click", () => size(-2));
  $("plusBtn").addEventListener("click", () => size(2));
  $("flipBtn").addEventListener("click", flip);
  $("saveBtn").addEventListener("click", save);
  addEventListener("keydown", (e) => {
    if (!started) return;
    const k = e.key.toLowerCase();
    if (k === "h") $("help").hidden = !$("help").hidden;
    else if (k === "c") clearAll();
    else if (k === "s") save();
    else if (k === "+" || k === "=") size(2);
    else if (k === "-") size(-2);
  });
  updateSwatch();
}
