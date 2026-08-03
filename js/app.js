/* =============================================================================
 * Posture Coach — live app
 * Camera + BlazePose Full (MediaPipe Tasks) + the loop driving the coaching HUD.
 * Pipeline: 33 landmarks w/ visibility + 3D world coords -> One-Euro filtering
 * -> PoseEngine classification & anatomy-rule correction -> spoken coaching.
 * ========================================================================== */
(function () {
  'use strict';

  const E = window.PoseEngine;
  const PF = window.PoseFilters;

  // --- tunables -------------------------------------------------------------
  const ENGINE_MIN_SCORE = 0.5;    // landmark visibility the engine will trust
  const DRAW_THRESHOLD   = 0.55;   // visibility required to draw a joint / bone
  const ONE_EURO         = { minCutoff: 1.2, beta: 0.3 }; // jitter vs lag
  const ACC_SMOOTH       = 0.25;   // EMA weight on the newest accuracy reading
  const VOTE_WINDOW      = 8;      // frames of classification history to vote over
  const POSE_COMMIT      = 5;      // votes needed before switching displayed pose
  const SPEAK_AFTER      = 1400;   // ms an issue must persist before the first spoken cue
  const REPEAT_GAP       = 9000;   // ms before gently re-cueing the same issue
  const MODIFY_AFTER     = 11000;  // ms struggling before offering an easier variation

  // BlazePose landmark index -> name (the subset the engine + renderer use)
  const BLAZE = {
    0: 'nose', 2: 'left_eye', 5: 'right_eye', 7: 'left_ear', 8: 'right_ear',
    11: 'left_shoulder', 12: 'right_shoulder', 13: 'left_elbow', 14: 'right_elbow',
    15: 'left_wrist', 16: 'right_wrist', 23: 'left_hip', 24: 'right_hip',
    25: 'left_knee', 26: 'right_knee', 27: 'left_ankle', 28: 'right_ankle',
    29: 'left_heel', 30: 'right_heel', 31: 'left_foot_index', 32: 'right_foot_index'
  };

  // --- element refs ---------------------------------------------------------
  const $ = (id) => document.getElementById(id);
  const intro = $('intro'), stage = $('stage'), errorBox = $('errorBox');
  const video = $('video'), canvas = $('canvas'), ctx = canvas.getContext('2d');
  const ring = $('ring'), ringTrack = $('ringTrack');
  const accNum = $('accNum'), poseName = $('poseName'), poseSans = $('poseSans');
  const statusDot = $('statusDot'), primaryFix = $('primaryFix'), whyText = $('whyText');
  const checklist = $('checklist'), hint = $('hint');
  const startBtn = $('startBtn'), flipBtn = $('flipBtn'), retryBtn = $('retryBtn');
  const errMsg = $('errMsg');

  // --- state ----------------------------------------------------------------
  let engine = null, modelName = '', stream = null, running = false;
  let facing = 'user';            // 'user' = selfie, 'environment' = rear
  let pixelFilter = new PF.PoseFilter(ONE_EURO);   // screen-space landmarks
  let worldFilter = new PF.PoseFilter(ONE_EURO);   // metric 3D landmarks
  let voteHist = [];             // recent classification ids
  let committedPose = null;       // pose currently shown to the user
  let pendingPose = null, pendingCount = 0;
  let smoothAcc = 0;
  let lastVideoTime = -1;

  // narration state
  let issueKey = null, issueStart = 0, issueSpokenAt = 0, issueModified = false;
  let lastPoseAnnounced = null, wasCorrecting = false, lastAffirmAt = 0, leadIdx = 0;

  const adjustLine = $('adjustLine'), voiceBtn = $('voiceBtn');
  const voiceSelect = $('voiceSelect'), voiceSetting = $('voiceSetting');

  const RING_LEN = 2 * Math.PI * 52;  // r = 52 in the SVG
  ring.style.strokeDasharray = RING_LEN;
  ringTrack.style.strokeDasharray = RING_LEN;

  // --- camera + model -------------------------------------------------------

  async function start() {
    Voice.unlock();           // iOS: enable spoken cues from this user gesture
    show('loading');

    // 1) Camera first, so a permission problem reports as a permission problem.
    try {
      await openCamera();
    } catch (err) {
      return fail(err, 'camera');
    }

    // 2) Then the model. If BlazePose can't load, fall back to MoveNet rather
    //    than failing the session — the app still coaches, just in 2D.
    if (!engine) {
      setLoading('Loading the pose model…');
      try {
        engine = await loadBlazePose();
        modelName = 'BlazePose Full';
      } catch (e) {
        try {
          engine = await loadMoveNet();
          modelName = 'MoveNet (fallback)';
        } catch (e2) {
          return fail(e2, 'model');
        }
      }
    }

    show('live');
    running = true;
    setHint('Coaching with ' + modelName + ' — step back into frame.');
    setTimeout(() => { if (running) setHint(''); }, 3500);
    loop();
  }

  /* BlazePose via MediaPipe Tasks. Imported dynamically here (not as a
   * deferred module script) so we can await it and catch failures. */
  async function loadBlazePose() {
    const vision = await import(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14');
    const files = await vision.FilesetResolver.forVisionTasks(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm');
    const opts = {
      baseOptions: {
        modelAssetPath:
          'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task',
        delegate: 'GPU'
      },
      runningMode: 'VIDEO', numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5
    };
    let lm;
    try {
      lm = await vision.PoseLandmarker.createFromOptions(files, opts);
    } catch (e) {
      // some devices/browsers refuse the GPU delegate — retry on CPU
      opts.baseOptions.delegate = 'CPU';
      lm = await vision.PoseLandmarker.createFromOptions(files, opts);
    }
    return {
      kind: 'blazepose',
      detect(t) {
        const res = lm.detectForVideo(video, t);
        const lmk = res.landmarks && res.landmarks[0];
        if (!lmk) return null;
        const wm = res.worldLandmarks && res.worldLandmarks[0];
        return {
          kps: toNamed(lmk, canvas.width, canvas.height),
          world: wm ? toNamed(wm, 1, 1) : null
        };
      }
    };
  }

  /* MoveNet fallback via TensorFlow.js — loaded only if BlazePose fails. */
  async function loadMoveNet() {
    await loadScript('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js');
    await loadScript('https://cdn.jsdelivr.net/npm/@tensorflow-models/pose-detection@2.1.3/dist/pose-detection.min.js');
    await window.tf.ready();
    const det = await window.poseDetection.createDetector(
      window.poseDetection.SupportedModels.MoveNet,
      { modelType: window.poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING });
    return {
      kind: 'movenet',
      async detect() {
        const poses = await det.estimatePoses(video, { flipHorizontal: false });
        if (!poses[0] || !poses[0].keypoints) return null;
        return { kps: poses[0].keypoints, world: null };
      }
    };
  }

  function loadScript(src) {
    return new Promise((res, rej) => {
      const s = document.createElement('script');
      s.src = src; s.onload = res;
      s.onerror = () => rej(new Error('Failed to load ' + src));
      document.head.appendChild(s);
    });
  }

  async function openCamera() {
    if (stream) stream.getTracks().forEach(t => t.stop());
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: facing, width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false
    });
    video.srcObject = stream;
    video.style.transform = facing === 'user' ? 'scaleX(-1)' : 'none';
    canvas.style.transform = video.style.transform;
    await video.play();
    await new Promise(res => {
      if (video.readyState >= 2) return res();
      video.onloadedmetadata = () => res();
    });
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    pixelFilter.reset(); worldFilter.reset();
  }

  async function flip() {
    facing = facing === 'user' ? 'environment' : 'user';
    try { await openCamera(); } catch (e) { /* keep current on failure */ }
  }

  // --- main loop ------------------------------------------------------------

  async function loop() {
    if (!running) return;
    try {
      if (video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;
        const t = performance.now();
        const out = await engine.detect(t);

        if (out && out.kps) {
          const kps = pixelFilter.apply(out.kps, t);
          const world = out.world ? worldFilter.apply(out.world, t) : null;
          drawSkeleton(kps);
          coach(kps, world);
        } else {
          clearCanvas();
          setHint('No one in frame — step back until your whole body shows.');
        }
      }
    } catch (e) {
      // transient inference hiccups shouldn't kill the loop
    }
    requestAnimationFrame(loop);
  }

  // BlazePose arrays -> named keypoints the engine understands.
  // Landmarks are normalised 0..1, so scale into the target space; visibility
  // becomes the score, giving genuine per-joint reliability gating.
  function toNamed(arr, sx, sy) {
    const out = [];
    for (const idx in BLAZE) {
      const p = arr[idx];
      if (!p) continue;
      out.push({
        name: BLAZE[idx],
        x: p.x * sx, y: p.y * sy, z: p.z,
        score: p.visibility == null ? 1 : p.visibility
      });
    }
    return out;
  }

  // --- coaching -------------------------------------------------------------

  function coach(kps, world) {
    const cls = E.classifyPose(kps, { minScore: ENGINE_MIN_SCORE, world });

    // temporal vote so a single noisy frame can't flip the displayed pose
    voteHist.push(cls.pose);
    if (voteHist.length > VOTE_WINDOW) voteHist.shift();
    const winner = mode(voteHist);

    if (winner !== committedPose) {
      if (winner === pendingPose) pendingCount++;
      else { pendingPose = winner; pendingCount = 1; }
      if (pendingCount >= POSE_COMMIT) { committedPose = winner; pendingCount = 0; }
    }

    if (!committedPose) {
      setHint(cls.reason || 'Move into one of the five poses to begin.');
      idleHud();
      return;
    }
    setHint('');

    const ev = E.evaluatePose(committedPose, kps, { minScore: ENGINE_MIN_SCORE, world });
    smoothAcc = smoothAcc + ACC_SMOOTH * (ev.accuracy - smoothAcc);
    renderHud(committedPose, ev, Math.round(smoothAcc));
    narrate(committedPose, ev);
  }

  /* ---- spoken coaching ----------------------------------------------------
   * Detect a stable problem -> speak what / how / why like an instructor.
   * If the same problem persists, escalate to an anatomy-based easier
   * variation. When the body comes into alignment, affirm and breathe. */

  const LEADS = ['Let’s adjust your', 'Bring your attention to your',
    'Soften and notice your', 'Let’s work on your'];
  const AFFIRMS = ['Beautiful — that’s the alignment. Stay here and breathe.',
    'Yes, that’s it. Hold the shape and soften your breath.',
    'Lovely. You’ve found it — breathe steadily and stay.'];

  function buildCue(c) {
    const lead = LEADS[leadIdx++ % LEADS.length];
    return lead + ' ' + c.part.toLowerCase() + '. ' + c.fix + ' ' + c.why;
  }

  function narrate(poseId, ev) {
    const now = Date.now();
    const pose = E.POSES[poseId];

    // announce a newly recognised pose once
    if (poseId !== lastPoseAnnounced) {
      lastPoseAnnounced = poseId;
      issueKey = null; issueModified = false; wasCorrecting = false;
      hideModification();
      Voice.speak(pose.name + ' pose. Let’s find your alignment.', { minGap: 0 });
      return; // let the announcement land before correcting
    }

    if (ev.aligned) {
      if (wasCorrecting && now - lastAffirmAt > 6000) {
        Voice.speak(AFFIRMS[Math.floor(Math.random() * AFFIRMS.length)],
          { interrupt: false, minGap: 6000 });
        lastAffirmAt = now;
      }
      wasCorrecting = false;
      issueKey = null; issueModified = false;
      hideModification();
      return;
    }

    // correcting
    wasCorrecting = true;
    const top = ev.failing[0];
    const key = poseId + ':' + top.part;
    if (key !== issueKey) {
      issueKey = key; issueStart = now; issueSpokenAt = 0; issueModified = false;
      hideModification();
    }
    const elapsed = now - issueStart;

    // 1) first cue: what + how + why
    if (!issueSpokenAt && elapsed >= SPEAK_AFTER) {
      Voice.speak(buildCue(top));
      issueSpokenAt = now;
      return;
    }
    // 2) still struggling -> offer an easier variation (spoken + on screen)
    if (issueSpokenAt && !issueModified && top.adjust && elapsed >= MODIFY_AFTER) {
      Voice.speak('If that feels like a lot, here’s an easier way. ' + top.adjust);
      showModification(top.adjust);
      issueModified = true; issueSpokenAt = now;
      return;
    }
    // 3) gentle re-cue if the problem lingers and we haven't modified yet
    if (issueSpokenAt && !issueModified && now - issueSpokenAt >= REPEAT_GAP) {
      Voice.speak(buildCue(top));
      issueSpokenAt = now;
    }
  }

  function showModification(text) {
    if (!adjustLine) return;
    adjustLine.innerHTML = '<span class="adjust-tag">Make it easier</span> ' + text;
    adjustLine.style.display = 'block';
  }
  function hideModification() {
    if (adjustLine) { adjustLine.style.display = 'none'; adjustLine.textContent = ''; }
  }

  function renderHud(poseId, ev, acc) {
    const pose = E.POSES[poseId];
    poseName.textContent = pose.name;
    poseSans.textContent = pose.sanskrit;

    accNum.textContent = acc + '%';
    ring.style.strokeDashoffset = RING_LEN * (1 - acc / 100);

    const aligned = ev.aligned;
    const col = aligned ? 'var(--jade)' : 'var(--clay)';
    ring.style.stroke = col;
    statusDot.style.background = col;
    stage.classList.toggle('is-aligned', aligned);
    primaryFix.style.color = aligned ? 'var(--jade)' : 'var(--ink-0)';

    if (aligned) {
      primaryFix.textContent = pose.alignedCue;
      whyText.textContent = '';
      whyText.style.display = 'none';
    } else {
      const top = ev.failing[0];
      primaryFix.innerHTML = '<b>' + top.part + ' · </b>' + top.fix;
      whyText.textContent = 'Why: ' + top.why;
      whyText.style.display = 'block';
    }

    checklist.innerHTML = '';
    ev.checks.forEach(c => {
      const li = document.createElement('li');
      li.className = c.ok ? 'ok' : 'fix';
      li.innerHTML = '<span class="mark">' + (c.ok ? '✓' : '!') +
        '</span><span>' + c.part + '</span>';
      checklist.appendChild(li);
    });
  }

  function idleHud() {
    stage.classList.remove('is-aligned');
    hideModification();
    lastPoseAnnounced = null; wasCorrecting = false; issueKey = null;
    poseName.textContent = 'Looking…';
    poseSans.textContent = '';
    accNum.textContent = '—';
    ring.style.strokeDashoffset = RING_LEN;
    ring.style.stroke = 'var(--ink-3)';
    statusDot.style.background = 'var(--ink-3)';
    primaryFix.textContent = '';
    whyText.style.display = 'none';
    checklist.innerHTML = '';
  }

  // --- rendering ------------------------------------------------------------

  function clearCanvas() { ctx.clearRect(0, 0, canvas.width, canvas.height); }

  function drawSkeleton(kps) {
    clearCanvas();
    const map = {};
    kps.forEach(k => map[k.name] = k);

    ctx.lineCap = 'round';
    ctx.lineWidth = Math.max(3, canvas.width * 0.006);
    ctx.strokeStyle = 'rgba(232,228,217,0.85)';
    E.SKELETON.forEach(([a, b]) => {
      const pa = map[a], pb = map[b];
      if (pa && pb && pa.score >= DRAW_THRESHOLD && pb.score >= DRAW_THRESHOLD) {
        ctx.beginPath();
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
        ctx.stroke();
      }
    });

    const r = Math.max(4, canvas.width * 0.009);
    kps.forEach(k => {
      if (k.score < DRAW_THRESHOLD) return;
      ctx.beginPath();
      ctx.arc(k.x, k.y, r, 0, Math.PI * 2);
      ctx.fillStyle = '#c6d8c2';
      ctx.fill();
    });
  }

  // --- helpers --------------------------------------------------------------

  function mode(arr) {
    const c = {}; let best = null, n = 0;
    arr.forEach(v => { const k = v || '∅'; c[k] = (c[k] || 0) + 1;
      if (c[k] > n) { n = c[k]; best = v; } });
    return best;
  }

  function setHint(t) {
    hint.textContent = t || '';
    hint.style.opacity = t ? 1 : 0;
  }

  function show(state) {
    intro.hidden = state !== 'intro';
    stage.hidden = state !== 'live';
    errorBox.hidden = state !== 'error';
    if (state === 'loading') { intro.hidden = false; startBtn.disabled = true;
      startBtn.textContent = 'Warming up the camera…'; }
  }

  function setLoading(text) {
    startBtn.disabled = true;
    startBtn.textContent = text;
  }

  function fail(err, phase) {
    running = false;
    const raw = ((err && (err.name + ' ' + err.message)) || '').toLowerCase();
    let msg;

    if (phase === 'model') {
      msg = 'The pose model couldn’t load. Check your internet connection and try again — ' +
            'the model downloads on first use. (' + (err && err.message ? err.message : 'unknown error') + ')';
    } else if (/denied|notallowed|permission/.test(raw)) {
      msg = 'Camera access was blocked. In Safari tap “aA” in the address bar → Website Settings → Camera → Allow, then reload.';
    } else if (/notfound|devicesnotfound|overconstrained/.test(raw)) {
      msg = 'No usable camera was found. Close any other app using the camera and try again.';
    } else if (/secure|https|notsupported/.test(raw) || !window.isSecureContext) {
      msg = 'The camera needs a secure connection. Open this page over https:// (or localhost).';
    } else if (/notreadable|trackstart|aborterror/.test(raw)) {
      msg = 'The camera is busy — another app may be using it. Close that app and try again.';
    } else {
      msg = 'Couldn’t start the camera. (' + (err && err.message ? err.message : 'unknown error') + ')';
    }
    errMsg.textContent = msg;
    show('error');
  }

  // --- wire up --------------------------------------------------------------
  startBtn.addEventListener('click', start);
  flipBtn.addEventListener('click', flip);
  retryBtn.addEventListener('click', () => { startBtn.disabled = false;
    startBtn.textContent = 'Start practice'; show('intro'); });

  if (voiceBtn) {
    if (!Voice.available()) {
      voiceBtn.style.display = 'none';
    } else {
      voiceBtn.addEventListener('click', () => {
        const on = !Voice.isEnabled();
        Voice.setEnabled(on);
        voiceBtn.setAttribute('aria-pressed', String(on));
        voiceBtn.textContent = on ? '🔊 Voice on' : '🔇 Voice off';
        if (on) lastPoseAnnounced = null; // re-announce the current pose
      });
    }
  }

  // voice picker (intro screen)
  function populateVoices() {
    if (!voiceSelect || !Voice.available()) return;
    const list = Voice.listVoices();
    if (!list.length) return;
    voiceSelect.innerHTML = '';
    list.forEach(v => {
      const opt = document.createElement('option');
      opt.value = v.uri;
      opt.textContent = v.name + (v.lang ? ' · ' + v.lang : '');
      if (v.selected) opt.selected = true;
      voiceSelect.appendChild(opt);
    });
    if (voiceSetting) voiceSetting.hidden = false;
  }
  if (voiceSelect && Voice.available()) {
    Voice.onReady(populateVoices);
    populateVoices();
    setTimeout(populateVoices, 400);   // iOS frequently loads voices late
    voiceSelect.addEventListener('focus', populateVoices);
    voiceSelect.addEventListener('change', () => {
      Voice.setVoice(voiceSelect.value);
      Voice.unlock();    // selecting is a user gesture — safe to speak
      Voice.preview();   // audition the chosen voice
    });
  } else if (voiceSetting) {
    voiceSetting.hidden = true;
  }

  // pause inference when the tab is hidden (saves battery during a pitch)
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) { running = false; Voice.cancel(); }
    else if (engine && stream && stage && !stage.hidden) { running = true; loop(); }
  });
})();
