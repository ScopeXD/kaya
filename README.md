# Posture Coach

Real-time yoga posture coaching that runs entirely on your phone. Prop the
camera where it can see you, step back, and move — the app reads your pose live,
tells you whether you're in alignment, and when you're not, it names the body
part to fix, how to fix it, and **why it matters**.

Built as an installable web app (PWA): it runs on iPhone in Safari today, and
"Add to Home Screen" launches it fullscreen like a native app — no App Store,
no install friction for a pitch demo.

---

## The five poses

| # | Pose | Sanskrit | What it checks |
|---|------|----------|----------------|
| 01 | Mountain | Tāḍāsana | Vertical stack · level hips · level shoulders |
| 02 | Forward Fold | Uttānāsana | Hip hinge over the feet · soft knees |
| 03 | Downward Dog | Adho Mukha Śvānāsana | Hips as the apex · arm–spine in one line |
| 04 | Warrior II | Vīrabhadrāsana II | Front knee ~90° over the ankle · tall torso · level arms |
| 05 | Tree | Vṛkṣāsana | Vertical standing leg · level pelvis · safe foot placement |

The app **auto-detects** which of the five you're in — no menus, no tapping.
Step into a pose and the coaching follows you.

---

## How the correction engine works

Four stages, all on-device:

1. **Pose estimation** — BlazePose Full (MediaPipe) finds 33 body landmarks per
   frame, each with a per-joint visibility score, in both screen space and
   metric 3D world coordinates. BlazePose was built and benchmarked specifically
   for yoga/fitness poses, and its 3D output makes joint angles read correctly
   even when a limb points toward the camera (a 90° knee bend that plain 2D
   would misread as straight).
2. **Adaptive filtering** — every landmark passes through a One-Euro filter,
   the adaptive low-pass filter used in production pose pipelines: it kills
   jitter when you hold still and raises its cutoff during fast movement so
   tracking doesn't lag.
3. **Recognition** — `classifyPose()` turns those keypoints into
   scale-invariant features (everything is normalised by torso length, so it
   works at any distance) and scores all five poses, picking the best match.
   Temporal voting across recent frames keeps the result steady instead of
   flickering.
4. **Correction** — for the recognised pose, `evaluatePose()` runs a set of
   anatomy-based geometric checks, with knee angles computed in 3D and every
   tolerance sized above the measurement noise floor of single-camera pose
   estimation (roughly 10–15° on joint angles), so the app corrects your body,
   not the sensor's noise. Each check knows the **body part**, the
   **fix**, and the **reason**. For example, in Warrior II:

   > **Front knee ·** Draw the knee back so it stacks over the ankle, not past the toes.
   > *Why: a knee that travels past the ankle turns the joint into a lever and strains the ligaments.*

The screen shows an overall alignment score, the single most important fix
right now, the reason behind it, and a checklist of every point being watched.

### Spoken coaching & modifications

The app also **speaks**, like a teacher walking the room. When it sees a stable
problem it says the body part, how to adjust it, and why it matters — then waits.
If you keep struggling with the same thing, it escalates to an **anatomy-based
easier variation** ("if that feels like a lot, here's an easier way…") spoken and
shown on screen — bent knees and blocks in a fold, a shorter Warrior II stance, a
wall for Tree. When you come into alignment it affirms and reminds you to breathe.
Speech is on-device (Web Speech API), throttled so it coaches rather than
chatters, and can be muted with the on-screen toggle. Before you start, the
intro screen offers a **voice picker** — choose from the device's installed
voices, hear each one as you select it, and your choice is remembered for next
time. (Available voices come from the device, so test on your demo phone.)

All of the recognition and correction logic lives in **`js/poses.js`** as a
pure, framework-free module — which means it's unit-tested off the camera.

---

## Running it

**Locally**

```bash
node server.js        # serves http://localhost:3000
```

Open `http://localhost:3000` in a browser and allow camera access. (A local
server is required — browsers block the camera on `file://`.)

**On your iPhone (same Wi-Fi)**

1. Find your computer's local IP (e.g. `192.168.1.42`).
2. On the phone, visit `http://192.168.1.42:3000`.
   iOS may require a secure origin for the camera; if so, use the deploy step
   below, which gives you HTTPS for free.

**Deploy for the pitch (recommended)**

Push this folder to a GitHub repo and enable **GitHub Pages** (Settings →
Pages → deploy from the `main` branch). GitHub Pages serves over HTTPS, which is
exactly what the camera needs. Your repo URL becomes a live demo you can open on
any phone — and "Add to Home Screen" turns it into an app icon.

---

## Tests

```bash
node test/engine.test.js
```

The harness builds synthetic skeletons for all five poses and verifies that each
is classified correctly, that well-aligned bodies score near 100%, that a
deliberately broken pose scores lower with the correct top fix, and that empty
input degrades gracefully.

---

## Project structure

```
index.html        app shell + PWA meta
css/styles.css    interface
js/poses.js       recognition + correction engine + modifications (pure, testable)
js/filter.js      One-Euro adaptive keypoint filtering
js/voice.js       on-device spoken coaching
js/app.js         camera, MoveNet, detection loop, HUD, narration
test/engine.test.js   synthetic-skeleton tests
server.js         zero-dependency local server (:3000)
manifest.json     home-screen install
sw.js             app-shell cache
assets/           app icons
```

---

## Privacy

Every frame is processed on-device. Nothing from the camera is uploaded, stored,
or sent anywhere.

## Notes & limitations

- Best with the full body in frame and reasonable lighting.
- A single 2D camera can't read depth or spinal curvature, so the checks focus
  on alignment that a front-on camera can measure reliably.
- Roadmap: more poses, a rep/hold timer, a breath guide tied to the alignment
  ring, a choice of instructor voices, and session history.
