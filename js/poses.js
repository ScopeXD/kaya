/* =============================================================================
 * Posture Coach — pose engine
 * -----------------------------------------------------------------------------
 * Pure, framework-free logic for:
 *   1. classifyPose()  -> which of the 5 poses the body is currently making
 *   2. evaluatePose()  -> is the pose anatomically correct, and if not, which
 *                         body part to fix, how to fix it, and why it matters.
 *
 * All math is scale-invariant (normalised by torso length) so it works at any
 * distance from the camera. Keypoints use MoveNet pixel coordinates where x
 * grows to the right and y grows DOWNWARD (so "up" = smaller y).
 *
 * This file runs unchanged in the browser (window.PoseEngine) and in Node
 * (module.exports), so the logic can be unit-tested off the camera.
 * ========================================================================== */
(function (global) {
  'use strict';

  /* ---- keypoint plumbing ------------------------------------------------- */

  const KP_NAMES = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
  ];

  // Accept MoveNet output (array of {x,y,score,name?}) -> name->point map.
  function toMap(keypoints) {
    const m = {};
    if (!Array.isArray(keypoints)) return m;
    keypoints.forEach((kp, i) => {
      const name = kp.name || KP_NAMES[i];
      if (name) m[name] = { x: kp.x, y: kp.y, score: kp.score == null ? 1 : kp.score };
    });
    return m;
  }

  /* ---- geometry helpers -------------------------------------------------- */

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

  // Linear 0..1 ramp; supports descending ranges (lo > hi).
  function ramp(v, lo, hi) {
    if (lo === hi) return v >= lo ? 1 : 0;
    return clamp((v - lo) / (hi - lo), 0, 1);
  }

  function mid(a, b) {
    if (a && b) return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
    return a || b || null;
  }

  // Orientation of a segment relative to horizontal, 0..90.
  // 90 = perfectly vertical, 0 = perfectly horizontal. Direction-agnostic.
  function lineAngleDeg(p1, p2) {
    const dx = Math.abs(p2.x - p1.x);
    const dy = Math.abs(p2.y - p1.y);
    return Math.atan2(dy, dx) * 180 / Math.PI;
  }

  // Interior angle (degrees) at vertex b for the path a-b-c. 180 = straight.
  function angleAt(a, b, c) {
    const v1 = { x: a.x - b.x, y: a.y - b.y };
    const v2 = { x: c.x - b.x, y: c.y - b.y };
    const d = (Math.hypot(v1.x, v1.y) * Math.hypot(v2.x, v2.y)) || 1e-6;
    const cos = clamp((v1.x * v2.x + v1.y * v2.y) / d, -1, 1);
    return Math.acos(cos) * 180 / Math.PI;
  }

  // Same, in 3D — used when the model provides metric world landmarks, which
  // makes joint angles viewpoint-independent (a knee bend reads correctly even
  // when the camera sees the limb foreshortened).
  function angle3At(a, b, c) {
    const v1 = { x: a.x - b.x, y: a.y - b.y, z: (a.z || 0) - (b.z || 0) };
    const v2 = { x: c.x - b.x, y: c.y - b.y, z: (c.z || 0) - (b.z || 0) };
    const d = (Math.hypot(v1.x, v1.y, v1.z) * Math.hypot(v2.x, v2.y, v2.z)) || 1e-6;
    const cos = clamp((v1.x * v2.x + v1.y * v2.y + v1.z * v2.z) / d, -1, 1);
    return Math.acos(cos) * 180 / Math.PI;
  }

  function pt(M, name, minScore) {
    const p = M[name];
    return p && p.score >= minScore ? p : null;
  }

  /* ---- feature extraction ------------------------------------------------ */
  // Returns a normalised feature bundle, or null if the core torso is unseen.

  function extractFeatures(M, minScore, W) {
    const lSh = pt(M, 'left_shoulder', minScore);
    const rSh = pt(M, 'right_shoulder', minScore);
    const lHip = pt(M, 'left_hip', minScore);
    const rHip = pt(M, 'right_hip', minScore);

    const shMid = mid(lSh, rSh);
    const hipMid = mid(lHip, rHip);
    if (!shMid || !hipMid) return null; // can't reason without a torso

    const lKnee = pt(M, 'left_knee', minScore);
    const rKnee = pt(M, 'right_knee', minScore);
    const lAnk = pt(M, 'left_ankle', minScore);
    const rAnk = pt(M, 'right_ankle', minScore);
    const lWr = pt(M, 'left_wrist', minScore);
    const rWr = pt(M, 'right_wrist', minScore);

    const ankMid = mid(lAnk, rAnk);
    const wrMid = mid(lWr, rWr);

    // Scale unit: torso length, with a sane floor.
    const torso = Math.max(dist(shMid, hipMid), 1e-3);
    const shoulderW = (lSh && rSh) ? Math.max(dist(lSh, rSh), 1e-3) : torso;

    const f = {
      M, minScore, torso, shoulderW,
      shMid, hipMid, ankMid, wrMid,
      lSh, rSh, lHip, rHip, lKnee, rKnee, lAnk, rAnk, lWr, rWr,
      // torso vertical-ness: 90 upright, 0 horizontal
      torsoVert: lineAngleDeg(shMid, hipMid),
      // shoulders below hips => folded / inverted upper body
      inverted: shMid.y > hipMid.y,
      // is the pelvis the highest point of the body?
      hipApex: ankMid ? (hipMid.y < shMid.y && hipMid.y < ankMid.y) : (hipMid.y < shMid.y)
    };

    f.legVert = ankMid ? lineAngleDeg(hipMid, ankMid) : 90;
    f.kneeL = (lHip && lKnee && lAnk) ? angleAt(lHip, lKnee, lAnk) : null;
    f.kneeR = (rHip && rKnee && rAnk) ? angleAt(rHip, rKnee, rAnk) : null;

    // If metric 3D world landmarks are supplied (BlazePose), prefer them for
    // joint angles — they don't distort when the camera sees a limb at an angle.
    if (W) {
      const wl = (n) => W[n];
      if (wl('left_hip') && wl('left_knee') && wl('left_ankle'))
        f.kneeL = angle3At(wl('left_hip'), wl('left_knee'), wl('left_ankle'));
      if (wl('right_hip') && wl('right_knee') && wl('right_ankle'))
        f.kneeR = angle3At(wl('right_hip'), wl('right_knee'), wl('right_ankle'));
    }

    // hands planted forward of the feet (down dog) vs hanging by them (fold)
    f.handsFeetSpread = (wrMid && ankMid)
      ? Math.abs(wrMid.x - ankMid.x) / torso : 0;

    // stance width, normalised
    f.stanceN = (lAnk && rAnk) ? Math.abs(lAnk.x - rAnk.x) / torso : 0;

    // one foot clearly lifted (tree): height gap between ankles
    if (lAnk && rAnk) {
      f.ankleGapN = Math.abs(lAnk.y - rAnk.y) / torso;
      f.liftedAnkle = lAnk.y < rAnk.y ? lAnk : rAnk;  // higher on screen
      f.standAnkle = lAnk.y < rAnk.y ? rAnk : lAnk;
    } else {
      f.ankleGapN = 0; f.liftedAnkle = null; f.standAnkle = ankMid;
    }

    // arms reaching out level (warrior II)
    if (lWr && rWr) {
      f.armSpanN = Math.abs(lWr.x - rWr.x) / f.shoulderW;
      f.wristShoulderDy = (Math.abs(lWr.y - shMid.y) + Math.abs(rWr.y - shMid.y))
        / 2 / torso;
    } else {
      f.armSpanN = 0; f.wristShoulderDy = 1;
    }
    return f;
  }

  /* ---- classifier -------------------------------------------------------- */
  // Soft scores 0..1 per pose; highest wins. Tolerant by design.

  function classifyPose(keypoints, opts) {
    opts = opts || {};
    const minScore = opts.minScore == null ? 0.4 : opts.minScore;
    const M = toMap(keypoints);
    const W = opts.world ? toMap(opts.world) : null;
    const f = extractFeatures(M, minScore, W);

    if (!f) {
      return { pose: null, confidence: 0, scores: {},
        reason: 'Step back until your head, hands and feet are all in frame.' };
    }

    const s = { mountain: 0, forward_fold: 0, downward_dog: 0, warrior_ii: 0, tree: 0 };

    if (f.inverted) {
      // Folded family: forward fold vs downward dog.
      // Separated by where the hands are (ahead of the feet = dog) and whether
      // the legs are vertical (standing fold) or angled (dog).
      s.downward_dog =
          ramp(f.handsFeetSpread, 0.6, 1.2)   // hands well ahead of feet
        * ramp(f.legVert, 82, 50)             // legs angled, not vertical
        * (f.hipApex ? 1 : 0.6);
      s.forward_fold =
          ramp(f.handsFeetSpread, 0.9, 0.35)  // hands near the feet
        * ramp(f.legVert, 55, 82);            // legs vertical (standing)
    } else {
      // Upright family: tree vs warrior II vs mountain.
      const upright = ramp(f.torsoVert, 55, 80);

      // Tree — one foot lifted up the standing leg.
      s.tree = upright * ramp(f.ankleGapN, 0.5, 1.1);

      // Warrior II — wide stance, a clearly bent knee, arms reaching out.
      const bentKnee = Math.min(
        f.kneeL == null ? 180 : f.kneeL,
        f.kneeR == null ? 180 : f.kneeR
      );
      s.warrior_ii = upright
        * ramp(f.stanceN, 0.7, 1.3)
        * ramp(bentKnee, 150, 100)            // one knee bent toward 90
        * (0.4 + 0.6 * ramp(f.armSpanN, 1.8, 2.6)); // arms out (soft)

      // Mountain — quiet upright stance, narrow, legs straight, arms not flung out.
      const straightLegs = ramp(
        Math.min(f.kneeL == null ? 180 : f.kneeL, f.kneeR == null ? 180 : f.kneeR),
        150, 172);
      s.mountain = upright
        * ramp(f.stanceN, 0.9, 0.35)          // narrow stance
        * straightLegs
        * ramp(f.ankleGapN, 0.5, 0.15)        // both feet grounded
        * ramp(f.armSpanN, 2.4, 1.4);         // arms not extended sideways
    }

    let best = null, bestScore = 0;
    for (const k in s) if (s[k] > bestScore) { bestScore = s[k]; best = k; }

    if (!best || bestScore < 0.18) {
      return { pose: null, confidence: 0, scores: s,
        reason: 'Move into one of the five poses to begin.' };
    }
    return { pose: best, confidence: Math.round(bestScore * 100) / 100, scores: s };
  }

  /* ---- correction engine ------------------------------------------------- */
  // Each evaluator returns { accuracy 0..100, checks:[{part,ok,fix,why}], summary }
  // "checks" are ordered most-important-first so the UI can surface check[0].

  function result(checks) {
    const weightOk = checks.reduce((a, c) => a + (c.weight || 1) * (c.ok ? 1 : 0), 0);
    const weightAll = checks.reduce((a, c) => a + (c.weight || 1), 0) || 1;
    const accuracy = Math.round(100 * weightOk / weightAll);
    const failing = checks.filter(c => !c.ok);
    return { accuracy, checks, failing, aligned: failing.length === 0 };
  }

  const EVALUATORS = {

    mountain(f) {
      const checks = [];
      // vertical stack: ankle -> shoulder line should be near-vertical
      if (f.ankMid) {
        const stack = lineAngleDeg(f.ankMid, f.shMid);
        checks.push({
          part: 'Whole body', weight: 2, ok: stack >= 80,
          fix: 'Stack your shoulders back over your hips and ankles into one line.',
          why: 'A single vertical column lets your skeleton hold you up, instead of your back and shoulders straining to.',
          adjust: 'If standing tall is tiring, set your back against a wall and bring your heels, hips and shoulders to touch it.'
        });
      }
      if (f.lHip && f.rHip) {
        const level = Math.abs(f.lHip.y - f.rHip.y) / f.torso;
        checks.push({
          part: 'Hips', ok: level <= 0.15,
          fix: 'Level your hips — gently drop the higher side until they match.',
          why: 'An uneven pelvis tilts the spine and feeds a one-sided pull into your posture over time.'
        });
      }
      if (f.lSh && f.rSh) {
        const level = Math.abs(f.lSh.y - f.rSh.y) / f.torso;
        checks.push({
          part: 'Shoulders', ok: level <= 0.15,
          fix: 'Even out your shoulders — relax the raised one down.',
          why: 'Level shoulders keep the neck and upper spine free of lopsided tension.'
        });
      }
      return result(checks);
    },

    forward_fold(f) {
      const checks = [];
      // hip hinge: hips stacked over ankles (not sitting back / not far forward)
      if (f.ankMid) {
        const offset = Math.abs(f.hipMid.x - f.ankMid.x) / f.torso;
        checks.push({
          part: 'Hips', weight: 2, ok: offset <= 0.32,
          fix: 'Tip your pelvis forward over your feet — hinge from the hip joints, not the waist.',
          why: 'Folding from the hips keeps the spine long; bending from the waist loads the lower-back discs.',
          adjust: 'Bend your knees as much as you need and rest your hands on your shins or two blocks — keep the fold coming from your hips, not your back.'
        });
      }
      // knees: a micro-bend, never locked/hyperextended
      const knee = Math.max(f.kneeL == null ? 0 : f.kneeL, f.kneeR == null ? 0 : f.kneeR);
      if (knee > 0) {
        checks.push({
          part: 'Knees', ok: knee <= 178,
          fix: 'Soften your knees a touch — keep a micro-bend.',
          why: 'A small bend protects the hamstring attachments and lets the pelvis tip freely instead of the spine rounding.',
          adjust: 'You only need to unlock the knees a few degrees — there is no need to bend them deeply.'
        });
      }
      return result(checks);
    },

    downward_dog(f) {
      const checks = [];
      // hips are the apex (inverted V)
      checks.push({
        part: 'Hips', weight: 2, ok: !!f.hipApex,
        fix: 'Lift your hips up and back so they become the highest point.',
        why: 'Hips as the apex create the inverted-V that lengthens the spine and shares the load between arms and legs.',
        adjust: 'Bend your knees generously and lift your heels off the floor — that floats the hips up and back without needing long hamstrings.'
      });
      // arm–spine one long line: shoulder sits on the wrist->hip line
      if (f.lWr || f.rWr) {
        const wr = f.wrMid || f.lWr || f.rWr;
        const line = angleAt(wr, f.shMid, f.hipMid);
        checks.push({
          part: 'Shoulders', ok: line >= 150,
          fix: 'Reach your hips away from your hands so arms and spine form one straight line.',
          why: 'When the shoulders sag below that line the weight drops into the shoulder joints instead of lengthening the back.',
          adjust: 'Walk your hands a little further forward and keep the knees bent, so the spine can lengthen before you work on straightening the legs.'
        });
      }
      return result(checks);
    },

    warrior_ii(f) {
      const checks = [];
      // identify front (bent) leg
      const kL = f.kneeL, kR = f.kneeR;
      let frontKnee = null, frontKpt = null, frontAnk = null;
      if (kL != null && (kR == null || kL <= kR)) { frontKnee = kL; frontKpt = f.lKnee; frontAnk = f.lAnk; }
      else if (kR != null) { frontKnee = kR; frontKpt = f.rKnee; frontAnk = f.rAnk; }

      if (frontKnee != null) {
        checks.push({
          part: 'Front knee', weight: 2, ok: frontKnee >= 80 && frontKnee <= 120,
          fix: frontKnee > 120
            ? 'Bend your front knee deeper, toward a right angle over the ankle.'
            : 'Ease up slightly — open the front knee back toward 90°.',
          why: 'A front knee near 90° lets your thigh carry the load; too straight wastes the pose, too deep crowds the joint.',
          adjust: 'Shorten your stance — step your feet a little closer together so the front shin can rise vertical without strain.'
        });
        if (frontKpt && frontAnk) {
          const over = Math.abs(frontKpt.x - frontAnk.x) / f.torso;
          checks.push({
            part: 'Front knee tracking', ok: over <= 0.26,
            fix: 'Draw the knee back so it stacks directly over the ankle, not past the toes.',
            why: 'A knee that travels past the ankle turns the joint into a lever and strains the ligaments.',
            adjust: 'Step the front foot forward a little to lengthen the gap, then the knee can settle back over the ankle.'
          });
        }
      }
      // torso upright over the pelvis
      checks.push({
        part: 'Torso', ok: f.torsoVert >= 70,
        fix: 'Lift your torso upright over your hips — resist leaning out over the front thigh.',
        why: 'An upright torso keeps the work in the legs; leaning forward shifts the strain into the lower back.',
        adjust: 'Rest your back hand lightly on your hip to help stack the torso upright until it feels steady.'
      });
      // arms level with the floor
      if (f.lWr && f.rWr) {
        checks.push({
          part: 'Arms', ok: f.wristShoulderDy <= 0.22 && f.armSpanN >= 1.9,
          fix: 'Reach the arms long and level, at shoulder height, front and back.',
          why: 'Arms level at shoulder height settle the shoulders down and keep the chest open.'
        });
      }
      return result(checks);
    },

    tree(f) {
      const checks = [];
      // standing leg vertical
      if (f.standAnkle) {
        const standHip = (f.standAnkle === f.lAnk) ? f.lHip : f.rHip;
        if (standHip) {
          const v = lineAngleDeg(f.standAnkle, standHip);
          checks.push({
            part: 'Standing leg', weight: 2, ok: v >= 76,
            fix: 'Stack your hips and shoulders over the standing foot.',
            why: 'A vertical standing leg gives you a stable base; leaning off it makes you wobble and overworks the outer hip.',
            adjust: 'Keep a wall or chair at your side for a fingertip of support — there is no shame in it, and balance grows from there.'
          });
        }
      }
      // pelvis level
      if (f.lHip && f.rHip) {
        const level = Math.abs(f.lHip.y - f.rHip.y) / f.torso;
        checks.push({
          part: 'Hips', ok: level <= 0.20,
          fix: 'Level your hips — don’t let the lifted-leg side hike up.',
          why: 'A level pelvis keeps the spine neutral and your weight centred over the standing foot.',
          adjust: 'Lower the lifted foot down to your calf — pressing it high onto the thigh is what makes the pelvis hike up.'
        });
      }
      // lifted foot not pressing into the knee joint
      if (f.liftedAnkle) {
        const standKnee = (f.standAnkle === f.lAnk) ? f.rKnee : f.lKnee;
        if (standKnee) {
          const nearKnee = Math.abs(f.liftedAnkle.y - standKnee.y) / f.torso;
          checks.push({
            part: 'Lifted foot', ok: nearKnee >= 0.18,
            fix: 'Slide the foot above or below the knee — onto the thigh or the calf.',
            why: 'Pressing into the side of the knee strains a joint that isn’t built to take sideways force.',
            adjust: 'Set the sole flat against your calf, below the knee, or rest the toes on the floor like a kickstand.'
          });
        }
      }
      // torso upright
      checks.push({
        part: 'Torso', ok: f.torsoVert >= 75,
        fix: 'Lengthen up tall — crown reaching to the ceiling.',
        why: 'An upright spine keeps your centre of mass over the base so balance costs less effort.',
        adjust: 'Fix your eyes on one still point ahead of you — a steady gaze quietly steadies the whole pose.'
      });
      return result(checks);
    }
  };

  function evaluatePose(poseId, keypoints, opts) {
    opts = opts || {};
    const minScore = opts.minScore == null ? 0.4 : opts.minScore;
    const M = toMap(keypoints);
    const W = opts.world ? toMap(opts.world) : null;
    const f = extractFeatures(M, minScore, W);
    if (!f || !EVALUATORS[poseId]) {
      return { accuracy: 0, checks: [], failing: [], aligned: false,
        summary: 'Get your whole body in frame to receive feedback.' };
    }
    const r = EVALUATORS[poseId](f);
    r.summary = r.aligned
      ? POSES[poseId].alignedCue
      : r.failing[0].fix;
    return r;
  }

  /* ---- pose catalogue ---------------------------------------------------- */

  const POSES = {
    mountain: {
      id: 'mountain', name: 'Mountain', sanskrit: 'Tāḍāsana',
      cue: 'Stand tall — one vertical line from ankles to crown.',
      alignedCue: 'Grounded and stacked. This is your reference posture.'
    },
    forward_fold: {
      id: 'forward_fold', name: 'Forward Fold', sanskrit: 'Uttānāsana',
      cue: 'Hinge from the hips and let the spine lengthen down.',
      alignedCue: 'Clean hip hinge — spine long, weight forward.'
    },
    downward_dog: {
      id: 'downward_dog', name: 'Downward Dog', sanskrit: 'Adho Mukha Śvānāsana',
      cue: 'Hips high and back — make an inverted V.',
      alignedCue: 'Strong inverted V — arms and spine in one line.'
    },
    warrior_ii: {
      id: 'warrior_ii', name: 'Warrior II', sanskrit: 'Vīrabhadrāsana II',
      cue: 'Front knee over ankle, torso tall, arms reaching wide.',
      alignedCue: 'Solid base — knee stacked, torso tall, arms level.'
    },
    tree: {
      id: 'tree', name: 'Tree', sanskrit: 'Vṛkṣāsana',
      cue: 'Root through the standing foot, hips level, grow tall.',
      alignedCue: 'Steady and rooted — standing leg strong, hips level.'
    }
  };

  const SKELETON = [
    ['left_shoulder', 'right_shoulder'], ['left_shoulder', 'left_elbow'],
    ['left_elbow', 'left_wrist'], ['right_shoulder', 'right_elbow'],
    ['right_elbow', 'right_wrist'], ['left_shoulder', 'left_hip'],
    ['right_shoulder', 'right_hip'], ['left_hip', 'right_hip'],
    ['left_hip', 'left_knee'], ['left_knee', 'left_ankle'],
    ['right_hip', 'right_knee'], ['right_knee', 'right_ankle'],
    // feet (BlazePose provides these; drawn only when present)
    ['left_ankle', 'left_heel'], ['left_heel', 'left_foot_index'],
    ['left_ankle', 'left_foot_index'],
    ['right_ankle', 'right_heel'], ['right_heel', 'right_foot_index'],
    ['right_ankle', 'right_foot_index']
  ];

  const api = {
    KP_NAMES, SKELETON, POSES,
    toMap, extractFeatures, classifyPose, evaluatePose,
    _helpers: { dist, mid, lineAngleDeg, angleAt, angle3At, ramp, clamp }
  };

  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else global.PoseEngine = api;

})(typeof window !== 'undefined' ? window : globalThis);
