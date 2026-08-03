/* Synthetic-skeleton tests for the pose engine.
 * Run: node test/engine.test.js
 * Builds fabricated MoveNet keypoints for each pose (pixel space, y grows down)
 * and checks that classification + correction behave sensibly off-camera. */
const E = require('../js/poses.js');

function kp(map) {
  // map: {name:[x,y]} -> MoveNet-style array with full score
  return E.KP_NAMES.map(name => {
    const p = map[name];
    return p ? { name, x: p[0], y: p[1], score: 0.9 }
             : { name, x: 0, y: 0, score: 0 };
  });
}

const POSES = {
  mountain: {
    nose: [320, 80], left_eye: [312, 76], right_eye: [328, 76],
    left_ear: [302, 82], right_ear: [338, 82],
    left_shoulder: [290, 140], right_shoulder: [350, 140],
    left_elbow: [286, 210], right_elbow: [354, 210],
    left_wrist: [284, 280], right_wrist: [356, 280],
    left_hip: [300, 260], right_hip: [340, 260],
    left_knee: [302, 360], right_knee: [338, 360],
    left_ankle: [304, 452], right_ankle: [336, 452]
  },
  forward_fold: {
    nose: [320, 420],
    left_shoulder: [305, 330], right_shoulder: [335, 330],
    left_elbow: [305, 385], right_elbow: [335, 385],
    left_wrist: [307, 442], right_wrist: [333, 442],
    left_hip: [302, 250], right_hip: [338, 250],
    left_knee: [320, 352], right_knee: [322, 352],
    left_ankle: [305, 452], right_ankle: [335, 452]
  },
  downward_dog: {
    nose: [250, 360],
    left_shoulder: [240, 300], right_shoulder: [262, 300],
    left_elbow: [216, 365], right_elbow: [236, 365],
    left_wrist: [190, 430], right_wrist: [212, 430],
    left_hip: [312, 182], right_hip: [330, 182],
    left_knee: [372, 312], right_knee: [392, 312],
    left_ankle: [432, 442], right_ankle: [452, 442]
  },
  warrior_ii: {
    nose: [320, 96],
    left_shoulder: [250, 160], right_shoulder: [390, 160],
    left_elbow: [195, 160], right_elbow: [445, 160],
    left_wrist: [140, 160], right_wrist: [500, 160],
    left_hip: [330, 330], right_hip: [358, 300],
    left_knee: [215, 380], right_knee: [415, 385],
    left_ankle: [225, 478], right_ankle: [470, 470]
  },
  tree: {
    nose: [320, 90],
    left_shoulder: [300, 150], right_shoulder: [340, 150],
    left_elbow: [300, 195], right_elbow: [340, 195],
    left_wrist: [315, 205], right_wrist: [325, 205],
    left_hip: [305, 270], right_hip: [335, 270],
    left_knee: [307, 370], right_knee: [382, 300],
    left_ankle: [309, 465], right_ankle: [330, 332]
  }
};

let pass = 0, fail = 0;
function check(cond, msg) {
  if (cond) { pass++; console.log('  ✓ ' + msg); }
  else { fail++; console.log('  ✗ ' + msg); }
}

console.log('\n=== CLASSIFICATION ===');
for (const id in POSES) {
  const res = E.classifyPose(kp(POSES[id]), { minScore: 0.4 });
  console.log(`\n[${id}] -> ${res.pose} (conf ${res.confidence})`);
  console.log('   scores: ' + JSON.stringify(
    Object.fromEntries(Object.entries(res.scores).map(([k, v]) => [k, +v.toFixed(2)]))));
  check(res.pose === id, `classified as ${id}`);
}

console.log('\n\n=== CORRECTION (well-aligned skeletons) ===');
for (const id in POSES) {
  const ev = E.evaluatePose(id, kp(POSES[id]), { minScore: 0.4 });
  console.log(`\n[${id}] accuracy ${ev.accuracy}%  aligned=${ev.aligned}`);
  console.log('   summary: ' + ev.summary);
  ev.checks.forEach(c =>
    console.log(`     ${c.ok ? 'OK ' : 'FIX'} · ${c.part}${c.ok ? '' : ' — ' + c.fix}`));
  check(ev.accuracy >= 60, `${id} reaches a reasonable accuracy when roughly correct`);
}

console.log('\n\n=== CORRECTION (deliberately broken) ===');
// Warrior II with the torso collapsed forward + arms dropped -> accuracy must fall.
const badW2 = JSON.parse(JSON.stringify(POSES.warrior_ii));
badW2.left_shoulder = [300, 320]; badW2.right_shoulder = [340, 300]; // torso folds down
badW2.left_wrist = [300, 380]; badW2.right_wrist = [360, 360];       // arms dropped
badW2.left_elbow = [300, 350]; badW2.right_elbow = [350, 330];
const good = E.evaluatePose('warrior_ii', kp(POSES.warrior_ii), { minScore: 0.4 });
const bad = E.evaluatePose('warrior_ii', kp(badW2), { minScore: 0.4 });
console.log(`   good=${good.accuracy}%  bad=${bad.accuracy}%`);
console.log('   bad top fix: ' + bad.summary);
check(bad.accuracy < good.accuracy, 'broken Warrior II scores lower than aligned one');

console.log('\n\n=== EDGE CASES ===');
const empty = E.classifyPose([], { minScore: 0.4 });
check(empty.pose === null && /step back|move into/i.test(empty.reason || ''),
  'empty input returns a graceful prompt, no crash');

console.log(`\n\nRESULT: ${pass} passed, ${fail} failed\n`);
process.exit(fail ? 1 : 0);
