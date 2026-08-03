/* =============================================================================
 * Posture Coach — voice
 * On-device speech (Web Speech API) so the app can coach out loud like a real
 * instructor. Nothing is sent anywhere. Includes the iOS "unlock on gesture"
 * dance and de-duplication so it speaks when it matters, not every frame.
 * ========================================================================== */
window.Voice = (function () {
  'use strict';

  const synth = window.speechSynthesis || null;
  let enabled = true;
  let voice = null;
  let unlocked = false;
  let lastText = '', lastAt = 0;
  let manual = false;            // has the user explicitly chosen a voice?
  const readyCbs = [];
  const STORE_KEY = 'pc_voice_uri';

  const safeGet = (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } };
  const safeSet = (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } };

  function englishVoices() {
    if (!synth) return [];
    const vs = synth.getVoices().filter(v => /^en(-|_|$)/i.test(v.lang));
    return vs.length ? vs : synth.getVoices();   // fall back to all if none tagged en
  }

  function notifyReady() { readyCbs.forEach(cb => { try { cb(); } catch (e) {} }); }

  function pickVoice() {
    if (!synth) return;
    const vs = synth.getVoices();
    if (!vs.length) return;
    // restore a saved choice across sessions
    const saved = safeGet(STORE_KEY);
    if (saved) {
      const m = vs.find(v => v.voiceURI === saved);
      if (m) { voice = m; manual = true; return; }
    }
    if (manual && voice) return;   // keep an in-session manual pick
    // Otherwise prefer warm, natural English voices where the platform offers them.
    const pref = ['Samantha', 'Karen', 'Moira', 'Daniel',
      'Google US English', 'Google UK English Female', 'Natural', 'Siri'];
    for (const name of pref) {
      const v = vs.find(v => v.name && v.name.includes(name));
      if (v) { voice = v; return; }
    }
    voice = vs.find(v => /^en[-_]/i.test(v.lang)) || vs[0];
  }
  if (synth) {
    pickVoice();
    synth.onvoiceschanged = () => { pickVoice(); notifyReady(); };
  }

  // The picker UI registers here; fires now if voices are already loaded, and
  // again whenever the platform finishes loading them.
  function onReady(cb) { readyCbs.push(cb); if (englishVoices().length) cb(); }

  function listVoices() {
    const cur = voice ? voice.voiceURI : null;
    return englishVoices().map(v => ({
      uri: v.voiceURI, name: v.name, lang: v.lang, selected: v.voiceURI === cur
    }));
  }

  function setVoice(uri) {
    if (!synth) return;
    const v = synth.getVoices().find(x => x.voiceURI === uri);
    if (v) { voice = v; manual = true; safeSet(STORE_KEY, uri); }
  }

  function currentVoiceName() { return voice ? voice.name : null; }

  // Speak a short sample in the current voice so the user can audition it.
  function preview(text) {
    if (!synth || !enabled) return;
    synth.cancel();
    const u = new SpeechSynthesisUtterance(
      text || 'This is your alignment coach. Let’s find your balance.');
    if (voice) u.voice = voice;
    u.rate = 0.95; u.pitch = 1.0; u.volume = 1;
    synth.speak(u);
    lastText = ''; lastAt = 0;   // don't let a preview suppress the next real cue
  }

  // iOS only allows speech that originates from a user gesture; calling this
  // from the Start button "unlocks" later spoken cues.
  function unlock() {
    if (!synth || unlocked) return;
    try {
      const u = new SpeechSynthesisUtterance(' ');
      u.volume = 0;
      synth.speak(u);
    } catch (e) { /* no-op */ }
    unlocked = true;
  }

  function speak(text, opts) {
    opts = opts || {};
    if (!enabled || !synth || !text) return;
    const now = Date.now();
    // don't repeat the very same line within a short window
    if (text === lastText && now - lastAt < (opts.minGap == null ? 4500 : opts.minGap)) return;
    // by default a new cue interrupts; affirmations wait their turn
    if (opts.interrupt !== false) synth.cancel();
    else if (synth.speaking) return;

    const u = new SpeechSynthesisUtterance(text);
    if (voice) u.voice = voice;
    u.rate = opts.rate || 0.95;   // a touch slow, like a calm teacher
    u.pitch = opts.pitch || 1.0;
    u.volume = 1;
    synth.speak(u);
    lastText = text; lastAt = now;
  }

  function cancel() { if (synth) synth.cancel(); }
  function setEnabled(v) { enabled = !!v; if (!enabled) cancel(); }
  function isEnabled() { return enabled; }
  function available() { return !!synth; }

  return { unlock, speak, cancel, setEnabled, isEnabled, available,
    onReady, listVoices, setVoice, currentVoiceName, preview };
})();
