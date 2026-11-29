/* Pure playback-time scene model, shared by p5 and the Node tests. */
(function (root) {
  'use strict';
  const rand = n => {const x = Math.sin(n * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x);};
  function upperBound(events, time) {
    let lo = 0, hi = events.length;
    while (lo < hi) {const mid = (lo + hi) >>> 1; if (events[mid].time_seconds <= time) lo = mid + 1; else hi = mid;}
    return lo;
  }
  function emotionAt(samples, time, preview) {
    if (!samples.length) return preview;
    const i = upperBound(samples, time) - 1;
    if (i < 0) return samples[0];
    if (i === samples.length - 1) return samples[i];
    const a = samples[i], b = samples[i + 1];
    const t = (time - a.time_seconds) / (b.time_seconds - a.time_seconds);
    return {valence: a.valence + (b.valence - a.valence) * t, arousal: a.arousal + (b.arousal - a.arousal) * t};
  }
  // Average the continuous score timeline over a trailing window. This is a pure
  // function of playback time, so seeking reconstructs the same color immediately.
  function smoothEmotionAt(samples, time, preview, seconds = 2.5) {
    if (!samples.length || seconds <= 0) return emotionAt(samples, time, preview);
    const start = time - seconds;
    let previous = emotionAt(samples, start, preview), previousTime = start;
    let valence = 0, arousal = 0;
    const end = upperBound(samples, time);
    for (let i = upperBound(samples, start); i < end; i++) {
      const next = samples[i], dt = next.time_seconds - previousTime;
      valence += (previous.valence + next.valence) * .5 * dt;
      arousal += (previous.arousal + next.arousal) * .5 * dt;
      previous = next; previousTime = next.time_seconds;
    }
    const last = emotionAt(samples, time, preview), dt = time - previousTime;
    return {valence: (valence + (previous.valence + last.valence) * .5 * dt) / seconds,
      arousal: (arousal + (previous.arousal + last.arousal) * .5 * dt) / seconds};
  }
  function rgbToHsl(rgb) {
    const [r,g,b] = rgb.map(x => x / 255), hi = Math.max(r,g,b), lo = Math.min(r,g,b);
    const d = hi - lo, light = (hi + lo) / 2;
    if (!d) return [0, 0, light];
    let hue = hi === r ? (g-b)/d : hi === g ? (b-r)/d + 2 : (r-g)/d + 4;
    return [((hue * 60) % 360 + 360) % 360, d / (1 - Math.abs(2*light-1)), light];
  }
  function hslToRgb([h,s,l]) {
    const c = (1-Math.abs(2*l-1))*s, x = c*(1-Math.abs((h/60)%2-1)), m = l-c/2;
    const rgb = h<60 ? [c,x,0] : h<120 ? [x,c,0] : h<180 ? [0,c,x] : h<240 ? [0,x,c] : h<300 ? [x,0,c] : [c,0,x];
    return rgb.map(v => Math.round((v+m)*255));
  }
  // Unwrap hues once for the whole score plane. Choosing a shortest arc for
  // every individual sample would introduce jumps where that arc changes sides.
  function colorAt(emotion, corners) {
    const v = Math.max(0, Math.min(1, (emotion.valence + 1) / 2));
    const a = Math.max(0, Math.min(1, (emotion.arousal + 1) / 2));
    const hsl = corners.map(rgbToHsl);
    const reference = (hsl.find(c => c[1] > 1e-8) || hsl[0])[0];
    const hues = hsl.map(c => c[1] > 1e-8 ? c[0] : reference);
    const unwrap = (h, ref) => ref + ((h-ref+540)%360)-180;
    hues[1] = unwrap(hues[1], hues[0]);
    hues[2] = unwrap(hues[2], hues[0]);
    hues[3] = unwrap(hues[3], (hues[1]+hues[2])/2);
    const weights = [(1-v)*(1-a), (1-v)*a, v*(1-a), v*a];
    const hue = ((hues.reduce((sum, h, i) => sum+h*weights[i], 0)%360)+360)%360;
    const sat = hsl.reduce((sum, c, i) => sum+c[1]*weights[i], 0);
    const light = hsl.reduce((sum, c, i) => sum+c[2]*weights[i], 0);
    return hslToRgb([hue, sat, light]);
  }
  function sceneAt(rhythm, time) {
    if (time < 0 || time >= rhythm.duration_seconds) return [];
    const shapes = [];
    for (const [kind, events] of [['beat', rhythm.beats], ['onset', rhythm.onsets]]) {
      const end = upperBound(events, time);
      for (let i = end - 1; i >= 0; i--) {
        const event = events[i], age = time - event.time_seconds;
        if (age > 4.5) break;
        const seed = i * 29 + (kind === 'beat' ? 101 : 7001);
        const life = 2 + rand(seed) * 2.5;
        if (age >= life) continue;
        const count = kind === 'beat' ? 2 : 1 + Math.floor(event.strength * 2);
        for (let j = 0; j < count; j++) {
          const id = seed + j * 7;
          shapes.push({id, born: event.time_seconds, age, life, kind,
            strength: event.strength, x: .1 + rand(id + 2) * .8, y: .17 + rand(id + 3) * .66,
            size: (kind === 'beat' ? 32 : 13) + rand(id + 4) * 38,
            form: Math.floor(rand(id + 5) * 6), rotation: rand(id + 6) * Math.PI * 2});
        }
        if (shapes.length >= 96) break;
      }
    }
    return shapes.slice(0, 96);
  }
  const api = {rand, upperBound, emotionAt, smoothEmotionAt, colorAt, sceneAt};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.RhythmScene = api;
})(typeof window !== 'undefined' ? window : globalThis);
