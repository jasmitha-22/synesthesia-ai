/* Pure playback-time scene model, shared by p5 and the Node tests. */
(function (root) {
  'use strict';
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
  const toLinear = c => { c /= 255; return c <= .04045 ? c / 12.92 : Math.pow((c + .055) / 1.055, 2.4); };
  const fromLinear = c => {
    c = Math.max(0, Math.min(1, c));
    return Math.round(255 * (c <= .0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - .055));
  };
  function rgbToOklab(rgb) {
    const [R, G, B] = rgb.map(toLinear);
    const l = Math.cbrt(.4122214708 * R + .5363325363 * G + .0514459929 * B);
    const m = Math.cbrt(.2119034982 * R + .6806995451 * G + .1073969566 * B);
    const s = Math.cbrt(.0883024619 * R + .2817188376 * G + .6299787005 * B);
    return [.2104542553 * l + .7936177850 * m - .0040720468 * s,
      1.9779984951 * l - 2.4285922050 * m + .4505937099 * s,
      .0259040371 * l + .7827717662 * m - .8086757660 * s];
  }
  function oklabToRgb([L, a, b]) {
    const l = Math.pow(L + .3963377774 * a + .2158037573 * b, 3);
    const m = Math.pow(L - .1055613458 * a - .0638541728 * b, 3);
    const s = Math.pow(L - .0894841775 * a - 1.2914855480 * b, 3);
    return [fromLinear(4.0767416621 * l - 3.3077115913 * m + .2309699292 * s),
      fromLinear(-1.2684380046 * l + 2.6097574011 * m - .3413193965 * s),
      fromLinear(-.0041960863 * l - .7034186147 * m + 1.7076147010 * s)];
  }
  // corners = [-V/-A, -V/+A, +V/-A, +V/+A] as RGB triples. The corners themselves are returned exactly.
  function colorAt(emotion, corners) {
    const v = Math.max(0, Math.min(1, (emotion.valence + 1) / 2));
    const a = Math.max(0, Math.min(1, (emotion.arousal + 1) / 2));
    const lab = corners.map(rgbToOklab);
    const weights = [(1 - v) * (1 - a), (1 - v) * a, v * (1 - a), v * a];
    return oklabToRgb([0, 1, 2].map(k => lab.reduce((sum, c, i) => sum + c[k] * weights[i], 0)));
  }
  // Percentile rank (0..1) of value within an ascending array; ties share their middle rank.
  function rank(sorted, value) {
    if (sorted.length < 2) return .5;
    let lo = 0, hi = sorted.length;
    while (lo < hi) { const mid = (lo + hi) >>> 1; if (sorted[mid] < value) lo = mid + 1; else hi = mid; }
    const first = lo; hi = sorted.length;
    while (lo < hi) { const mid = (lo + hi) >>> 1; if (sorted[mid] <= value) lo = mid + 1; else hi = mid; }
    return (first + lo - 1) / 2 / (sorted.length - 1);
  }
  // Strengths are normalized by the single loudest onset and brightness sits in a narrow band, so using
  // the raw values piled every shape into one corner. Ranking each value within this track spreads shapes
  // over the whole stage while keeping the meaning: sharper attacks sit further right, brighter ones higher.
  const placements = new WeakMap();
  function placementFor(rhythm, events) {
    if (!placements.has(rhythm)) {
      const asc = list => list.sort((a, b) => a - b);
      placements.set(rhythm, {
        strength: asc(events.map(e => Math.max(0, Math.min(1, e.strength)))),
        brightness: asc(events.map(e => e.brightness ?? .5)),
      });
    }
    return placements.get(rhythm);
  }
  function sceneAt(rhythm, time) {
    if (time < 0 || time >= rhythm.duration_seconds) return [];
    // Older rhythm JSON has no duration/dynamics descriptors. Display its grid
    // as rings and attacks as circles, without guessing crescendos or note length.
    const events = rhythm.visual_events || [
      ...rhythm.beats.map(e => ({...e, type: 'beat', brightness: .4})),
      ...rhythm.onsets.filter(e => !rhythm.beats.some(b => Math.abs(b.time_seconds-e.time_seconds) < .08))
        .map(e => ({...e, type: 'unclassified_attack', brightness: .6})),
    ].sort((a,b) => a.time_seconds-b.time_seconds);
    const forms = {short_attack: 'circle', sustained_attack: 'ring', beat: 'ring',
      unclassified_attack: 'circle', crescendo: 'swirl'};
    const shapes = [], end = upperBound(events, time), place = placementFor(rhythm, events);
    for (let i = end-1; i >= 0; i--) {
      const event = events[i], age = time-event.time_seconds;
      if (age > (rhythm.max_visual_lifetime_seconds || 4.5)) break;
      const duration = event.duration_seconds || 0;
      const life = event.type === 'crescendo' ? duration+.7
        : event.type === 'short_attack' ? .35+duration
        : Math.min(4.5, Math.max(.7, duration+.5));
      if (age >= life) continue;
      const strength = Math.max(0, Math.min(1, event.strength));
      const brightness = event.brightness ?? .5;
      const form = forms[event.type] || 'circle';
      shapes.push({id: i, born: event.time_seconds, age, life, kind: event.type,
        strength, duration, gain: event.gain_db || 0,
        x: .12 + rank(place.strength, strength) * .76, y: .18 + (1 - rank(place.brightness, brightness)) * .64,
        size: form === 'circle' ? 9+strength*15 : form === 'swirl' ? 50+strength*45 : 32+strength*28,
        form, rotation: (brightness-.5)*Math.PI});
      if (shapes.length >= 96) break;
    }
    return shapes;
  }
  const api = {upperBound, emotionAt, smoothEmotionAt, colorAt, sceneAt, rank};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.RhythmScene = api;
})(typeof window !== 'undefined' ? window : globalThis);
