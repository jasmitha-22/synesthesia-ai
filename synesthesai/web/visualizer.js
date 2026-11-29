/* Playback time is the single clock: no timers, accumulated particles, or beat queues. */
(() => {
  'use strict';
  const data = JSON.parse(document.getElementById('payload').textContent);
  const rhythm = data.rhythm;
  const $ = id => document.getElementById(id);
  const raw = Uint8Array.from(atob(data.audio), c => c.charCodeAt(0));
  const url = URL.createObjectURL(new Blob([raw], {type: 'audio/wav'}));
  const audio = new Audio(url);
  audio.preload = 'auto';
  audio.volume = 0.7;
  // Exposed for inspection and integration, without creating another audio player.
  window.visualizer = {audio, rhythm};
  const error = message => { $('error').textContent = message; $('error').style.display = 'block'; };
  const format = seconds => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
  $('track-title').textContent = data.title;
  $('track-subtitle').textContent = data.title === 'Shapes in the quiet · original demo'
    ? 'Original demo · an original instrumental loop' : 'Your music · an abstract score';
  $('bpm').textContent = rhythm.tempo_bpm ? Math.round(rhythm.tempo_bpm) : '—';
  $('duration').textContent = format(rhythm.duration_seconds);
  $('seek').max = rhythm.duration_seconds;
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  $('gentle').checked = reducedMotion.matches;
  $('freeze').checked = reducedMotion.matches;
  let frozenTime = 0, frozenColor = null;
  const setVisualState = () => {
    const hidden = $('hide-visuals').checked;
    const canvas = $('stage').querySelector('canvas');
    if (canvas) canvas.style.display = hidden ? 'none' : 'block';
    $('hidden-notice').hidden = !hidden;
    $('hint').style.display = !hidden && audio.paused && audio.currentTime === 0 ? 'grid' : 'none';
    $('visual-state').textContent = hidden ? 'Visuals hidden. Audio controls remain available.'
      : $('freeze').checked ? 'Visuals paused. Audio controls remain available.' : 'Visuals enabled.';
  };
  $('freeze').addEventListener('change', () => {
    if ($('freeze').checked) { frozenTime = audio.currentTime; frozenColor = window.visualizer.colorAt(audio.currentTime); }
    setVisualState();
  });
  $('hide-visuals').addEventListener('change', setVisualState);
  reducedMotion.addEventListener('change', event => {
    if (event.matches) {
      $('gentle').checked = true; $('freeze').checked = true;
      frozenTime = audio.currentTime; frozenColor = window.visualizer.colorAt(audio.currentTime);
      setVisualState();
    }
  });
  if (reducedMotion.matches) $('visual-state').textContent = 'Visuals paused to respect your reduced-motion preference.';
  $('track-overview').textContent = `${data.title}. Duration ${format(rhythm.duration_seconds)}. ${rhythm.beats.length} detected beats and ${rhythm.onsets.length} rhythmic accents. Estimated tempo: ${rhythm.tempo_bpm ? Math.round(rhythm.tempo_bpm) + ' beats per minute.' : 'not detected.'}`;
  const peaks = Array.from({length: 120}, (_, i) => {
    const from = Math.floor(i * rhythm.onset_strength.length / 120);
    const to = Math.max(from + 1, Math.floor((i + 1) * rhythm.onset_strength.length / 120));
    let peak = 0;
    for (let j = from; j < to; j++) peak = Math.max(peak, rhythm.onset_strength[j] || 0);
    const bar = document.createElement('b');
    bar.style.height = `${4 + 29 * Math.sqrt(peak)}px`;
    $('wave').appendChild(bar);
    return bar;
  });
  $('play').onclick = async () => {
    if (!audio.paused) {audio.pause(); return;}
    try { await audio.play(); $('error').style.display = 'none'; }
    catch { error('Playback could not start. Press play again or try another track.'); }
  };
  function playbackState() {
    $('play').innerHTML = '<svg width="18" height="18" viewBox="0 0 20 20" fill="currentColor" aria-hidden="true"><path d="' + (audio.paused ? 'M6 3L17 10L6 17Z' : 'M5 3H8V17H5ZM12 3H15V17H12Z') + '"/></svg>';
    $('play').setAttribute('aria-label', audio.paused ? 'Play music' : 'Pause music');
    $('status').textContent = audio.ended ? 'PLAY AGAIN?' : audio.paused ? 'TAKE YOUR TIME' : 'RHYTHM IN MOTION';
    $('hint').style.display = !$('hide-visuals').checked && audio.paused && audio.currentTime === 0 ? 'grid' : 'none';
  }
  audio.addEventListener('play', playbackState);
  audio.addEventListener('pause', playbackState);
  audio.addEventListener('ended', playbackState);
  audio.addEventListener('error', () => error('The audio could not be played. Please try another file.'));
  $('seek').addEventListener('input', event => {
    if (Number.isFinite(audio.duration)) audio.currentTime = Number(event.target.value);
    updateTransport();
  });
  function seekTo(seconds) {
    if (Number.isFinite(audio.duration)) audio.currentTime = Math.max(0, Math.min(audio.duration, seconds));
    updateTransport();
  }
  $('back').onclick = () => seekTo(audio.currentTime - 10);
  $('forward').onclick = () => seekTo(audio.currentTime + 10);
  $('seek').addEventListener('keydown', event => {
    const targets = {ArrowLeft: audio.currentTime - 5, ArrowRight: audio.currentTime + 5,
      Home: 0, End: rhythm.duration_seconds};
    if (event.key in targets) { event.preventDefault(); seekTo(targets[event.key]); }
  });
  $('volume').setAttribute('aria-valuetext', '70 percent');
  $('volume').addEventListener('input', event => {
    audio.volume = Number(event.target.value);
    $('volume').setAttribute('aria-valuetext', `${Math.round(audio.volume * 100)} percent`);
  });
  for (const [id, suffix] of [['intensity', ' visual intensity'], ['transition', ' seconds']]) {
    const describe = () => $(id).setAttribute('aria-valuetext', $(id).value + suffix);
    $(id).addEventListener('input', describe); describe();
  }
  $('expand').onclick = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await $('shell').requestFullscreen();
    } catch { error('Fullscreen is unavailable in this browser view. You can still enjoy the canvas here.'); }
  };
  function updateTransport() {
    const time = audio.currentTime;
    $('elapsed').textContent = format(time);
    $('seek').value = time;
    $('seek').setAttribute('aria-valuetext', `${format(time)} of ${format(rhythm.duration_seconds)}`);
    const progress = time / rhythm.duration_seconds;
    peaks.forEach((bar, i) => {bar.style.background = i / peaks.length <= progress ? '#dcae97' : '#61434f';});
  }
  audio.addEventListener('timeupdate', updateTransport);
  audio.addEventListener('seeked', updateTransport);
  audio.addEventListener('seeked', playbackState);
  window.addEventListener('pagehide', () => {audio.pause(); URL.revokeObjectURL(url);});
  // First event after the current timestamp. Binary search also handles backwards seeks.
  function upperBound(events, time) {
    let low = 0, high = events.length;
    while (low < high) {
      const mid = (low + high) >>> 1;
      if (events[mid].time_seconds <= time) low = mid + 1; else high = mid;
    }
    return low;
  }
  function pulseAt(time) {
    const i = upperBound(rhythm.beats, time) - 1;
    if (i < 0 || time >= rhythm.duration_seconds) return 0;
    return Math.exp(-(time - rhythm.beats[i].time_seconds) / rhythm.pulse_decay_seconds);
  }
  window.visualizer.pulseAt = pulseAt;
  if (typeof p5 === 'undefined') {error('The canvas could not load. Please refresh this page.'); return;}
  const model = window.RhythmScene;
  const samples = data.emotions;
  const hexRgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
  const corners = () => ['color-nc', 'color-ne', 'color-pc', 'color-pe'].map(id => hexRgb($(id).value));
  const preview = () => ({valence: Number($('valence').value), arousal: Number($('arousal').value)});
  const emotionAt = time => model.emotionAt(samples, time, preview());
  function updateScoreDescription() {
    const score = emotionAt(audio.currentTime);
    const sign = value => (value >= 0 ? '+' : '') + value.toFixed(2);
    $('score-description').textContent = `${samples.length ? 'Model scores' : 'Manual preview; no model scores'} at ${format(audio.currentTime)}: valence ${sign(score.valence)}, arousal ${sign(score.arousal)}. Scores range from −1 to +1.`;
    for (const id of ['valence', 'arousal']) $(id).setAttribute('aria-valuetext', sign(score[id]));
  }
  audio.addEventListener('timeupdate', updateScoreDescription);
  for (const id of ['valence', 'arousal']) $(id).addEventListener('input', updateScoreDescription);
  updateScoreDescription();
  updateTransport();
  const transitionSeconds = () => Number($('transition').value);
  let previewFrom = preview(), previewTarget = preview(), previewStart = performance.now();
  function blendedPreview() {
    let t = Math.min(1, (performance.now() - previewStart) / (transitionSeconds() * 1000));
    t = t * t * (3 - 2 * t);
    return {valence: previewFrom.valence + (previewTarget.valence-previewFrom.valence)*t,
      arousal: previewFrom.arousal + (previewTarget.arousal-previewFrom.arousal)*t};
  }
  for (const id of ['valence', 'arousal']) $(id).addEventListener('input', () => {
    previewFrom = blendedPreview(); previewTarget = preview(); previewStart = performance.now();
  });
  const colorEmotionAt = time => samples.length
    ? model.smoothEmotionAt(samples, time, preview(), transitionSeconds()) : blendedPreview();
  if (samples.length) {
    $('valence').disabled = true;
    $('arousal').disabled = true;
    $('color-source').textContent = 'Uploaded valence & arousal scores';
  }
  window.visualizer.sceneAt = time => model.sceneAt(rhythm, time);
  window.visualizer.emotionAt = emotionAt;
  window.visualizer.colorEmotionAt = colorEmotionAt;
  window.visualizer.colorAt = time => model.colorAt(colorEmotionAt(time), corners());
  new p5(p => {
    const stage = $('stage');
    p.setup = () => {
      const canvas = p.createCanvas(stage.clientWidth, stage.clientHeight);
      canvas.parent(stage); canvas.elt.setAttribute('aria-hidden', 'true');
      p.pixelDensity(Math.min(window.devicePixelRatio || 1, 2)); p.frameRate(30);
      const observer = new ResizeObserver(() => p.resizeCanvas(stage.clientWidth, stage.clientHeight));
      observer.observe(stage);
      window.addEventListener('pagehide', () => observer.disconnect());
    };
    function halo(x, y, r, rgb, opacity) {
      p.push();
      const ctx = p.drawingContext, gradient = ctx.createRadialGradient(x, y, 0, x, y, r);
      gradient.addColorStop(0, `rgba(${rgb.join(',')},${opacity})`);
      gradient.addColorStop(1, `rgba(${rgb.join(',')},0)`);
      ctx.fillStyle = gradient; ctx.fillRect(x-r, y-r, r*2, r*2);
      p.pop();
    }
    p.draw = () => {
      const playbackTime = audio.currentTime;
      const time = $('freeze').checked ? frozenTime : playbackTime, gentle = $('gentle').checked;
      const intensity = Number($('intensity').value);
      const current = emotionAt(playbackTime), anchors = corners();
      const colorEmotion = colorEmotionAt(time);
      const sceneColor = $('freeze').checked && frozenColor ? frozenColor : model.colorAt(colorEmotion, anchors);
      $('transition-value').textContent = transitionSeconds().toFixed(1) + 's';
      const stops = Array.from({length: 17}, (_, i) => {
        const rgb = model.colorAt({valence: -1 + i/8, arousal: colorEmotion.arousal}, anchors);
        return `rgb(${rgb.join(',')}) ${i/16*100}%`;
      });
      $('color-spectrum').style.background = `linear-gradient(90deg, ${stops.join(',')})`;
      $('valence-value').textContent = current.valence.toFixed(2);
      $('arousal-value').textContent = current.arousal.toFixed(2);
      if (samples.length) { $('valence').value = current.valence; $('arousal').value = current.arousal; }
      p.background(8, 8, 13);
      if ($('hide-visuals').checked) return;
      const objects = model.sceneAt(rhythm, time);
      for (const obj of objects) {
        const seed = obj.id, progress = obj.age / obj.life;
        // Short attack and long release: each object is born, moves, and disappears.
        const envelope = Math.min(1, obj.age / .09) * (1-progress) ** 1.3;
        const color = sceneColor; // Living shapes evolve together through the score spectrum.
        const movement = gentle ? .1 : 1;
        const drift = obj.age * (gentle ? 3 : 18);
        const x = obj.x * p.width + Math.cos(obj.rotation) * drift;
        const y = obj.y * p.height + Math.sin(obj.rotation) * drift;
        const size = obj.size * Math.min(p.width / 850, 1.1) * (1 + progress * .65 * movement);
        const alpha = envelope * (gentle ? 120 : 210) * Math.min(intensity, 1);
        halo(x, y, size * 2.1, color, envelope * .10 * intensity);
        p.push(); p.translate(x, y); p.rotate(obj.rotation + obj.age * .16 * movement);
        p.stroke(...color, alpha); p.strokeWeight(1.2); p.noFill();
        switch (obj.form) {
          case 0: // Incomplete rings and their echoes.
            for (let j = 0; j < 3; j++) {
              p.stroke(...color, alpha * (1-j*.23));
              p.arc(0, 0, size*(1+j*.32), size*(1+j*.32), .25+j*.25, 5.2-j*.2);
            }
            break;
          case 1: // Floating curved ribbons, with no shared center.
            for (let j = 0; j < 3; j++) {
              p.stroke(...color, alpha*(1-j*.2));
              p.bezier(-size, j*5, -size*.2, -size*.9+j*5, size*.3, size*1.2+j*5, size, j*5);
            }
            break;
          case 2: // Translucent, asymmetric shards.
            p.noStroke(); p.fill(...color, alpha*.55);
            p.triangle(-size*.6, size*.4, size*.8, -size*.5, size*.1, size*.7);
            p.fill(...color, alpha*.2); p.triangle(-size, 0, size*.2, -size*.8, 0, size*.3);
            break;
          case 3: // Soft dabs, rather than a persistent flower.
            p.noStroke();
            for (let j = 0; j < 5; j++) {
              p.fill(...color, alpha * .08);
              p.ellipse(j*size*.12, Math.sin(j)*size*.2, size*(1-j*.12), size*.75);
            }
            break;
          case 4: // A small spiral that unfurls over its own lifetime.
            p.beginShape();
            for (let j = 0; j < 95; j++) {
              const a = j*.105, r = size*j/120;
              p.vertex(Math.cos(a)*r, Math.sin(a)*r);
            }
            p.endShape();
            break;
          default: // Dispersed pinpricks at the rhythmic accents.
            p.noStroke();
            for (let j = 0; j < 8; j++) {
              const a = model.rand(seed+j)*p.TWO_PI, r = size*(.3+model.rand(seed+j+22));
              p.fill(...color, alpha*(.3+model.rand(seed+j+11)*.7));
              p.circle(Math.cos(a)*r, Math.sin(a)*r, 2+model.rand(seed+j+5)*5);
            }
        }
        p.pop();
      }
    };
  });
})();
