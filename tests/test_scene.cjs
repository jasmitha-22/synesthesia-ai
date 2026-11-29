// Run with node --test tests/test_scene.cjs
const {test} = require('node:test');
const assert = require('node:assert/strict');
const scene = require('../synesthesai/web/scene.js');
const rhythm = {duration_seconds: 12, beats: [{time_seconds: 1, strength: 1}, {time_seconds: 8, strength: .7}], onsets: [{time_seconds: 2, strength: .8}]};
test('shapes are created by events and vanish after their lifetime', () => {
  assert.equal(scene.sceneAt(rhythm, .9).length, 0);
  assert.equal(scene.sceneAt(rhythm, 1.1).length, 1);
  assert.ok(scene.sceneAt(rhythm, 2.1).some(s => s.kind === 'unclassified_attack'));
  assert.equal(scene.sceneAt(rhythm, 7).length, 0);
  assert.equal(scene.sceneAt(rhythm, 12).length, 0);
});
test('backwards seeks reconstruct the identical scene without accumulated objects', () => {
  const before = scene.sceneAt(rhythm, 2.4);
  scene.sceneAt(rhythm, 9);
  assert.deepEqual(scene.sceneAt(rhythm, 2.4), before);
  assert.ok(before.every(s => s.born <= 2.4 && s.age < s.life));
});
test('all four score extremes reach their editable color anchors', () => {
  const colors = [[0,0,255], [255,0,0], [0,255,0], [255,255,0]];
  for (const [i, [valence, arousal]] of [[-1,-1], [-1,1], [1,-1], [1,1]].entries()) {
    assert.deepEqual(scene.colorAt({valence, arousal}, colors), colors[i]);
  }
  const middle = scene.colorAt({valence:0, arousal:0}, colors);
  assert.ok(Math.max(...middle) - Math.min(...middle) > 100, 'mid-spectrum should retain vivid color');
});
test('model samples interpolate on the audio clock and hold the endpoint scores', () => {
  const samples = [{time_seconds:1, valence:-1, arousal:1}, {time_seconds:5, valence:1, arousal:-1}];
  assert.deepEqual(scene.emotionAt(samples,3,{}), {valence:0, arousal:0});
  assert.equal(scene.emotionAt(samples,0,{}), samples[0]);
  assert.equal(scene.emotionAt(samples,7,{}), samples[1]);
  assert.deepEqual(scene.emotionAt([],3,{valence:.7,arousal:.1}), {valence:.7,arousal:.1});
});

test('color spectrum stays continuous across the whole valence/arousal plane', () => {
  const corners = [[120,127,201], [237,97,135], [91,201,174], [255,203,96]];
  for (let row = 0; row <= 20; row++) {
    let previous;
    for (let column = 0; column <= 1000; column++) {
      const rgb = scene.colorAt({valence: column/500-1, arousal: row/10-1}, corners);
      if (previous) assert.ok(rgb.every((c,i) => Math.abs(c-previous[i]) < 4), 'no hue flips');
      previous = rgb;
    }
  }
});
test('rapid score reversal gets a gradual 2.5-second color transition', () => {
  const samples = [{time_seconds:0,valence:1,arousal:1},
    {time_seconds:5,valence:1,arousal:1}, {time_seconds:5.01,valence:-1,arousal:-1}];
  assert.ok(scene.smoothEmotionAt(samples,5.02,{}).valence > .98);
  assert.ok(Math.abs(scene.smoothEmotionAt(samples,6.25,{}).valence) < .02);
  assert.ok(scene.smoothEmotionAt(samples,7.51,{}).valence < -.999);
  const colorBeforeSeek = scene.smoothEmotionAt(samples,6,{});
  scene.smoothEmotionAt(samples,10,{});
  assert.deepEqual(scene.smoothEmotionAt(samples,6,{}), colorBeforeSeek);
});

test('shape choice, size and lifetime follow audio descriptors rather than event index', () => {
  const analyzed = {duration_seconds: 20, beats: [], onsets: [], max_visual_lifetime_seconds: 6.7,
    visual_events: [
      {time_seconds:1, type:'short_attack', duration_seconds:.06, strength:.8, brightness:.8},
      {time_seconds:2, type:'sustained_attack', duration_seconds:1.2, strength:.8, brightness:.2},
      {time_seconds:4, type:'crescendo', duration_seconds:6, strength:1, brightness:.5, gain_db:12},
    ]};
  const circle = scene.sceneAt(analyzed,1.1)[0];
  assert.equal(circle.form, 'circle');
  assert.ok(circle.size < 30 && circle.life < .6);
  assert.equal(scene.sceneAt(analyzed,1.8).length,0);
  const ring = scene.sceneAt(analyzed,2.1)[0];
  assert.equal(ring.form,'ring');
  assert.ok(ring.size > circle.size && ring.life > circle.life);
  const swirl = scene.sceneAt(analyzed,9.5)[0];
  assert.equal(swirl.form,'swirl');
  assert.equal(swirl.duration,6);
  assert.deepEqual(scene.sceneAt(analyzed,9.5),scene.sceneAt(analyzed,9.5));
  assert.equal(scene.sceneAt(analyzed,11).length,0);
});
