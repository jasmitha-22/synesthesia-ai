"""Run with: streamlit run app.py"""
import json
from html import escape

import streamlit as st
import streamlit.components.v1 as components

from src.synesthesai.visualizer import demo_audio, analyze_track, visualizer_html
from src.synesthesai.inference import load_stats, model_paths
from src.synesthesai.emotion import emotion_figure

st.set_page_config(page_title='Synesthesia · Feel your music', layout='wide')
st.markdown('''<style>
.stApp { background: #100e13; color: #f5efe4; font-family: 'DM Sans', sans-serif; }
.block-container { max-width: 1200px; padding-top: 2rem; padding-bottom: 2rem; }
header[data-testid="stHeader"] {background: transparent;}
#MainMenu, footer {visibility:hidden;}
.brand {display:flex;justify-content:space-between;align-items:center;padding-bottom:22px;border-bottom:1px solid #343037;font-size:13px;letter-spacing:.02em;}
.brand strong {font-size:19px;font-weight:500;letter-spacing:-.6px;}.brand b {color:#e9ac73;font-size:27px;margin-right:9px;}
.brand span {color:#9d969e;font-size:11px;letter-spacing:2px;}
.hero {padding:35px 0 14px;}.eyebrow {font-size:10px;letter-spacing:3px;color:#d69a79;}
.hero h1 {font-family:'Playfair Display',Georgia,serif;font-size:clamp(38px,5vw,61px);font-weight:500;line-height:1.12;letter-spacing:-2px;margin:15px 0 14px;}
.hero em {color:#f2b5ab;font-weight:400;}.hero p {color:#aaa2ac;font-size:14px;line-height:1.8;max-width:670px;}
[data-testid="stPopover"] button {background:#201b23;color:#f5e8de;border:1px solid #55404a;border-radius:30px;}
[data-testid="stDownloadButton"] button {background:transparent;color:#bdb3bb;border:1px solid #3c323e;border-radius:30px;}
.footnote {font-size:14px;color:#bdb0c3;line-height:1.8;}
</style>''', unsafe_allow_html=True)
st.markdown('''<div class="brand"><strong><b>✺</b> synesthesia</strong><span>FEEL YOUR MUSIC</span></div>
<div class="hero"><div class="eyebrow">HEAR IT. SEE IT. FEEL IT.</div>
<h1>What does your music <em>feel like?</em></h1>
<p>Fleeting shapes, born from every beat.<br>
Rhythm sets them in motion. Valence and arousal give them color.</p></div>''', unsafe_allow_html=True)


st.html("""<a class="skip-link" href="#workflow-content">Skip to current step</a><style>
.skip-link{position:fixed;left:12px;top:-100px;z-index:99999;background:#f5efe4;color:#100e13;padding:12px;border-radius:8px}.skip-link:focus{top:12px}a.skip-link{color:#100e13!important}
:focus-visible{outline:3px solid #ffe3a6!important;outline-offset:4px!important}
.steps{list-style:none;margin:0;flex-wrap:wrap}.brand span{font-size:12px;color:#bdb0c3}.panel-copy,.hero p{font-size:16px;line-height:1.8}.task p{font-size:14px;color:#c5b6ca}.task span{font-size:12px}.task strong{font-size:16px}.panel-title{line-height:1.4}
[data-testid="stCaptionContainer"]{font-size:14px;color:#c5b6ca;opacity:1!important}[data-testid="stCaptionContainer"] p{color:#c5b6ca!important}button{min-height:44px}
@media(forced-colors:active){:focus-visible{outline:3px solid Highlight!important}.task{border:1px solid CanvasText}}
.steps{display:flex;gap:25px;padding:10px 0 28px;font-size:13px;color:#bdb0c3;letter-spacing:1px}.steps .active{color:#edc5a6}.steps .complete{color:#a7c9b7}
.panel-title{font:28px Georgia,serif;margin:12px 0}.panel-copy{font-size:13px;color:#a99baa;line-height:1.8;margin-bottom:22px}
.task{border:1px solid #3d3041;border-radius:12px;background:#1c1620;padding:20px;margin:12px 0}.task strong{display:block;font-size:14px;font-weight:500}.task p{font-size:12px;color:#aa9aad;line-height:1.7;margin:8px 0 0}.task.running{border-color:#bd9470}.task.running span::before{content:"";display:inline-block;width:8px;height:8px;margin-right:8px;border:1px solid #6f566b;border-top-color:#edc5a6;border-radius:50%;animation:turn 1s linear infinite}@keyframes turn{to{transform:rotate(360deg)}}@media(prefers-reduced-motion:reduce){.task.running span::before{animation:none}}.task.done{border-color:#547566}.task.error{border-color:#bc7583}.task span{font-size:10px;letter-spacing:1px;color:#d4b8c9}
[data-testid="stFileUploader"]{border:1px solid #44303d;border-radius:16px;padding:10px;background:#19141d}
button[kind="primary"]{border-radius:25px;background:#edc5a6;color:#251b25;border:0}
.panel-copy,.hero p{font-size:16px;color:#c4b6c9}.task p{font-size:14px;color:#c4b6c9}.task span{font-size:12px}.task strong{font-size:16px}.steps{padding-left:0}.footnote{color:#c4b6c9}
</style>""")

if 'page_state' not in st.session_state:
    st.session_state.page_state = 'upload'
    st.session_state.upload_id = 0
state = st.session_state.page_state
order = {'upload': 0, 'processing': 1, 'failed': 1, 'blocked': 1, 'ready': 2}
steps = ['01 / YOUR MUSIC', '02 / FINDING THE FEELING', '03 / IN MOTION']
st.markdown('<nav aria-label="Workflow progress"><ol class="steps">' + ''.join(
    f'<li class="{"active" if i == order[state] else "complete" if i < order[state] else ""}" '
    + ('aria-current="step"' if i == order[state] else '')
    + f'>{label}{" · completed" if i < order[state] else ""}</li>'
    for i, label in enumerate(steps)) + '</ol></nav>', unsafe_allow_html=True)


def start_job(data, name, stats=None, emotions=None, preview=False):
    st.session_state.job = dict(data=data, name=name, stats=stats, emotions=emotions, preview_only=preview)
    st.session_state.page_state = 'processing'
    st.rerun()


def reset():
    st.session_state.page_state = 'upload'
    st.session_state.upload_id += 1
    for key in ('job', 'result', 'error', 'html', 'emotion_fig'):
        st.session_state.pop(key, None)
    st.rerun()


if state == 'upload':
    left, right = st.columns([1.55, 1], gap='large')
    with left:
        st.markdown('<h2 id="workflow-content" tabindex="-1" class="panel-title">Start with a song.</h2><div class="panel-copy">Drop in a track. We’ll find its rhythm, read its emotional texture,<br>and turn it into an ever-changing composition of shapes and color.</div>', unsafe_allow_html=True)
        upload = st.file_uploader('Upload your music', type=['wav', 'mp3', 'flac', 'ogg'],
                                  key=f'audio-{st.session_state.upload_id}',
                                  help='WAV, MP3, FLAC or OGG · up to 20 MB and 10 minutes')
        stats, emotions, setup_error = None, None, None
        with st.expander('Model setup & existing predictions'):
            st.caption('The server uses best.pt and the matching training stats.json. Supply the original stats here if they are not installed on the server.')
            stats_file = st.file_uploader('Training normalization stats.json', type=['json'], key='setup-stats')
            scores = st.file_uploader('Existing valence/arousal timeline (optional)', type=['json'], key='setup-scores')
            st.caption('Use predictions for this exact recording. Supplying a timeline skips CNN inference.')
            try:
                if stats_file:
                    if stats_file.size > 10000: raise ValueError('Stats file is too large.')
                    stats = load_stats(stats_file.getvalue())
                if scores:
                    if scores.size > 2 * 1024 * 1024: raise ValueError('Timeline must be smaller than 2 MB.')
                    emotions = json.loads(scores.getvalue())
                    if not isinstance(emotions, list) or not emotions:
                        raise ValueError('Timeline must be a nonempty list of timestamped scores.')
            except ValueError as exc:
                setup_error = str(exc)
                st.error(setup_error)
        checkpoint, default_stats = model_paths()
        cnn_available = checkpoint.is_file() and (default_stats.is_file() or stats is not None)
        if not cnn_available and emotions is None:
            st.caption(f'CNN not available yet: it needs {checkpoint.name} and a stats.json (looked for {checkpoint}).')
        preview = st.checkbox('Use rhythm-only preview while the CNN is being connected',
                              value=not cnn_available and emotions is None,
                              help='The preview extracts real beats and uses manual color controls. Turn this off to use a configured CNN or uploaded predictions.')
        too_large = upload is not None and upload.size > 20 * 1024 * 1024
        if too_large:
            st.error('Please choose a file smaller than 20 MB.')
        if st.button('Create my visualizer →', type='primary', disabled=upload is None or too_large or setup_error is not None):
            start_job(upload.getvalue(), upload.name, stats, emotions, preview)
        st.caption('Audio is processed in memory. Playback starts when you press play.')
        if st.button('Or explore the original demo', type='secondary'):
            start_job(demo_audio(), 'Shapes in the quiet · original demo', preview=True)
    with right:
        st.markdown("""<div class="task"><span>01 / THE FULL PICTURE</span><strong>A spectrogram of your whole song</strong><p>One continuous map of the sound, shared by both analyses.</p></div>
<div class="task"><span>02 / TWO WAYS OF LISTENING</span><strong>Feeling and rhythm, side by side</strong><p>The CNN predicts valence and arousal while beat extraction finds the pulses and accents.</p></div>
<div class="task"><span>03 / YOUR AUDIO, MADE VISIBLE</span><strong>A canvas that moves with you</strong><p>Transient shapes follow the rhythm. A spectrum of color follows the emotion scores.</p></div>""", unsafe_allow_html=True)

elif state == 'processing':
    st.markdown('<h2 id="workflow-content" tabindex="-1" class="panel-title">Turning sound into sensation.</h2><div class="panel-copy">First, the whole song becomes a spectrogram. Then feeling and rhythm are analyzed in parallel.</div>', unsafe_allow_html=True)
    slots = {key: st.empty() for key in ('spectrogram', 'emotion', 'rhythm')}
    titles = dict(spectrogram='Full-track log-mel spectrogram', emotion='Valence & arousal', rhythm='Beats & rhythmic accents')
    labels = dict(waiting='WAITING', running='IN PROGRESS', done='COMPLETE', error='NEEDS ATTENTION', skipped='PREVIEW MODE')
    states = {key: 'waiting' for key in slots}
    bar = st.progress(0, text='Preparing your audio')
    def progress(stage, status, detail):
        states[stage] = status
        slots[stage].markdown(f'<div class="task {status}" role="status" aria-live="polite" aria-atomic="true"><span>{labels[status]}</span><strong>{titles[stage]}</strong><p>{escape(detail)}</p></div>', unsafe_allow_html=True)
        completed = sum(value in ('done', 'skipped') for value in states.values())
        bar.progress(completed / 3, text=f'{completed} of 3 stages complete')
    for key in slots:
        progress(key, 'waiting', 'Waiting for the shared spectrogram' if key != 'spectrogram' else 'Ready to decode')
    job = st.session_state.job
    try:
        result = analyze_track(job['data'], stats=job['stats'], emotions=job['emotions'],
                               preview_only=job['preview_only'], progress=progress)
    except Exception as exc:
        st.session_state.error = str(exc)
        st.session_state.page_state = 'failed'
        st.rerun()
    else:
        st.session_state.result = result
        st.session_state.page_state = 'blocked' if result['emotion_error'] else 'ready'
        st.rerun()

elif state == 'failed':
    st.markdown('<h2 id="workflow-content" tabindex="-1" class="panel-title">We couldn’t finish this track.</h2>', unsafe_allow_html=True)
    st.error(st.session_state.get('error', 'Unknown error'))
    if st.button('Try analysis again', type='primary'):
        st.session_state.page_state = 'processing'
        st.rerun()
    if st.button('Choose another track'):
        reset()

elif state == 'blocked':
    st.markdown('<h2 id="workflow-content" tabindex="-1" class="panel-title">The rhythm is ready. Emotion needs one more piece.</h2>', unsafe_allow_html=True)
    result = st.session_state.result
    st.success(f'Full-track spectrogram complete · {len(result["rhythm"]["beats"])} beats extracted')
    st.warning(result['emotion_error'])
    stats_file = st.file_uploader('Add the matching training stats.json', type=['json'], key='retry-stats')
    if st.button('Retry emotion analysis', type='primary'):
        try:
            if stats_file:
                if stats_file.size > 10000: raise ValueError('Stats file is too large.')
                st.session_state.job['stats'] = load_stats(stats_file.getvalue())
            st.session_state.page_state = 'processing'
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
    if st.button('Open a rhythm-only preview instead'):
        result['emotion_error'] = None
        result['emotion_source'] = 'preview'
        st.session_state.page_state = 'ready'
        st.rerun()
    if st.button('Choose another track'):
        reset()

elif state == 'ready':
    result, job = st.session_state.result, st.session_state.job
    left, right = st.columns([3, 1])
    with left:
        st.markdown('<h2 id="workflow-content" tabindex="-1" class="panel-title">Your music, in motion.</h2>', unsafe_allow_html=True)
        st.caption(f'{job["name"]} · {result["duration"]:.1f} seconds · {len(result["rhythm"]["beats"])} beats')
    with right:
        if st.button('＋ Try another track', use_container_width=True):
            reset()
    if result['emotion_source'] == 'preview':
        st.info('Rhythm-only preview · CNN scores are not being used. Explore color with the manual sliders.')
    else:
        st.caption('Color follows CNN predictions.' if result['emotion_source'] == 'cnn' else 'Color follows your uploaded score timeline.')
    # No autoplay: browsers require a user gesture. This one player drives music and visuals together.
    if 'html' not in st.session_state:
        html = visualizer_html(result['audio'], result['rhythm'], job['name'], result['emotions'])
        if result['emotion_source'] == 'cnn':
            html = html.replace('Uploaded valence & arousal scores', 'CNN valence & arousal predictions')
        st.session_state.html = html
    components.html(st.session_state.html, height=1150, scrolling=True, tab_index=0)
    if result['emotions']:
        st.markdown('<h3 class="panel-title">Valence & arousal at a glance</h3>', unsafe_allow_html=True)
        if 'emotion_fig' not in st.session_state:
            st.session_state.emotion_fig = emotion_figure(result['mel'], result['emotions'], result['duration'])
        st.pyplot(st.session_state.emotion_fig, use_container_width=True)
        st.caption('Valence: negative to positive mood. Arousal: calm to energetic. Predictions use the same 0.5 s grid as the DEAM labels.')
    a, b = st.columns(2)
    with a:
        st.download_button('↓ Rhythm data', json.dumps(result['rhythm'], indent=2), 'rhythm.json', mime='application/json')
    with b:
        if result['emotions']:
            st.download_button('↓ Emotion timeline', json.dumps(result['emotions'], indent=2), 'emotions.json', mime='application/json')
    st.markdown('<div class="footnote">Every beat leaves a shape. Every feeling finds a color. Color anchors remain editable artistic choices.</div>', unsafe_allow_html=True)
