"""Static valence/arousal figure for the Streamlit page.

Uses matplotlib's Figure API directly (no pyplot), so nothing leaks between Streamlit reruns.
"""
from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

BG, PANEL, TEXT, MUTED = '#100e13', '#1c1620', '#f5efe4', '#9d969e'
VALENCE, AROUSAL = '#e9ac73', '#8fb8de'


def _style(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for spine in ax.spines.values():
        spine.set_color('#343037')


def emotion_figure(mel: np.ndarray, emotions: list[dict], duration: float) -> Figure:
    """mel: (n_mels, frames) dB array; emotions: [{time_seconds, valence, arousal}, ...]."""
    t = np.array([e['time_seconds'] for e in emotions])
    v = np.array([e['valence'] for e in emotions])
    a = np.array([e['arousal'] for e in emotions])

    fig = Figure(figsize=(12, 7.5), facecolor=BG, constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], width_ratios=[1.7, 1])

    spec = fig.add_subplot(gs[0, :])
    im = spec.imshow(mel, origin='lower', aspect='auto', cmap='magma', extent=[0, duration, 0, mel.shape[0]])
    spec.set(title='Log-mel spectrogram (what the CNN hears)', xlabel='Time (s)', ylabel='Mel band')
    _style(spec)
    cbar = fig.colorbar(im, ax=spec, pad=0.01)
    cbar.set_label('dB', color=TEXT)
    cbar.ax.tick_params(colors=MUTED)

    line = fig.add_subplot(gs[1, 0], sharex=spec)
    line.plot(t, v, color=VALENCE, lw=2, label='Valence')
    line.plot(t, a, color=AROUSAL, lw=2, label='Arousal')
    line.axhline(0, color=MUTED, lw=0.6)
    lim = min(1.0, max(0.3, 1.15 * float(max(np.abs(v).max(), np.abs(a).max()))))
    line.set(title='Predicted emotion over time', xlabel='Time (s)', ylabel='Score (-1 to 1)',
             xlim=(0, duration), ylim=(-lim, lim))
    _style(line)
    leg = line.legend(loc='upper right', fontsize=9, facecolor=PANEL, edgecolor='#343037')
    for text in leg.get_texts():
        text.set_color(TEXT)

    plane = fig.add_subplot(gs[1, 1])
    plane.plot(v, a, color=MUTED, lw=0.7, alpha=0.6)
    points = plane.scatter(v, a, c=t, cmap='plasma', s=16, zorder=3)
    plane.scatter([v.mean()], [a.mean()], marker='*', s=260, color='#ffe3a6', edgecolor='k', zorder=4)
    plane.axhline(0, color=MUTED, lw=0.6)
    plane.axvline(0, color=MUTED, lw=0.6)
    plane.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect='equal', xlabel='Valence (negative to positive)',
              ylabel='Arousal (calm to energetic)', title='Valence-arousal plane (star = average)')
    for x, y, ha, va, label in [(.97, .97, 'right', 'top', 'excited / happy'), (.03, .97, 'left', 'top', 'tense / angry'),
                                (.03, .03, 'left', 'bottom', 'sad'), (.97, .03, 'right', 'bottom', 'calm / relaxed')]:
        plane.text(x, y, label, transform=plane.transAxes, ha=ha, va=va, color=MUTED, fontsize=9)
    _style(plane)
    cbar = fig.colorbar(points, ax=plane, shrink=0.8)
    cbar.set_label('time (s)', color=TEXT)
    cbar.ax.tick_params(colors=MUTED)
    return fig
