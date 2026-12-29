"""Draws Figures 3 and 4 of the paper from the stored results. Usage: python draw_paper_figures.py [root of the repository]"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]; OUT = Path(__file__).resolve().parent
load = lambda f: json.loads((ROOT/'3_results'/f).read_text(encoding='utf-8')); CM = 1/2.54; BLUE, ORANGE, INK, GRAY, LIGHT = '#257de0', '#f47230', '#191919', '#5c5c5c', '#e4e4e4'
plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 7.5, 'text.color': INK, 'axes.edgecolor': '#999999', 'axes.linewidth': .6, 'xtick.color': INK, 'ytick.color': INK, 'savefig.dpi': 450})


def tidy(a):
    a.grid(axis='x', color=LIGHT, lw=.6); a.set_axisbelow(True); a.tick_params(length=0, pad=3); [a.spines[s].set_visible(False) for s in ('top', 'right', 'left')]


# Figure 3: gain by kind of produce
D = load('numbers_further_checks_v16.json')['produce']; K = sorted(((k, v['gain_F1']) for k, v in D.items() if isinstance(v, dict) and 'gain_F1' in v), key=lambda z: -z[1][0])
f, a = plt.subplots(figsize=(7*CM, 6.2*CM), gridspec_kw=dict(left=.262, right=.97, top=.985, bottom=.15))
for i, (k, v) in enumerate(K):
    a.plot(v[1:], [-i]*2, color=BLUE, lw=2.2, solid_capstyle='butt', zorder=2); a.scatter([v[0]], [-i], s=24, color=BLUE, ec='white', lw=.8, zorder=3); a.annotate(f'{v[0]:.2f}', (v[2] if v[2] > 1.3 else 1.72, -i), (4, 0), textcoords='offset points', va='center', fontsize=7)
a.set_yticks([-i for i in range(len(K))], [k.replace('_', ' ').replace('BellPepper', 'Bell pepper').capitalize() for k, _ in K]); a.axvline(0, color=INK, lw=.8); a.axvline(1.72, color=GRAY, lw=.8, ls=(0, (4, 3)), zorder=1)
a.set_xlim(-.2, 12); a.set_xlabel('Gain in Macro-F1 (percentage points)'); tidy(a); f.savefig(OUT/'figure_3_gain_by_produce.png', facecolor='white')

# Figure 4: drop after deletion against gain by retraining
N = load('numbers_further_checks_v17.json'); acc = lambda m, k: N['delete_paired'][m]['accuracy'][k]['est']; two = lambda z: f'{z:.2f}'.replace('-', '−')
D = [(t, acc(m, 'gain'), acc(m, 'drop')) for t, m in (('ResNet18', 'r18'), ('ConvNeXt-Tiny', 'cnx'), ('MobileNetV2', 'mbv2'), ('DeiT-S/16', 'vit'))] + [('Two networks', N['dataset_B']['gain'], N['dataset_B']['drop']), ('Reference', [N['skin_lesion_study']['gain']], [N['skin_lesion_study']['drop']])]
Y = [0, -1, -2, -3, -4.85, -6.7]; f, a = plt.subplots(figsize=(7*CM, 7.3*CM), gridspec_kw=dict(left=.285, right=.98, top=.925, bottom=.125))
for (t, g, x), y in zip(D, Y):
    for v, dy, m, mk, n in ((x, .19, ORANGE, 's', 'Drop after deletion'), (g, -.19, BLUE, 'o', 'Gain by retraining')):
        a.plot(v[1:] or v, [y+dy]*len(v[1:] or v), color=m, lw=2.2, solid_capstyle='butt'); a.scatter([v[0]], [y+dy], s=22, marker=mk, color=m, ec='white', lw=.7, zorder=3, label=n if y == 0 else None)
        a.annotate(two(v[0]) if t != 'Reference' else f'{v[0]:.1f}', (max(v), y+dy), (5, 0), textcoords='offset points', va='center', fontsize=7)
for y, t in ((.72, 'Random splits, all related images deleted'), (-4.1, 'Folders of B, identical files deleted'), (-5.95, 'Skin lesions, leaked images deleted')): a.text(.2, y, t, fontsize=7, va='center', style='italic', color=GRAY)
[a.axhline(y, color=LIGHT, lw=.8) for y in (-3.65, -5.5)]; a.set_yticks(Y, [t for t, *_ in D]); a.set_ylim(-7.15, 1.0); a.set_xlim(-.5, 13.4); a.set_xticks(range(0, 13, 2)); a.axvline(0, color=INK, lw=.8); a.set_xlabel('Accuracy (percentage points)'); tidy(a)
f.legend(loc='upper center', ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(.53, 1.01), handletextpad=.3, columnspacing=.8); f.savefig(OUT/'figure_4_drop_and_gain.png', facecolor='white')
