"""Wrong labels and the deletion check (Section 3.5): is the drop D after deletion larger than the gain Delta for other reasons than wrong labels?
Usage: python label_effects_on_deletion.py [root of the repository]
Reads the published predictions, weights and answers of the two viewers. Trains nothing."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]; RES = ROOT/'3_results'
images = pd.read_csv(RES/'notebook_3/images.csv', dtype=str); Z = np.load(ROOT/'1_data/stage_cd/split_cd.npz', allow_pickle=False); SCORED = pd.read_csv(ROOT/'1_data/stage_cd/scored_cd.csv')
kinds = sorted(images.category.unique()); read_pred = lambda d: np.load(d/'predictions.npz', allow_pickle=False)['predicted'].astype(int)
# order of the 24 classes: the one of two natural orders that agrees with the predictions
orders = [{f'{c}/{s}': 2*i+j for i, c in enumerate(kinds) for j, s in enumerate(('Fresh', 'Rotten'))}, {f'{c}/{s}': i+12*j for i, c in enumerate(kinds) for j, s in enumerate(('Fresh', 'Rotten'))}]
names = (images.category+'/'+images.label).values; test = Z['00__test']; p0 = read_pred(RES/'stage_cd/pair00__cnx_24_aug__train1')
code = max(orders, key=lambda m: (np.array([m[x] for x in names[test]]) == p0).mean()); y = np.array([code[x] for x in names])
G = [d.name for d in (RES/'stage_G').iterdir() if d.is_dir()]


def run_folder(net, k, t):
    if net == 'vit': return RES/f'stage_V/pair{k:02d}__vit_24_aug__train{t}'
    if net in ('r18_24_aug', 'cnx_24_aug'): return RES/f'stage_cd/pair{k:02d}__{net}__train{t}'
    c = [n for n in G if f'__{k:02d}__' in n and net in n and n.endswith(f'train{t}')]; assert len(c) == 1, (net, k, t, c); return RES/'stage_G'/c[0]


def table(net, splits):
    out = []
    for k in splits:
        q = SCORED[SCORED.pair == k].sort_values('pos'); at = {u: i for i, u in enumerate(Z[f'{k:02d}__test'])}; ix = np.array([at[v] for v in q.pos]); a, b = (read_pred(run_folder(net, k, t))[ix] for t in (1, 2)); level = q.level.values
        # control: control image; seen/unseen: prediction with/without relatives in training (for control images: of the two models)
        out.append(pd.DataFrame(dict(pair=k, pos=q.pos.values, y=y[q.pos.values], w=q.weights.values, control=level == 'without', seen=np.where(level == 'T', a, b), unseen=np.where(level == 'T', b, a))))
    return pd.concat(out, ignore_index=True)


NETS = (('ResNet18', 'r18_24_aug', range(10)), ('ConvNeXt-Tiny', 'cnx_24_aug', range(10)), ('MobileNetV2', 'mbv2_24_aug', range(10)), ('DeiT-S/16', 'vit', range(5)))
T = {t: table(m, ks) for t, m, ks in NETS}
# labels rejected by both viewers
key = pd.read_csv(ROOT/'1_data/label_check_key.csv').set_index('code'); A, B = [pd.read_csv(RES/f'label_check/label_check_person_{i}.csv').set_index('code').loc[key.index] for i in (1, 2)]
s = A.state; wrong_state = (s == B.state) & s.isin(['Fresh', 'Rotten']) & (s != key.label); wrong_kind = (A.category == B.category) & (A.category != 'Unsure') & (A.category != key.category); wrong = wrong_state | wrong_kind
right = (s == key.label) & (B.state == key.label) & (A.category == key.category) & (B.category == key.category)
corrected = {int(r.pos): code[f"{A.category[i] if wrong_kind[i] else r.category}/{s[i] if wrong_state[i] else r.label}"] for i, r in key[wrong].iterrows()}; doubtful = set(key.pos[~right])
# control images missed by all three convolutional networks with either training set
S = None
for t in ('ResNet18', 'ConvNeXt-Tiny', 'MobileNetV2'):
    q = T[t][T[t].control].set_index(['pair', 'pos']); w = (q.seen != q.y) & (q.unseen != q.y); S = w if S is None else S & w
missed = set(S[S].index); print(f'control images missed by all three networks: {len(missed)} cases, {len({v for _, v in missed})} images; labels corrected: {len(corrected)}; wrong or unclear: {len(doubtful)}')


def scenario(title, correct_labels=False, leave_out=False, share=0.):   # share: part of the missed control images whose label is assumed wrong and whose prediction is then right
    n = total = 0; out = []
    for t, D in T.items():
        D = D[~D.pos.isin(doubtful)].copy() if leave_out else D.copy(); r = []
        if correct_labels: D['y'] = [corrected.get(v, yy) for v, yy in zip(D.pos, D.y)]
        for k, g in D.groupby('pair'):
            a, c = g[~g.control], g[g.control]; wa, wc = a.w.sum(), c.w.sum(); w = wa/(wa+wc); seen = (a.w*(a.seen == a.y)).sum()/wa; unseen = (a.w*(a.unseen == a.y)).sum()/wa
            r0 = (c.w*((c.seen == c.y)*.5+(c.unseen == c.y)*.5)).sum()/wc + share*(c.w.values*np.array([(k, v) in missed for v in c.pos])).sum()/wc
            r.append((w*seen+(1-w)*r0-r0, w*(seen-unseen)))
        r = 100*np.array(r); n += (r[:, 0] > r[:, 1]).sum(); total += len(r); out.append(f'{t} D {r[:,0].mean():.2f}, gain {r[:,1].mean():.2f}, factor {r[:,0].mean()/r[:,1].mean():.2f}')
    print(f'{title}: D > gain in {n}/{total} pairs | '+' | '.join(out))


scenario('labels as published'); scenario('20 labels corrected', correct_labels=True); scenario('wrong or unclear images left out', leave_out=True)
scenario('+ 19/83 of the missed control images wrong', True, share=19/83); scenario('+ 37/83 of them wrong', True, share=37/83); scenario('+ all of them wrong', True, share=1.)
