"""run_switching.py -- switching-level converter tests (static patterns and dynamic profile)."""
import sys, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import gmppt_sim as gs
import switching as sw
import bench

OUT = Path(__file__).resolve().parent / 'data_rev'; OUT.mkdir(exist_ok=True)
PAT = {'PSC-1': [1000] * 4, 'PSC-2': [1000, 1000, 1000, 400], 'PSC-3': [1000, 800, 500, 300],
       'PSC-4': [1000, 1000, 300, 300], 'PSC-5': [900, 450, 450, 900]}
METH = ['P&O', '0.8Voc scan', 'E-0.8Voc scan', 'Full scan', 'PSO', 'GWO', 'DE', 'BS-AP&O']
# converter protection used in the second revision: reference slew-rate limit 10 V/ms,
# current-reference limit 12 A, cycle-by-cycle peak-current limit 14 A
PROTECT = dict(SR=10e3, ILIM=12.0, IPK=14.0)
ROBUST = dict(vr=0.01, va=0.0, ir=0.01, ia=0.0)


def seg_metrics(r, t0, t1, Pg, Ts=0.01):
    m = (r['tp'] >= t0 - 1e-9) & (r['tp'] < t1 - 1e-9); pk = r['P_p'][m]
    bad = np.where(pk < 0.98 * Pg)[0]
    ttr = (bad[-1] + 1) * Ts if len(bad) else 0.0
    if len(bad) and bad[-1] >= len(pk) - 5: ttr = np.nan
    mw = (r['t'] >= t1 - 0.2) & (r['t'] < t1)
    tail = (r['t'] >= t1 - 0.002) & (r['t'] < t1)
    mm = (r['t'] >= t0) & (r['t'] < t1)
    return dict(t_track=ttr, eta=pk.mean() / Pg, eta_ss=pk[-20:].mean() / Pg,
                v_sd=r['V'][mw].std(), iL_pp=np.ptp(r['iL'][tail]), vdc_min=r['Vdc'][mm].min(), vdc_max=r['Vdc'][mm].max(),
                dsat=np.mean((r['D'][mm] >= 0.949) | (r['D'][mm] <= 0.001)),
                conv_eff=1 - r['Ploss_p'][m].mean() / max(pk.mean(), 1e-9))


def make(nm, Voc0):
    kw = dict(err=ROBUST) if nm == 'BS-AP&O' else {}
    return bench.make(nm, Voc0, 4, seed=1, **kw)


def exp_F(T_static=1.5, noise=0.003, cfg=None, tag='', methods=None):
    methods = methods or METH
    pvs = {k: gs.PVArray(g) for k, g in PAT.items()}; Voc0 = pvs['PSC-1'].Voc
    rows, keep = [], {}
    for k, pv in pvs.items():
        for nm in methods:
            c = make(nm, Voc0); r = sw.simulate_sw(c, [(0.0, pv)], T_static, cfg=cfg, noise=noise, seed=3)
            d = seg_metrics(r, 0.0, T_static, pv.Pmpp)
            _, pb = gs.basin_peak(pv, float(r['V'][r['t'] > T_static - 0.2].mean()))
            d.update(pattern=k, method=nm, Pg=pv.Pmpp, iL_peak=r['iL_peak'], ns=(c.searches[0] if c.searches else 0), gmpp=pb / pv.Pmpp >= 0.99)
            rows.append(d)
            if k == 'PSC-3' and nm in ('BS-AP&O', 'Full scan'): keep[('static', nm)] = r
    S = pd.DataFrame(rows); S.to_csv(OUT / f'F_switching_static{tag}.csv', index=False)
    sched = [(0.0, pvs['PSC-2']), (1.5, pvs['PSC-3']), (3.0, pvs['PSC-4']), (4.5, gs.PVArray([600] * 4))]
    T = 6.0; bounds = [s[0] for s in sched] + [T]; rows = []
    for nm in methods:
        c = make(nm, Voc0); r = sw.simulate_sw(c, sched, T, cfg=cfg, noise=noise, seed=3)
        for j, (ta, pv) in enumerate(sched):
            d = seg_metrics(r, ta, bounds[j + 1], pv.Pmpp)
            mm = (r['t'] >= ta) & (r['t'] < bounds[j + 1])
            d.update(method=nm, segment=j + 1, iL_max_rec=r['iL'][mm].max()); rows.append(d)
        Pg = np.concatenate([np.full(int(round((bounds[j + 1] - s[0]) / 0.01)), s[1].Pmpp) for j, s in enumerate(sched)])
        rows.append(dict(method=nm, segment='all', eta=r['P_p'].sum() / Pg.sum(),
                         Eloss=(Pg.sum() - r['P_p'].sum()) * 0.01, searches=';'.join(map(str, c.searches)), iL_peak=r['iL_peak']))
        keep[('dyn', nm)] = {k2: v for k2, v in r.items() if k2 in ('t', 'V', 'iL', 'Vdc', 'D', 'P', 'Pg', 'Vref')} \
            if nm in ('BS-AP&O', 'Full scan', 'PSO', '0.8Voc scan', 'E-0.8Voc scan', 'P&O', 'GWO') else None
    Dy = pd.DataFrame(rows); Dy.to_csv(OUT / f'F_switching_dynamic{tag}.csv', index=False)
    if tag: return S, Dy, keep
    # averaged-model cross-check for the proposed method
    rows = []
    for k, pv in pvs.items():
        c = make('BS-AP&O', Voc0); ra = gs.simulate(c, [(0.0, pv)], T_static)
        rows.append(dict(pattern=k, model='averaged', ns=c.searches[0], eta=np.mean(ra['P']) / pv.Pmpp,
                         eta_ss=ra['P'][ra['t'] > T_static - 0.2].mean() / pv.Pmpp))
    pd.DataFrame(rows).to_csv(OUT / 'F_averaged_crosscheck.csv', index=False)
    return S, Dy, keep


def exp_F_protection(noise=0.003):
    """BS-AP&O on the dynamic profile for several reference slew-rate and current-limit settings."""
    pvs = {k: gs.PVArray(g) for k, g in PAT.items()}; Voc0 = pvs['PSC-1'].Voc
    sched = [(0.0, pvs['PSC-2']), (1.5, pvs['PSC-3']), (3.0, pvs['PSC-4']), (4.5, gs.PVArray([600] * 4))]
    T = 6.0; bounds = [s[0] for s in sched] + [T]
    Pg = np.concatenate([np.full(int(round((bounds[j + 1] - s[0]) / 0.01)), s[1].Pmpp) for j, s in enumerate(sched)])
    rows = []
    for SR in (0.0, 20e3, 10e3, 5e3):
        for ilim, ipk in ((0.0, 0.0), (12.0, 14.0)):
            cfg = dict(SR=SR, ILIM=ilim, IPK=ipk)
            c = make('BS-AP&O', Voc0); r = sw.simulate_sw(c, sched, T, cfg=cfg, noise=noise, seed=3)
            segs = [seg_metrics(r, ta, bounds[j + 1], pv.Pmpp) for j, (ta, pv) in enumerate(sched)]
            rows.append(dict(SR_V_per_ms=SR / 1e3, ILIM=ilim, IPK=ipk, eta=r['P_p'].sum() / Pg.sum(),
                             Eloss=(Pg.sum() - r['P_p'].sum()) * 0.01, iL_peak=r['iL_peak'],
                             searches=';'.join(map(str, c.searches)),
                             t_track=';'.join(f"{d['t_track']:.2f}" for d in segs),
                             t_track_max=np.nanmax([d['t_track'] for d in segs]),
                             vdc_max=max(d['vdc_max'] for d in segs), dsat=np.mean([d['dsat'] for d in segs])))
    X = pd.DataFrame(rows); X.to_csv(OUT / 'F_protection_sweep.csv', index=False); return X


if __name__ == '__main__':
    S, Dy, keep = exp_F()
    with open(OUT / 'F_waveforms.pkl', 'wb') as fh: pickle.dump(keep, fh)
    S2, Dy2, keep2 = exp_F(cfg=PROTECT, tag='_protected')
    with open(OUT / 'F_waveforms_protected.pkl', 'wb') as fh: pickle.dump(keep2, fh)
    print(exp_F_protection().round(4).to_string())
    print(S.round(4).to_string()); print(Dy.round(4).to_string())
