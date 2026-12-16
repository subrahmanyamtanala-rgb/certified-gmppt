"""run_revision2.py -- experiments added in the second revision of the BS-AP&O GMPPT paper.

  exp_A2  enhanced 0.8Voc baseline (E-0.8Voc) on the patterns of experiment A
  exp_D2  E-0.8Voc on the array configurations of experiment D
  exp_E2  E-0.8Voc in the dynamic scenarios of experiment E
  exp_C5  statistical validity of the certificate: per-measurement (2 sigma) versus simultaneous
          (Bonferroni) error boxes under Gaussian noise
  exp_G   stability and sensitivity of the adaptive P&O stage (noise x dVmin x M x slope filter)

Each function writes CSV files to ./data_rev. Run all:  python run_revision2.py
Random seeds are fixed in the code (pattern seeds as in run_revision.py; noise seed = trial index)."""
import sys, time
from pathlib import Path
from statistics import NormalDist
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import gmppt_sim as gs
import bench
import run_revision as r1

OUT = Path(__file__).resolve().parent / 'data_rev'; OUT.mkdir(exist_ok=True)
ROBUST = r1.ROBUST


# ---------------------------------------------------------------- error boxes
def box(sigma, z):
    """Relative error box for multiplicative Gaussian noise x_m = x (1 + sigma N):
    |N| <= z  =>  x_m/(1+z sigma) <= x <= x_m/(1-z sigma), so e = z sigma / (1 - z sigma) bounds both sides."""
    e = z * sigma / (1 - z * sigma)
    return dict(vr=e, va=0.0, ir=e, ia=0.0)


def z_simultaneous(alpha, m):
    """Two-sided Bonferroni quantile: P(all of m standard-normal errors within +/- z) >= 1 - alpha."""
    return NormalDist().inv_cdf(1 - alpha / (2 * m))


# ---------------------------------------------------------------- A2 / D2 / E2: enhanced 0.8Voc baseline
def exp_A2(sizes={4: 300, 8: 300, 12: 300, 16: 200, 20: 200}, NS=200):
    rows = []
    for n, cnt in sizes.items():
        for j, pv in enumerate(bench.gen_patterns(n, cnt, seed=1000 + n)):
            c = bench.make('E-0.8Voc scan', pv.Voc, n, seed=j)
            d = bench.run_one(c, pv, NS=NS, noise=0.005, seed=j)
            d.update(n=n, trial=j, method='E-0.8Voc scan', npeaks=len(pv.peaks()[0])); rows.append(d)
    A = pd.DataFrame(rows); A.to_csv(OUT / 'A2_enhanced08.csv', index=False)
    bench.summarise(A, ['n', 'method']).to_csv(OUT / 'A2_summary.csv', index=False)
    return A


def exp_D2(cnt=200, NS=200):
    cfgs = [('2x4 SP', dict(n_s=4, n_p=2)), ('3x6 SP', dict(n_s=6, n_p=3)), ('2x8 SP', dict(n_s=8, n_p=2)),
            ('8S mismatch', dict(n_s=8, mismatch=dict(Isc=0.03, Voc=0.01, Rs=0.10))),
            ('8S ageing', dict(n_s=8, mismatch='ageing')), ('8S pn bypass', dict(n_s=8, bp='pn'))]
    rows = []
    for k, (tag, cfg) in enumerate(cfgs):
        n_s, n_p = cfg['n_s'], cfg.get('n_p', 1)
        pats = bench.gen_patterns(n_s, cnt, seed=6000 + k, n_p=n_p, bp=cfg.get('bp', 'schottky'),
                                  mismatch=cfg.get('mismatch'))
        for j, pv in enumerate(pats):
            c = bench.make('E-0.8Voc scan', pv.Voc, n_s, seed=j, n_p=n_p)
            d = bench.run_one(c, pv, NS=NS, noise=0.005, seed=j)
            d.update(config=tag, method='E-0.8Voc scan', trial=j); rows.append(d)
    D = pd.DataFrame(rows); D.to_csv(OUT / 'D2_enhanced08.csv', index=False)
    bench.summarise(D, ['config', 'method']).to_csv(OUT / 'D2_summary.csv', index=False)
    return D


def exp_E2():
    rows = []
    for sc, (fn, NS, n) in r1.scenarios().items():
        pv0 = fn(0); vmin = bench.VMIN_FRAC * pv0.Voc
        Ps = np.array([fn(k).pstar(vmin)[1] for k in range(NS)])
        for det in ('fixed', 'fixed+drift+periodic'):
            c = bench.make('E-0.8Voc scan', pv0.Voc, n, seed=1, **r1.DETECTORS[det])
            P = gs.quasi_static(c, fn, NS, sensor=gs.Sensor(sv=0.005, si=0.005, rng=np.random.default_rng(7)), vmin=vmin)
            rows.append(dict(scenario=sc, noise=0.005, detector=det, method='E-0.8Voc scan', eta=P.sum() / Ps.sum(),
                             searches=len(c.searches), search_samples=int(np.sum(c.searches)),
                             reasons=';'.join(c.reasons)))
    E = pd.DataFrame(rows); E.to_csv(OUT / 'E2_enhanced08.csv', index=False); return E


# ---------------------------------------------------------------- C5: certificate validity under Gaussian noise
class LogSensor(gs.Sensor):
    """Sensor that also records (true v, true i, measured v, measured i) for every call."""
    def __init__(self, **kw):
        super().__init__(**kw); self.log = []
    def __call__(self, v, i):
        vm, im = super().__call__(v, i); self.log.append((v, i, vm, im)); return vm, im


def exp_C5(cnt=300, n=8, sigmas=(0.005, 0.01, 0.02), alpha=0.05, NS=80):
    K = 40; m = 2 * K                       # at most K stored samples, each with a V and an I measurement
    zs = {'exact (no box)': 0.0, 'per-measurement 2 sigma': 2.0,
          'simultaneous 95%': z_simultaneous(alpha, m), 'simultaneous 99%': z_simultaneous(0.01, m)}
    pats = bench.gen_patterns(n, cnt, seed=7008); rows = []
    for j, pv in enumerate(pats):
        vmin = bench.VMIN_FRAC * pv.Voc; _, Ps = pv.pstar(vmin)
        for s in sigmas:
            for bname, z in zs.items():
                err = box(s, z) if z > 0 else None
                c = bench.make('BS-AP&O', pv.Voc, n, max_search=K, err=err)
                sen = LogSensor(sv=s, si=s, rng=np.random.default_rng(10_000 + j))
                gs.quasi_static(c, pv, NS, sensor=sen, vmin=vmin)
                cert = c.certs[0]; ns = cert['n']
                # true values of every measurement, keyed by the measured (v, i)
                truth = {(vm, im): (vt, it) for vt, it, vm, im in sen.log}
                stored = {(p[0], p[1]): truth.get((p[0], p[1]), (np.nan, np.nan)) for p in cert['samples']}
                log = [(vt, it, vm, im) for (vm, im), (vt, it) in stored.items()]   # samples used by the bound
                e = c.e
                lo = [((vm * (1 - e['vr']) - e['va']) * (im * (1 - e['ir']) - e['ia']), vm, im)
                      for (vm, im) in [(p[0], p[1]) for p in cert['samples']]]
                plo, vm_b, im_b = max(lo)
                vt_b, it_b = stored.get((vm_b, im_b), (np.nan, np.nan))
                Ptrue_b = vt_b * it_b
                inbox = all((vt <= vm * (1 + e['vr']) + 1e-12 and vt >= vm * (1 - e['vr']) - 1e-12 and
                             it <= im * (1 + e['ir']) + 1e-12 and it >= im * (1 - e['ir']) - 1e-12)
                            for vt, it, vm, im in log)
                _, pb = gs.basin_peak(pv, vt_b)
                rows.append(dict(trial=j, sigma=s, box=bname, z=z, e=e['vr'], ns=ns, gamma=cert['gap_all'],
                                 budget_hit=cert['budget_hit'], valid=Ps <= cert['gap_all'] * Ptrue_b * (1 + 1e-9),
                                 all_in_box=inbox, true_ratio=Ps / Ptrue_b, success=pb / Ps >= 0.99))
    C = pd.DataFrame(rows); C.to_csv(OUT / 'C5_certificate.csv', index=False)
    S = C.groupby(['sigma', 'box']).agg(runs=('valid', 'size'), z=('z', 'first'), e=('e', 'first'),
                                        valid=('valid', 'mean'), all_in_box=('all_in_box', 'mean'),
                                        capture=('success', 'mean'), ns_mean=('ns', 'mean'),
                                        budget=('budget_hit', 'mean'), gamma_med=('gamma', 'median'),
                                        gamma_p90=('gamma', lambda x: x.quantile(0.9)),
                                        true_ratio_med=('true_ratio', 'median')).reset_index()
    S.to_csv(OUT / 'C5_summary.csv', index=False)
    return C, S


# ---------------------------------------------------------------- G: adaptive P&O stability and sensitivity
def exp_G(cnt=200, n=8, NS=400, W=200):
    pats = bench.gen_patterns(n, cnt, seed=8008)
    info = []
    for pv in pats:
        vmin = bench.VMIN_FRAC * pv.Voc; Vp, Pp = pv.peaks()
        Pp = np.sort(np.asarray(Pp))[::-1]
        info.append((vmin, pv.pstar(vmin)[1], len(Pp) > 1 and Pp[1] >= 0.98 * Pp[0]))
    grid = [(s, dvm, M, beta, True) for s in (0.005, 0.01, 0.02, 0.03) for dvm in (0.001, 0.002, 0.005)
            for M in (0.25, 0.5, 1.0) for beta in (0.0, 0.7)]
    grid += [(s, 0.005, 0.0, 0.0, False) for s in (0.005, 0.01, 0.02, 0.03)]     # fixed-step P&O fine stage
    rows = []
    for s, dvm, M, beta, adaptive in grid:
        for j, pv in enumerate(pats):
            vmin, Ps, near = info[j]
            c = bench.make('BS-AP&O', pv.Voc, n, err=ROBUST, dvmin_frac=dvm, M=M, slope_beta=beta,
                           adaptive=adaptive, dvfix_frac=0.005)
            P = gs.quasi_static(c, pv, NS, sensor=gs.Sensor(sv=s, si=s, rng=np.random.default_rng(j)), vmin=vmin)
            V = np.array(c.Vhist); ns = c.searches[0] if c.searches else NS
            Vs = V[ns]                                               # first fine-stage voltage
            v0, _ = gs.basin_peak(pv, Vs); v1, pb = gs.basin_peak(pv, float(np.mean(V[-50:])))
            tail = slice(NS - W, NS)
            rows.append(dict(sigma=s, dvmin=dvm, M=M, beta=beta, adaptive=adaptive, trial=j, near_equal=near,
                             restarts=len(c.searches) - 1, eta_ss=P[tail].mean() / Ps,
                             v_sd=V[tail].std() / pv.Voc, below98=np.mean(P[tail] < 0.98 * Ps),
                             hop=abs(v1 - v0) > 0.01 * pv.Voc, success=pb / Ps >= 0.99))
    G = pd.DataFrame(rows); G.to_csv(OUT / 'G_stability.csv', index=False)
    S = G.groupby(['sigma', 'adaptive', 'dvmin', 'M', 'beta']).agg(
        eta_ss=('eta_ss', 'mean'), v_sd=('v_sd', 'mean'), below98=('below98', 'mean'), hop=('hop', 'mean'),
        restarts=('restarts', 'mean'), capture=('success', 'mean')).reset_index()
    S.to_csv(OUT / 'G_summary.csv', index=False)
    N = G[G.near_equal].groupby(['sigma', 'adaptive', 'dvmin', 'M', 'beta']).agg(
        runs=('hop', 'size'), hop=('hop', 'mean'), capture=('success', 'mean')).reset_index()
    N.to_csv(OUT / 'G_near_equal.csv', index=False)
    return G, S, N


if __name__ == '__main__':
    for f in (exp_A2, exp_D2, exp_E2, exp_C5, exp_G):
        t0 = time.time(); f(); print(f.__name__, 'done in %.0f s' % (time.time() - t0))
