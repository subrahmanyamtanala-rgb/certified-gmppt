"""run_revision.py -- experiments added in the revision of the BS-AP&O GMPPT paper.
Each exp_* function writes its CSV files to ./data_rev and returns a DataFrame.
Run everything:  python run_revision.py   (about 15-25 min on one core)."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import gmppt_sim as gs
import bench

OUT = Path(__file__).resolve().parent / 'data_rev'; OUT.mkdir(exist_ok=True)
ROBUST = dict(vr=0.01, va=0.0, ir=0.01, ia=0.0)       # 2-sigma bound for 0.5 % relative noise
METH_A = ['P&O', 'INC', '0.8Voc scan', 'Full scan', 'PSO', 'GWO', 'DE', 'BS-AP&O (v1)', 'BS-AP&O']


def _kw(nm):
    return dict(err=ROBUST) if nm == 'BS-AP&O' else {}


# ---------------------------------------------------------------- A: methods x string size
def exp_A(sizes={4: 300, 8: 300, 12: 300, 16: 200, 20: 200}, NS=200):
    rows = []
    for n, cnt in sizes.items():
        for j, pv in enumerate(bench.gen_patterns(n, cnt, seed=1000 + n)):
            for nm in METH_A:
                c = bench.make(nm, pv.Voc, n, seed=j, **_kw(nm))
                d = bench.run_one(c, pv, NS=NS, noise=0.005, seed=j)
                d.update(n=n, trial=j, method=nm, npeaks=len(pv.peaks()[0])); rows.append(d)
    A = pd.DataFrame(rows); A.to_csv(OUT / 'A_montecarlo_methods.csv', index=False)
    bench.summarise(A, ['n', 'method']).to_csv(OUT / 'A_summary.csv', index=False)
    return A


# ---------------------------------------------------------------- B: sensor errors
def sensor_cases(Voc):
    q10v, q10i = 1.2 * Voc / 1024, 15.0 / 1024
    q12v, q12i = 1.2 * Voc / 4096, 15.0 / 4096
    return {
        'noise 0.5%':   (dict(sv=.005, si=.005), dict(vr=.01, ir=.01)),
        'noise 1%':     (dict(sv=.01, si=.01), dict(vr=.02, ir=.02)),
        'noise 2%':     (dict(sv=.02, si=.02), dict(vr=.04, ir=.04)),
        'noise 3%':     (dict(sv=.03, si=.03), dict(vr=.06, ir=.06)),
        'I offset -0.1 A': (dict(sv=.005, si=.005, off_i=-0.1), dict(vr=.01, ir=.01, ia=0.1)),
        'I offset -0.3 A': (dict(sv=.005, si=.005, off_i=-0.3), dict(vr=.01, ir=.01, ia=0.3)),
        'I offset +0.3 A': (dict(sv=.005, si=.005, off_i=+0.3), dict(vr=.01, ir=.01, ia=0.3)),
        'V gain -2%':   (dict(sv=.005, si=.005, gain_v=0.98), dict(vr=.03, ir=.01)),
        'ADC 10 bit':   (dict(bits=10, vfs=1.2 * Voc, ifs=15.0), dict(va=q10v / 2, ia=q10i / 2)),
        'ADC 12 bit':   (dict(bits=12, vfs=1.2 * Voc, ifs=15.0), dict(va=q12v / 2, ia=q12i / 2)),
        'combined':     (dict(sv=.01, si=.01, off_i=-0.2, gain_v=1.01, bits=10, vfs=1.2 * Voc, ifs=15.0),
                         dict(vr=.03, ir=.02, ia=0.2 + q10i / 2, va=q10v / 2)),
    }


def exp_B(n=8, cnt=300, NS=200):
    pats = bench.gen_patterns(n, cnt, seed=2008); rows = []
    for j, pv in enumerate(pats):
        for case, (sk, ek) in sensor_cases(pv.Voc).items():
            err = {**dict(vr=0, va=0, ir=0, ia=0), **ek}
            for nm, kw in [('BS-AP&O naive', dict(err=None)), ('BS-AP&O robust', dict(err=err)),
                           ('Full scan', {}), ('PSO', {}), ('GWO', {}), ('0.8Voc scan', {})]:
                base = 'BS-AP&O' if nm.startswith('BS') else nm
                c = bench.make(base, pv.Voc, n, seed=j, **kw)
                sen = gs.Sensor(rng=np.random.default_rng(j), **sk)
                d = bench.run_one(c, pv, NS=NS, sensor=sen)
                d.update(case=case, method=nm, trial=j); rows.append(d)
    B = pd.DataFrame(rows); B.to_csv(OUT / 'B_sensor_errors.csv', index=False)
    bench.summarise(B, ['case', 'method']).to_csv(OUT / 'B_summary.csv', index=False)
    return B


# ---------------------------------------------------------------- C: boundaries, budget, sensitivity, seeds
def edge_patterns():
    """Strings in which the global peak lies close to the lower end of the range."""
    out = []
    for n in (8, 12, 16):
        for dim in (100, 150, 200):
            G = [1000] + [dim] * (n - 1); out.append((f'{n} mod, 1 bright, {dim}', n, gs.PVArray(G)))
            G = [1000, 1000] + [dim] * (n - 2); out.append((f'{n} mod, 2 bright, {dim}', n, gs.PVArray(G)))
    return out


def exp_C_boundary(cnt=200, NS=200):
    rows = []
    rand = [(f'random {j}', 8, pv) for j, pv in enumerate(bench.gen_patterns(8, cnt, seed=3008))]
    for tag, n, pv in rand + edge_patterns():
        vmin = bench.VMIN_FRAC * pv.Voc
        for lo, hi in [(0.05, 0.95), (0.15, 0.95), (0.25, 0.95), (0.05, 0.85), (0.05, 0.75), (0.25, 0.75)]:
            for nm in ['BS-AP&O (v1)', 'BS-AP&O']:
                c = bench.make(nm, pv.Voc, n, lo=lo, hi=hi, **_kw(nm))
                d = bench.run_one(c, pv, NS=NS, noise=0.005, seed=0)
                d.update(case=tag, edge=not tag.startswith('random'), n=n, lo=lo, hi=hi, method=nm,
                         vgmpp_frac=pv.pstar(vmin)[0] / pv.Voc)
                rows.append(d)
    C = pd.DataFrame(rows); C.to_csv(OUT / 'C1_boundary.csv', index=False); return C


def exp_C_budget(cnt=200, NS=200):
    rows = []
    for n in (8, 12):
        for j, pv in enumerate(bench.gen_patterns(n, cnt, seed=4000 + n)):
            for K in (6, 8, 10, 12, 16, 20, 40):
                c = bench.make('BS-AP&O', pv.Voc, n, max_search=K, err=ROBUST)
                d = bench.run_one(c, pv, NS=NS, noise=0.005, seed=j); d.update(n=n, K=K, trial=j); rows.append(d)
    C = pd.DataFrame(rows); C.to_csv(OUT / 'C2_budget.csv', index=False); return C


def exp_C_sens(cnt=200, NS=200):
    rows = []
    for n in (4, 8, 12):
        pats = bench.gen_patterns(n, cnt, seed=5000 + n)
        for wmin in (0.01, 0.02, 0.03, 0.05):
            for delta in (0.0, 0.01, 0.03):
                for j, pv in enumerate(pats):
                    c = bench.make('BS-AP&O', pv.Voc, n, wmin_frac=wmin, delta=delta, err=ROBUST)
                    d = bench.run_one(c, pv, NS=NS, noise=0.005, seed=j); d.update(n=n, wmin=wmin, delta=delta); rows.append(d)
    C = pd.DataFrame(rows); C.to_csv(OUT / 'C3_sensitivity.csv', index=False); return C


def exp_C_seeds(cnt=300, NS=200):
    rows = []
    for pseed in (11, 22, 33):
        for nseed in (0, 1):
            for j, pv in enumerate(bench.gen_patterns(8, cnt, seed=pseed)):
                for nm in ['0.8Voc scan', 'Full scan', 'PSO', 'GWO', 'BS-AP&O']:
                    c = bench.make(nm, pv.Voc, 8, seed=j + 1000 * nseed, **_kw(nm))
                    d = bench.run_one(c, pv, NS=NS, noise=0.005, seed=j + 1000 * nseed)
                    d.update(pattern_seed=pseed, noise_seed=nseed, method=nm); rows.append(d)
    C = pd.DataFrame(rows); C.to_csv(OUT / 'C4_seeds.csv', index=False); return C


# ---------------------------------------------------------------- D: array configurations and module variety
def exp_D(cnt=200, NS=200):
    cfgs = [('2x4 SP', dict(n_s=4, n_p=2)), ('3x6 SP', dict(n_s=6, n_p=3)), ('2x8 SP', dict(n_s=8, n_p=2)),
            ('8S mismatch', dict(n_s=8, mismatch=dict(Isc=0.03, Voc=0.01, Rs=0.10))),
            ('8S ageing', dict(n_s=8, mismatch='ageing')), ('8S pn bypass', dict(n_s=8, bp='pn'))]
    rows = []
    for k, (tag, cfg) in enumerate(cfgs):
        n_s, n_p = cfg['n_s'], cfg.get('n_p', 1)
        pats = bench.gen_patterns(n_s, cnt, seed=6000 + k, n_p=n_p, bp=cfg.get('bp', 'schottky'),
                                  mismatch=cfg.get('mismatch'))
        for j, pv in enumerate(pats):
            for nm in ['0.8Voc scan', 'Full scan', 'PSO', 'GWO', 'BS-AP&O']:
                c = bench.make(nm, pv.Voc, n_s, seed=j, n_p=n_p, **_kw(nm))
                d = bench.run_one(c, pv, NS=NS, noise=0.005, seed=j)
                d.update(config=tag, method=nm, trial=j, npeaks=len(pv.peaks()[0])); rows.append(d)
    D = pd.DataFrame(rows); D.to_csv(OUT / 'D_arrays.csv', index=False)
    bench.summarise(D, ['config', 'method']).to_csv(OUT / 'D_summary.csv', index=False)
    return D


# ---------------------------------------------------------------- E: slow and repeated shading, false restarts
DETECTORS = {
    'fixed':                 dict(),
    'fixed+drift':           dict(drift=True),
    'fixed+drift+periodic':  dict(drift=True, period=500),
    'adaptive+drift+periodic': dict(adaptive_det=True, drift=True, period=500),
}


def _cache(fn):
    memo = {}
    def g(*a):
        if a not in memo: memo[a] = fn(*a)
        return memo[a]
    return g


@_cache
def _string(G):
    return gs.PVArray(list(G))


def scenarios():
    r = lambda G: tuple(int(round(x / 10)) * 10 for x in G)      # 10 W/m2 grid for caching
    def ramp(k):        # E1: modules 3-4 shaded slowly 1000 -> 300 over 10 s, then held
        a = min(k / 1000, 1.0); g = 1000 - 700 * a; return _string(r([1000, 1000, g, g]))
    def cloud(k):       # E2: 8-module string, cloud edge (250 W/m2) crosses one module per second
        G = []
        for m in range(8):
            x = np.clip((k / 100.0) - m, 0, 1)                    # 0 = sunlit, 1 = shaded
            y = np.clip((k / 100.0) - m - 4, 0, 1)                # cloud leaves 4 s later
            G.append(1000 - 750 * (x - y))
        return _string(r(G))
    seq = [(1000, 1000, 1000, 400), (1000, 800, 500, 300), (1000, 1000, 300, 300), (900, 450, 450, 900)]
    def repeated(k):    # E3: pattern changes every 1 s
        return _string(seq[(k // 100) % 4])
    def swap(k):        # E4: modules 3-4 brighten 300 -> 700 over 10 s; the GMPP moves to the other hill
        a = min(k / 1000, 1.0); g = 300 + 400 * a; return _string(r([1000, 1000, g, g]))
    const = lambda k: _string((1000, 1000, 1000, 400))
    return {'E1 slow ramp': (ramp, 1500, 4), 'E2 moving cloud': (cloud, 1300, 8),
            'E3 repeated transitions': (repeated, 1200, 4), 'E4 hidden GMPP shift': (swap, 1500, 4),
            'E5 constant (false restarts)': (const, 6000, 4)}


def exp_E(noises=(0.005, 0.01, 0.02)):
    rows = []
    for sc, (fn, NS, n) in scenarios().items():
        pv0 = fn(0); vmin = bench.VMIN_FRAC * pv0.Voc
        Ps = np.array([fn(k).pstar(vmin)[1] for k in range(NS)])
        for noise in (noises if sc.startswith('E5') else (0.005,)):
            for det, dk in DETECTORS.items():
                for nm in ['BS-AP&O', 'Full scan', 'PSO', '0.8Voc scan']:
                    if nm != 'BS-AP&O' and det not in ('fixed', 'fixed+drift+periodic'): continue
                    kw = dict(dk, **_kw(nm))
                    c = bench.make(nm, pv0.Voc, n, seed=1, **kw)
                    P = gs.quasi_static(c, fn, NS, sensor=gs.Sensor(sv=noise, si=noise, rng=np.random.default_rng(7)), vmin=vmin)
                    rows.append(dict(scenario=sc, noise=noise, detector=det, method=nm, eta=P.sum() / Ps.sum(),
                                     searches=len(c.searches), search_samples=int(np.sum(c.searches)),
                                     reasons=';'.join(c.reasons)))
    E = pd.DataFrame(rows); E.to_csv(OUT / 'E_dynamic.csv', index=False); return E


if __name__ == '__main__':
    for f in (exp_A, exp_B, exp_C_boundary, exp_C_budget, exp_C_sens, exp_C_seeds, exp_D, exp_E):
        t0 = time.time(); f(); print(f.__name__, 'done in %.0f s' % (time.time() - t0))
