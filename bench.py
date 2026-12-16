"""bench.py -- shared helpers for the quasi-static Monte Carlo experiments of the revised paper."""
import time
import numpy as np
import pandas as pd
import gmppt_sim as gs

VMIN_FRAC = 0.076          # lowest reachable PV voltage: (1 - Dmax) * Vdc / Voc_nominal = 0.05 * 200 / 131.5


def gen_patterns(n_s, count, seed, G=(150, 1000), T=(25, 65), n_p=1, bp='schottky', mismatch=None):
    """Random irradiance/temperature per module. mismatch: dict of relative 1-sigma spreads on
    Isc, Voc, Rs (manufacturing) or 'ageing' (30 % of modules with Rs x1.5, Isc x0.92)."""
    rng = np.random.default_rng(seed); out = []
    for _ in range(count):
        Gm = rng.uniform(*G, (n_p, n_s)); Tm = rng.uniform(*T, (n_p, n_s)); params = None
        if mismatch == 'ageing':
            params = [[dict(gs.MOD) for _ in range(n_s)] for _ in range(n_p)]
            for row in params:
                for p in row:
                    if rng.random() < 0.3: p['Rs'] *= 1.5; p['Isc'] *= 0.92
        elif mismatch:
            params = [[dict(gs.MOD) for _ in range(n_s)] for _ in range(n_p)]
            for row in params:
                for p in row:
                    for key, s in mismatch.items(): p[key] *= 1 + s * rng.standard_normal()
        out.append(gs.PVArray(Gm if n_p > 1 else Gm[0], Tm if n_p > 1 else Tm[0], params=params, bp=bp))
    return out


def make(name, Voc0, n_s, seed=0, n_p=1, **kw):
    """Factory for all trackers. kw goes to BSAPO (or the detector of the others)."""
    f = {
        'P&O': lambda: gs.ConvPO(Voc0),
        'INC': lambda: gs.ConvINC(Voc0),
        'Full scan': lambda: gs.FullScan(Voc0, **kw),
        '0.8Voc scan': lambda: gs.Scan08Voc(Voc0, n_s, **kw),
        'E-0.8Voc scan': lambda: gs.Scan08VocE(Voc0, n_s, **kw),
        'PSO': lambda: gs.PSO(Voc0, seed=seed, **kw),
        'GWO': lambda: gs.GWO(Voc0, seed=seed, **kw),
        'DE': lambda: gs.DE(Voc0, seed=seed, **kw),
        'BS-AP&O (v1)': lambda: gs.BSAPO(Voc0, settle_tol=1e9, regrow=False, key_measured=False, **kw),
        'BS-AP&O': lambda: gs.BSAPO(Voc0, boundary=True, smart_dir=True, vmin_feas=VMIN_FRAC * Voc0,
                                     I_prior=1.3 * gs.MOD['Isc'] * n_p, **kw),
    }
    return f[name]()


def run_one(ctrl, pv, NS=150, sensor=None, noise=0.005, seed=0):
    vmin = VMIN_FRAC * ctrl.Voc0
    _, Ps = pv.pstar(vmin)
    rng = np.random.default_rng(seed)
    if sensor is None: sensor = gs.Sensor(sv=noise, si=noise, rng=rng)
    t0 = time.perf_counter()
    P = gs.quasi_static(ctrl, pv, NS, sensor=sensor, vmin=vmin)
    tcpu = (time.perf_counter() - t0) / NS
    bad = np.where(P < 0.98 * Ps)[0]; ktr = bad[-1] + 1 if len(bad) else 0
    _, pb = gs.basin_peak(pv, float(np.mean(ctrl.Vhist[-20:])))
    cert = getattr(ctrl, 'certs', None)
    d = dict(ns=(ctrl.searches[0] if ctrl.searches else 0), ktr=(ktr if ktr < NS - 10 else np.nan),
             eta_ss=P[-30:].mean() / Ps, eta_1s=P[:100].mean() / Ps, basin=pb / Ps,
             success=pb / Ps >= 0.99, restarts=len(ctrl.searches), us_per_call=1e6 * tcpu, Pstar=Ps)
    if cert:
        d.update(gap_all=cert[0]['gap_all'], gap_wide=cert[0]['gap_wide'], budget_hit=cert[0]['budget_hit'])
    return d


def wilson(k, n, z=1.96):
    """Wilson 95 % interval for a binomial proportion."""
    if n == 0: return (np.nan, np.nan)
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def summarise(df, by):
    rows = []
    for key, g in df.groupby(by):
        k, n = int(g.success.sum()), len(g); lo, hi = wilson(k, n)
        rows.append(dict(zip(by if isinstance(by, list) else [by], key if isinstance(key, tuple) else [key]),
                         runs=n, capture=k / n, ci_lo=lo, ci_hi=hi,
                         ns_mean=g.ns.mean(), ns_med=g.ns.median(), ns_max=g.ns.max(),
                         ktr_mean=g.ktr.mean(), ktr_sd=g.ktr.std(), ktr_med=g.ktr.median(), ktr_nan=int(g.ktr.isna().sum()),
                         eta1_mean=g.eta_1s.mean(), eta1_p5=g.eta_1s.quantile(0.05),
                         eta_ss_mean=g.eta_ss.mean(), eta_ss_min=g.eta_ss.min(), us=g.us_per_call.mean()))
    return pd.DataFrame(rows)
