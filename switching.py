"""switching.py -- Python driver for the switching-level boost converter model in boost_sw.c.
Compiles the C file on first use (gcc -O3)."""
import ctypes, os, subprocess
from pathlib import Path
import numpy as np
import gmppt_sim as gs

HERE = Path(__file__).resolve().parent
_SO = HERE / 'boost_sw.so'

SW = dict(L=2e-3, RL=0.05, Ron=0.03, VD=0.7, C=470e-6, Cdc=1e-3, Vb=200.0, Rb=0.5,
          fsw=20e3, dt=0.25e-6, fv=150.0, fc=1000.0, Dmin=0.0, Dmax=0.95,
          bits=12, vfs=250.0, ifs=15.0, ffilt=5e3, off_v=0.0, off_i=0.0, gain_v=1.0, gain_i=1.0,
          settle=0.3, Ts=0.01, SR=0.0, ILIM=0.0, IPK=0.0)


def _lib():
    if not _SO.exists() or _SO.stat().st_mtime < (HERE / 'boost_sw.c').stat().st_mtime:
        subprocess.run(['gcc', '-O3', '-march=native', '-shared', '-fPIC', '-o', str(_SO),
                        str(HERE / 'boost_sw.c'), '-lm'], check=True)
    lib = ctypes.CDLL(str(_SO))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.run_period.argtypes = [dp, dp, dp, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                               ctypes.c_int, ctypes.c_int, dp, ctypes.c_int, dp]
    lib.run_period.restype = ctypes.c_int
    return lib


def _ptr(a): return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def params_vector(cfg):
    Nsw = int(round(1.0 / (cfg['fsw'] * cfg['dt'])))
    wv, wc = 2 * np.pi * cfg['fv'], 2 * np.pi * cfg['fc']
    Kpv = cfg['C'] * wv; Kiv = Kpv * wv / 5
    Kpi = cfg['L'] * wc; Kii = Kpi * wc / 5
    return np.array([cfg['L'], cfg['RL'], cfg['Ron'], cfg['VD'], cfg['C'], cfg['Cdc'], cfg['Vb'], cfg['Rb'],
                     Nsw, cfg['dt'], Kpv, Kiv, Kpi, Kii, cfg['Dmin'], cfg['Dmax'], cfg['bits'] or 0,
                     cfg['vfs'], cfg['ifs'], 2 * np.pi * cfg['ffilt'], cfg['off_v'], cfg['off_i'],
                     cfg['gain_v'], cfg['gain_i'], cfg['settle'], cfg['SR'], cfg['ILIM'], cfg['IPK']], dtype=np.float64)


def simulate_sw(ctrl, schedule, t_end, cfg=None, rec_dt=20e-6, noise=0.0, seed=0):
    """schedule: list of (t_start, PVArray). Returns dict with recorded waveforms and per-period data.
    noise: extra relative Gaussian noise added to the per-period MPPT measurements."""
    cfg = dict(SW, **(cfg or {})); lib = _lib(); rng = np.random.default_rng(seed)
    par = params_vector(cfg)
    n_steps = int(round(cfg['Ts'] / cfg['dt'])); rec_every = max(1, int(round(rec_dt / cfg['dt'])))
    max_rec = n_steps // rec_every + 2
    st = np.zeros(13); pv = schedule[0][1]
    st[0] = 0.98 * pv.Voc; st[2] = cfg['Vb']; st[7] = st[0]; st[5] = st[6] = 0.0; st[11] = st[0]
    tabs = {}
    def tab(p):
        key = id(p)
        if key not in tabs: tabs[key] = np.ascontiguousarray(p.Ig, dtype=np.float64)
        return tabs[key]
    nper = int(round(t_end / cfg['Ts'])); vmin = (1 - cfg['Dmax']) * cfg['Vb']
    vref = min(max(ctrl.first(), vmin), 0.99 * ctrl.Voc0)
    recs, per = [], []
    out = np.zeros(5); buf = np.zeros(7 * max_rec)
    si = 0
    for kper in range(nper):
        t = kper * cfg['Ts']
        while si + 1 < len(schedule) and t >= schedule[si + 1][0] - 1e-12:
            si += 1; pv = schedule[si][1]
        It = tab(pv)
        nr = lib.run_period(_ptr(st), _ptr(par), _ptr(It), len(It), pv.V0, pv.dV, float(vref),
                            n_steps, rec_every, _ptr(buf), max_rec, _ptr(out))
        r = buf[:7 * nr].reshape(nr, 7).copy()
        tt = t + np.arange(nr) * rec_every * cfg['dt']
        recs.append(np.column_stack([tt, r, np.full(nr, pv.Pmpp)]))
        vm, im = out[0], out[1]
        if noise: vm *= 1 + noise * rng.standard_normal(); im *= 1 + noise * rng.standard_normal()
        per.append((t, vref, out[2], pv.Pmpp, out[3]))
        vref = ctrl.step(vm, im)
        vref = min(max(vref, vmin), 0.99 * ctrl.Voc0)
        gs._sync(ctrl, vref)
    R = np.vstack(recs)
    per = np.array(per)
    return dict(t=R[:, 0], V=R[:, 1], iL=R[:, 2], I=R[:, 3], Vdc=R[:, 4], D=R[:, 5], P=R[:, 6], Vref=R[:, 7],
                Pg=R[:, 8], tp=per[:, 0], vref_p=per[:, 1], P_p=per[:, 2], Pg_p=per[:, 3], Ploss_p=per[:, 4],
                searches=list(ctrl.searches), iL_peak=float(st[12]))
