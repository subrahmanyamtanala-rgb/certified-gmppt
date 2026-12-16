"""
gmppt_sim.py  --  PV arrays with bypass diodes, converter models and MPPT controllers for the
BS-AP&O global MPPT study (revised version).

Contents
  * module_IV / PVArray : single-diode KC200GT model (Villalva et al., IEEE TPEL 2009) with bypass
    diode; series strings, parallel strings (with blocking diodes), per-module parameter mismatch.
  * Sensor               : Gaussian noise, offset, gain error and ADC quantisation on V and I.
  * Controllers          : ConvPO, ConvINC, FullScan, Scan08Voc, PSO, GWO, DE and the proposed BSAPO
    (branch-and-bound binary search + adaptive P&O) with boundary-safe search, noise-aware bound,
    search budget certificate and three change detectors.
  * simulate()           : averaged boost converter with cascaded control (10 us Euler).
  * quasi_static()       : algorithm-level test (each MPPT period lands on the commanded voltage).
  The switching-level converter model is in switching.py / boost_sw.c.
"""
import numpy as np

q, kB = 1.602176634e-19, 1.380649e-23
MOD = dict(Ns=54, Isc=8.21, Voc=32.9, Kv=-0.123, Ki=0.0032, Rs=0.221, Rp=415.405, a=1.3)
BYPASS = {'schottky': dict(Isd=1e-5, nd=1.0, Rsd=0.02),     # forward drop about 0.3-0.4 V at 8 A
          'pn':       dict(Isd=1e-9, nd=1.5, Rsd=0.02)}     # forward drop about 0.8 V at 8 A


def module_IV(G, T=25.0, p=MOD, bp='schottky', Vgrid=None):
    """Module + antiparallel bypass diode. Returns (V, I) with I decreasing in V."""
    Tk = T + 273.15; dT = Tk - 298.15
    Vt = p['Ns'] * kB * Tk / q
    Ipvn = (p['Rs'] + p['Rp']) / p['Rp'] * p['Isc']
    Ipv = (Ipvn + p['Ki'] * dT) * G / 1000.0
    I0 = (p['Isc'] + p['Ki'] * dT) / (np.exp((p['Voc'] + p['Kv'] * dT) / (p['a'] * Vt)) - 1.0)
    if Vgrid is None:
        Vgrid = np.linspace(-1.5, p['Voc'] + p['Kv'] * dT + 0.5, 4000)
    I = np.full_like(Vgrid, Ipv)
    for _ in range(60):                      # Newton on the implicit single-diode equation
        Vd = Vgrid + p['Rs'] * I
        e = np.exp(np.clip(Vd / (p['a'] * Vt), -50, 50))
        f = Ipv - I0 * (e - 1.0) - Vd / p['Rp'] - I
        df = -I0 * e * p['Rs'] / (p['a'] * Vt) - p['Rs'] / p['Rp'] - 1.0
        I = I - f / df
    # bypass diode with series resistance: solve Ib = Isd*(exp((-V - Rsd*Ib)/(nd*Vt)) - 1) by Newton
    # (a plain fixed-point iteration diverges once the diode conducts a few amperes)
    b = BYPASS[bp]; nvt = b['nd'] * 0.02569; Ib = np.zeros_like(Vgrid)
    for _ in range(100):
        ex = np.exp(np.clip((-Vgrid - b['Rsd'] * Ib) / nvt, -50, 50))
        f = Ib - b['Isd'] * (ex - 1.0)
        df = 1.0 + b['Isd'] * ex * b['Rsd'] / nvt
        Ib = np.maximum(Ib - f / df, 0.0)
    return Vgrid, I + Ib


class PVArray:
    """n_p parallel strings of n_s modules (each with a bypass diode); each string has a blocking
    diode, so string current is >= 0. G, T: arrays of shape (n_s,) or (n_p, n_s).
    params: optional nested list of per-module parameter dicts (mismatch / ageing).
    I(V) is tabulated on a uniform voltage grid."""
    def __init__(self, G, T=None, params=None, bp='schottky', dV=0.01):
        G = np.atleast_2d(np.asarray(G, float)); n_p, n_s = G.shape
        T = np.full_like(G, 25.0) if T is None else np.atleast_2d(np.asarray(T, float)) * np.ones_like(G)
        strings = []
        for s in range(n_p):
            mods = [module_IV(G[s, k], T[s, k], MOD if params is None else params[s][k], bp) for k in range(n_s)]
            Imax = min(max(m[1].max() for m in mods), 1.02 * max(np.interp(0.0, m[0], m[1]) for m in mods)) + 0.05
            Ig = np.linspace(0.0, Imax, 6000); Vs = np.zeros_like(Ig)
            for Vm, Im in mods:
                Vs += np.interp(Ig, Im[::-1], Vm[::-1])
            strings.append((Ig, Vs))
        self.Voc = max(Vs[0] for Ig, Vs in strings)
        self.V0, self.dV = -2.0, dV
        self.Vg = np.arange(self.V0, self.Voc + 1.0, dV)
        Itot = np.zeros_like(self.Vg)
        for Ig, Vs in strings:
            Is = np.interp(self.Vg, Vs[::-1], Ig[::-1], left=Ig[-1], right=0.0)
            Itot += np.where(self.Vg > Vs[0], 0.0, Is)
        self.Ig = Itot; self.P = self.Vg * self.Ig
        k = np.argmax(self.P); self.Vmpp, self.Pmpp = self.Vg[k], self.P[k]
        self._I = self.Ig.tolist(); self._n = len(self._I)
        self.G, self.T, self.shape = G, T, (n_p, n_s)

    def I(self, V):
        x = (V - self.V0) / self.dV; k = int(x)
        if k < 0: return self._I[0], 0.0
        if k >= self._n - 1: return 0.0, 0.0
        f = x - k; a, b = self._I[k], self._I[k + 1]
        return a + f * (b - a), (b - a) / self.dV

    def peaks(self, rel=0.02):
        P = self.P; m = (P[1:-1] > P[:-2]) & (P[1:-1] >= P[2:]) & (P[1:-1] > rel * self.Pmpp)
        idx = np.where(m)[0] + 1
        return self.Vg[idx], P[idx]

    def pstar(self, vmin=0.0, vmax=None):
        """Global maximum over the converter-reachable voltage range [vmin, vmax]."""
        vmax = self.Voc if vmax is None else vmax
        m = (self.Vg >= vmin) & (self.Vg <= vmax)
        k = np.argmax(np.where(m, self.P, -1)); return self.Vg[k], self.P[k]


def StringPV(G, T=None, **kw):
    """Backward-compatible constructor for a single series string."""
    return PVArray(G, T, **kw)


def basin_peak(pv, V):
    """Local maximum of the true P-V curve reached by hill-climbing from voltage V."""
    P = pv.P; k = int(np.clip(round((V - pv.V0) / pv.dV), 1, len(P) - 2))
    while True:
        if P[k + 1] > P[k]: k += 1
        elif P[k - 1] > P[k]: k -= 1
        else: return pv.Vg[k], P[k]


class Sensor:
    """Measured value = quantise(gain*(true + offset) * (1 + sigma*N(0,1)))."""
    def __init__(self, sv=0.0, si=0.0, off_v=0.0, off_i=0.0, gain_v=1.0, gain_i=1.0,
                 bits=None, vfs=None, ifs=None, rng=None):
        self.sv, self.si, self.ov, self.oi, self.gv, self.gi = sv, si, off_v, off_i, gain_v, gain_i
        self.bits, self.vfs, self.ifs = bits, vfs, ifs
        self.rng = rng or np.random.default_rng(0)
    def __call__(self, v, i):
        vm = self.gv * (v + self.ov); im = self.gi * (i + self.oi)
        if self.sv: vm *= 1 + self.sv * self.rng.standard_normal()
        if self.si: im *= 1 + self.si * self.rng.standard_normal()
        if self.bits:
            qv = self.vfs / 2 ** self.bits; qi = self.ifs / 2 ** self.bits
            vm = round(vm / qv) * qv; im = round(im / qi) * qi
        return vm, im


# ============================================================ controllers
class _Base:
    """step(v, i) is called once per MPPT period with averaged measurements of the operating point
    produced by the previous reference; it returns the next voltage reference.

    Change detector (used by every global method):
      fixed    : restart when |P_k - Pbar| > eps * Pbar  (Pbar: exponential average)
      adaptive : threshold max(eps_min, kappa * sigma_P / Pbar), sigma_P estimated online
      drift    : also restart when Pbar has drifted by more than eps_drift from its value at lock
      period   : also restart every `period` tracking samples
    The detector is armed `arm_after` samples after the fine stage starts."""
    def __init__(self, Voc0, eps=0.10, adaptive_det=False, eps_min=0.03, kappa=5.0,
                 drift=False, eps_drift=0.10, period=None, arm_after=10):
        self.Voc0 = Voc0; self.nsearch = 0; self.searches = []; self.mode = 'search'
        self.eps, self.adet, self.eps_min, self.kappa = eps, adaptive_det, eps_min, kappa
        self.drift, self.eps_drift, self.period, self.arm_after = drift, eps_drift, period, arm_after
        self.reasons = []; self._reset_guard()
    def _reset_guard(self):
        self.Ptrk = None; self.Plock = None; self.var = 0.0; self.ktrk = 0
    def _track_guard(self, p):
        self.ktrk += 1
        if self.ktrk < self.arm_after: return False
        if self.Ptrk is None:
            self.Ptrk = p; self.Plock = p; return False
        thr = self.eps
        if self.adet:
            sig = np.sqrt(self.var) / max(self.Ptrk, 1e-9)
            thr = max(self.eps_min, self.kappa * sig) if self.ktrk > self.arm_after + 10 else self.eps
        reason = None
        if abs(p - self.Ptrk) > thr * self.Ptrk: reason = 'step'
        elif self.drift and abs(self.Ptrk - self.Plock) > self.eps_drift * self.Plock: reason = 'drift'
        elif self.period and self.ktrk >= self.period: reason = 'period'
        if reason:
            self.reasons.append(reason); self._reset_guard(); return True
        self.var = 0.95 * self.var + 0.05 * (p - self.Ptrk) ** 2
        self.Ptrk = 0.9 * self.Ptrk + 0.1 * p
        return False


class PO:
    """Fixed-step P&O used as a local tracker and as the fine stage of the scan/metaheuristic methods."""
    def __init__(self, v0, dv):
        self.v = v0; self.dv = dv; self.dir = 1; self.pp = None
    def step(self, v, i):
        p = v * i
        if self.pp is not None and p < self.pp: self.dir = -self.dir
        self.pp = p; self.v += self.dir * self.dv; return self.v


class ConvPO(_Base):
    name = 'P&O'
    def __init__(self, Voc0, dv_frac=0.005, **kw):
        super().__init__(Voc0, **kw); self.po = PO(0.8 * Voc0, dv_frac * Voc0); self.mode = 'track'
    def first(self): return self.po.v
    def step(self, v, i): return self.po.step(v, i)


class ConvINC(_Base):
    """Fixed-step incremental conductance (local tracker)."""
    name = 'INC'
    def __init__(self, Voc0, dv_frac=0.005, tol=0.01, **kw):
        super().__init__(Voc0, **kw); self.v = 0.8 * Voc0; self.dv = dv_frac * Voc0
        self.tol = tol; self.pv_ = None; self.pi_ = None; self.mode = 'track'
    def first(self): return self.v
    def step(self, v, i):
        if self.pv_ is not None:
            dV, dI = v - self.pv_, i - self.pi_
            if abs(dV) < 1e-6:
                if dI > 0: self.v += self.dv
                elif dI < 0: self.v -= self.dv
            else:
                g = dI / dV + i / max(v, 1e-6)
                if abs(g) > self.tol * i / max(v, 1e-6):
                    self.v += self.dv if g > 0 else -self.dv
        else:
            self.v += self.dv
        self.pv_, self.pi_ = v, i
        return self.v


class _ScanThenPO(_Base):
    """Visit a list of voltages, go to the best one, then fixed-step P&O; restart on change."""
    def __init__(self, Voc0, dv_frac=0.005, **kw):
        super().__init__(Voc0, **kw); self.dv = dv_frac * Voc0; self._start()
    def _start(self):
        self.mode = 'search'; self.queue = list(self.points()); self.meas = []; self.stage = 0
        self.pending = self.queue.pop(0); self.n_this = 1
    def first(self): return self.pending
    def step(self, v, i):
        if self.mode == 'search':
            self.meas.append((self.pending, v, i))
            if self.queue:
                self.pending = self.queue.pop(0); self.n_this += 1; return self.pending
            mb = max(self.meas, key=lambda m: m[1] * m[2])
            vb = mb[1] if getattr(self, 'key_measured', False) else mb[0]
            more = self.refine(mb) if hasattr(self, 'refine') else []
            if more:
                self.queue = more; self.pending = self.queue.pop(0); self.n_this += 1; return self.pending
            self.searches.append(self.n_this); self.nsearch += self.n_this
            self.mode = 'track'; self.po = PO(vb, self.dv); self._reset_guard()
            return vb
        if self._track_guard(v * i):
            self._start(); return self.pending
        return self.po.step(v, i)


class FullScan(_ScanThenPO):
    name = 'Full scan'
    def __init__(self, Voc0, step_frac=0.01, dv_frac=0.005, **kw):
        self.sf = step_frac; super().__init__(Voc0, dv_frac, **kw)
    def points(self):
        return list(np.arange(0.05, 0.95 + 1e-9, self.sf) * self.Voc0)


class Scan08Voc(_ScanThenPO):
    name = '0.8Voc scan'
    def __init__(self, Voc0, n_mod, Voc_mod=MOD['Voc'], dv_frac=0.005, **kw):
        self.nm, self.Vm = n_mod, Voc_mod; super().__init__(Voc0, dv_frac, **kw)
    def points(self):
        return [0.8 * k * self.Vm for k in range(1, self.nm + 1)]


class Scan08VocE(_ScanThenPO):
    """Enhanced 0.8Voc scan, representative of the improvements proposed in the literature
    (not a reproduction of a specific paper):
      (i)  candidate spacing from the MEASURED string Voc, Voc_m,est = Voc0 / n_mod, which corrects for
           module temperature instead of using the nominal module Voc;
      (ii) local refinement: after the candidate scan, the two best candidates are probed at
           +/- r * Voc_m,est, and the best of all samples is taken;
      (iii) every sample is taken at its measured voltage."""
    name = 'E-0.8Voc scan'
    def __init__(self, Voc0, n_mod, r=0.06, top=2, dv_frac=0.005, **kw):
        self.nm, self.r, self.top, self.key_measured = n_mod, r, top, True
        self.Vm = Voc0 / n_mod
        super().__init__(Voc0, dv_frac, **kw)
    def points(self):
        return [0.8 * k * self.Vm for k in range(1, self.nm + 1)]
    def refine(self, mb):
        if self.stage: return []
        self.stage = 1
        best = sorted(self.meas, key=lambda m: -m[1] * m[2])[:self.top]
        lo, hi = 0.02 * self.Voc0, 0.98 * self.Voc0
        return [min(max(m[0] + s * self.r * self.Vm, lo), hi) for m in best for s in (-1, 1)]


class _PopThenPO(_Base):
    """Population-based global search (one sample per individual), then fixed-step P&O from the best
    point. Stops when all individuals lie within conv_tol*Voc of the best or after max_iter
    generations."""
    def __init__(self, Voc0, Np=5, max_iter=25, conv_tol=0.01, dv_frac=0.005, lo=0.1, hi=0.9, seed=0, **kw):
        super().__init__(Voc0, **kw)
        self.Np, self.max_iter, self.tol, self.dv = Np, max_iter, conv_tol * Voc0, dv_frac * Voc0
        self.lo, self.hi = lo * Voc0, hi * Voc0; self.rng = np.random.default_rng(seed); self._start()
    def _clip(self, x): return np.clip(x, 0.02 * self.Voc0, 0.98 * self.Voc0)
    def _start(self):
        self.mode = 'search'; self.it = 0; self.n_this = 0
        self.x = np.linspace(self.lo, self.hi, self.Np); self.f = np.full(self.Np, -np.inf)
        self.init_pop(); self.queue = list(range(self.Np)); self.cand = self.x.copy(); self.fc = np.zeros(self.Np)
        self.k = self.queue.pop(0); self.n_this = 1
    def first(self): return float(self.cand[self.k])
    def init_pop(self): pass
    def step(self, v, i):
        if self.mode == 'search':
            self.fc[self.k] = v * i
            if not self.queue:
                self.update(); self.it += 1
                bi = int(np.argmax(self.f)); xb = self.x[bi]
                if np.max(np.abs(self.cand - xb)) < self.tol or self.it >= self.max_iter:
                    self.searches.append(self.n_this); self.nsearch += self.n_this
                    self.mode = 'track'; self.po = PO(float(xb), self.dv); self._reset_guard()
                    return float(xb)
                self.cand = self._clip(self.propose()); self.queue = list(range(self.Np))
            self.k = self.queue.pop(0); self.n_this += 1
            return float(self.cand[self.k])
        if self._track_guard(v * i):
            self._start(); return self.first()
        return self.po.step(v, i)


class PSO(_PopThenPO):
    name = 'PSO'
    def __init__(self, Voc0, w=0.4, c1=1.2, c2=1.6, **kw):
        self.w, self.c1, self.c2 = w, c1, c2; super().__init__(Voc0, **kw)
    def init_pop(self):
        self.vel = np.zeros(self.Np); self.pb = self.x.copy(); self.pbf = np.full(self.Np, -np.inf)
    def update(self):
        better = self.fc > self.pbf; self.pb[better] = self.cand[better]; self.pbf[better] = self.fc[better]
        self.x = self.pb.copy(); self.f = self.pbf.copy()      # best-so-far per particle
    def propose(self):
        g = self.pb[np.argmax(self.pbf)]
        r1, r2 = self.rng.random(self.Np), self.rng.random(self.Np)
        self.vel = self.w * self.vel + self.c1 * r1 * (self.pb - self.cand) + self.c2 * r2 * (g - self.cand)
        self.vel = np.clip(self.vel, -0.3 * self.Voc0, 0.3 * self.Voc0)
        return self.cand + self.vel


class GWO(_PopThenPO):
    name = 'GWO'
    def update(self):
        better = self.fc > self.f
        self.x = np.where(better, self.cand, self.x); self.f = np.where(better, self.fc, self.f)
    def propose(self):
        a = 2.0 * (1 - self.it / self.max_iter)
        lead = self.x[np.argsort(-self.f)[:3]]; new = np.zeros(self.Np)
        for L in lead:
            A = a * (2 * self.rng.random(self.Np) - 1); C = 2 * self.rng.random(self.Np)
            new += L - A * np.abs(C * L - self.x)
        return new / 3.0


class DE(_PopThenPO):
    name = 'DE'
    def __init__(self, Voc0, F=0.6, CR=0.8, **kw):
        self.F, self.CR = F, CR; super().__init__(Voc0, **kw)
    def update(self):
        better = self.fc > self.f
        self.x = np.where(better, self.cand, self.x); self.f = np.where(better, self.fc, self.f)
    def propose(self):
        out = self.x.copy()
        for j in range(self.Np):
            r = self.rng.choice([k for k in range(self.Np) if k != j], 3, replace=False)
            m = self.x[r[0]] + self.F * (self.x[r[1]] - self.x[r[2]])
            out[j] = m if self.rng.random() < self.CR else self.x[j] + 0.02 * self.Voc0 * self.rng.standard_normal()
        return out


class BSAPO(_Base):
    """Proposed hybrid: branch-and-bound binary search on the P-V curve + adaptive P&O.

    Bound (current is non-increasing in V):  max_{[Va,Vb]} P <= Vb * I(Va).
    Noise-aware form: Vb and I(Va) are replaced by their upper confidence values
       Vb_up = Vb(1+e_vr)+e_va,  Ia_up = Ia(1+e_ir)+e_ia,
    and the incumbent by its lower confidence value Pbest_lo.
    boundary=True adds two virtual end points, (0, I_prior) and (Voc, 0), so the intervals
    [0, V_lo] and [V_hi, Voc] are bounded and split like any other interval; intervals whose
    midpoint lies below the converter's reachable voltage vmin_feas cannot be split.
    At every stop the controller records a certificate: the largest bound left over any interval
    divided by Pbest_lo (gap_all), and over intervals wider than w_min (gap_wide)."""
    name = 'BS-AP&O'
    def __init__(self, Voc0, wmin_frac=0.02, delta=0.01, lo=0.05, hi=0.95, M=0.5, dvmin_frac=0.002,
                 adaptive=True, dvfix_frac=0.005, max_search=40, boundary=False, I_prior=None,
                 vmin_feas=0.0, err=None, smart_dir=False, settle_tol=0.02, max_hold=2, regrow=True, key_measured=True,
                 slope_beta=0.0, **kw):
        super().__init__(Voc0, **kw)
        self.wmin, self.delta, self.lo, self.hi = wmin_frac * Voc0, delta, lo * Voc0, hi * Voc0
        self.M, self.dvmin, self.adaptive, self.dvfix = M, dvmin_frac * Voc0, adaptive, dvfix_frac * Voc0
        self.max_search, self.boundary, self.vmin_feas, self.smart_dir = max_search, boundary, vmin_feas, smart_dir
        self.lo = max(self.lo, 1.01 * vmin_feas)           # never command below the reachable range
        self.I_prior = 1.3 * MOD['Isc'] if I_prior is None else I_prior
        self.e = dict(vr=0.0, va=0.0, ir=0.0, ia=0.0) if err is None else dict(err)
        self.settle_tol, self.max_hold, self.hold, self.regrow = settle_tol, max_hold, 0, regrow
        self.key_measured = key_measured
        self.slope_beta = slope_beta; self.slope_f = None   # optional EMA filter on |dP/dV|
        self.certs = []
        if not adaptive: self.name = 'BS + P&O'
        self._start()

    def _start(self):
        self.mode = 'search'; self.pts = {}; self.queue = [self.lo, self.hi]; self.hold = 0
        self.pending = self.queue.pop(0); self.n_this = 1

    def first(self): return self.pending

    def _all_pts(self):
        P = dict(self.pts)
        if self.boundary:
            # virtual end points: the lowest reachable voltage, carrying the prior current bound
            # I_prior >= I(v) for all v, and the open-circuit point (Voc, 0)
            vl = min(self.vmin_feas, min(self.pts) - 1e-6) if self.pts else self.vmin_feas
            P[vl] = (vl, self.I_prior, 'lo'); P[self.Voc0] = (self.Voc0, 0.0, 'hi')
        return P

    def _pbest_lo(self):
        e = self.e
        return max((v * (1 - e['vr']) - e['va']) * (i * (1 - e['ir']) - e['ia']) for v, i in self.pts.values())

    def _intervals(self):
        P = self._all_pts(); ks = sorted(P); e = self.e; out = []
        for a, b in zip(ks[:-1], ks[1:]):
            Va, Ia = P[a][0], P[a][1]; Vb = P[b][0]
            Iup = Ia if len(P[a]) == 3 else Ia * (1 + e['ir']) + e['ia']
            Vup = Vb * (1 + e['vr']) + e['va']
            ub = Vup * Iup
            mid = 0.5 * (a + b)
            wide = (b - a) > self.wmin
            split = wide and self.vmin_feas <= mid <= 0.99 * self.Voc0
            out.append((a, b, ub, wide, split))
        return out

    def _next_mid(self):
        thr = (1 + self.delta) * self._pbest_lo(); best_ub, best = -1.0, None
        for a, b, ub, wide, split in self._intervals():
            if split and ub > thr and ub > best_ub: best_ub, best = ub, 0.5 * (a + b)
        return best

    def _certificate(self, budget_hit):
        pb = self._pbest_lo(); iv = self._intervals()
        gap_all = max(ub for *_, ub, w, s in iv) / pb
        wide = [ub for *_, ub, w, s in iv if w]
        unres = [ub for a, b, ub, w, s in iv if w and not s]
        self.certs.append(dict(n=self.n_this, gap_all=gap_all, gap_wide=(max(wide) / pb if wide else 1.0),
                               gap_unreachable=(max(unres) / pb if unres else 0.0), budget_hit=budget_hit,
                               samples=list(self.pts.values())))

    def step(self, v, i):
        if self.mode == 'search':
            budget = self.n_this >= self.max_search
            # settling check: a large reference jump is slew-limited by the input capacitor
            # (dv/dt <= I_pv / C), so hold the reference for up to max_hold extra periods
            if (abs(v - self.pending) > self.settle_tol * self.Voc0 and self.hold < self.max_hold
                    and not budget):
                self.hold += 1; self.n_this += 1; return self.pending
            self.hold = 0
            # store the sample at its MEASURED voltage: the bound needs true (V, I(V)) pairs
            key = v if self.key_measured else self.pending
            while key in self.pts: key += 1e-6
            self.pts[key] = (v, i)
            nxt = self.queue.pop(0) if self.queue else (None if budget else self._next_mid())
            if nxt is not None:
                self.pending = nxt; self.n_this += 1; return nxt
            self._certificate(budget and not self.queue)
            kb = max(self.pts, key=lambda k: self.pts[k][0] * self.pts[k][1])
            self.searches.append(self.n_this); self.nsearch += self.n_this
            self.mode = 'track'; self._reset_guard()
            self.v = self.pts[kb][0] if self.key_measured else kb; self.pp = None; self.pv = None; self.dir = 1; self.same = 0; self.slope_f = None
            if self.smart_dir:                     # first step towards the better measured neighbour
                ks = sorted(self.pts); j = ks.index(kb)
                pl = self.pts[ks[j - 1]][0] * self.pts[ks[j - 1]][1] if j > 0 else -1
                pr = self.pts[ks[j + 1]][0] * self.pts[ks[j + 1]][1] if j < len(ks) - 1 else -1
                self.dir = 1 if pr >= pl else -1
            self.dvmax = self.wmin; self.dv = self.wmin / 2 if self.adaptive else self.dvfix
            return self.v
        p = v * i
        if self._track_guard(p):
            self._start(); return self.pending
        if self.pp is not None:
            dP = p - self.pp; dV = self.v - self.pv
            if dP < 0:
                self.dir = -self.dir; self.same = 0
                if self.adaptive: self.dvmax = max(self.dvmin, 0.5 * self.dvmax)
            else:
                self.same += 1
                if self.adaptive and self.regrow and self.same >= 2:     # two steps uphill in a row
                    self.dvmax = min(2.0 * self.dvmax, self.wmin); self.same = 0
            if self.adaptive:
                # denominator guard: dV is the commanded step, >= dvmin except when the reference was
                # clipped at a voltage limit; a step below dvmin/2 gives no usable slope -> minimum step
                slope = abs(dP / dV) if abs(dV) >= 0.5 * self.dvmin else 0.0
                if self.slope_beta > 0:
                    self.slope_f = slope if self.slope_f is None else \
                        self.slope_beta * self.slope_f + (1 - self.slope_beta) * slope
                    slope = self.slope_f
                self.dv = min(max(self.M * slope, self.dvmin), self.dvmax)
        self.pp, self.pv = p, self.v
        self.v = self.v + self.dir * self.dv
        return self.v


def _sync(ctrl, vref):
    if hasattr(ctrl, 'v'): ctrl.v = vref
    if hasattr(ctrl, 'po'): ctrl.po.v = vref


# ============================================================ averaged converter simulation
CONV = dict(L=2e-3, RL=0.05, C=470e-6, Vdc=200.0, fv=200.0, fc=2000.0, dt=1e-5, Ts=0.01)


def simulate(ctrl, schedule, t_end, conv=CONV, noise=0.0, seed=0, settle_frac=0.3, record_every=10):
    """Averaged boost converter (PV -> L -> DC bus Vdc) with cascaded voltage/current control.
    schedule: list of (t_start, PVArray). Returns dict of time series."""
    rng = np.random.default_rng(seed)
    L, RL, C, Vdc, dt, Ts = conv['L'], conv['RL'], conv['C'], conv['Vdc'], conv['dt'], conv['Ts']
    wv, wc = 2 * np.pi * conv['fv'], 2 * np.pi * conv['fc']
    Kv = C * wv
    nsteps = int(round(t_end / dt)); nTs = int(round(Ts / dt)); nset = int(nTs * (1 - settle_frac))
    si = 0; pv = schedule[0][1]
    Vpv, iL = pv.Voc * 0.98, 0.0
    vref = ctrl.first()
    sv = si_ = 0.0; cnt = 0
    T, VV, II, PP, PG, VR, DD = [], [], [], [], [], [], []
    for n in range(nsteps):
        t = n * dt
        if si + 1 < len(schedule) and t >= schedule[si + 1][0]:
            si += 1; pv = schedule[si][1]
        Ipv, g = pv.I(Vpv)
        e = vref - Vpv
        iLref = Ipv - Kv * e
        u = Vpv - RL * iL - L * wc * (iLref - iL)
        D = 1.0 - u / Vdc
        D = 0.0 if D < 0.0 else (0.95 if D > 0.95 else D)
        Vpv = Vpv + dt * (Ipv - iL) / (C - dt * g)
        iL = iL + dt * (Vpv - RL * iL - (1.0 - D) * Vdc) / L
        if iL < 0.0: iL = 0.0
        Ipv2, _ = pv.I(Vpv)
        k = n % nTs
        if k >= nset: sv += Vpv; si_ += Ipv2; cnt += 1
        if k == nTs - 1:
            vm, im = sv / cnt, si_ / cnt
            if noise > 0: vm *= 1 + noise * rng.standard_normal(); im *= 1 + noise * rng.standard_normal()
            vref = ctrl.step(vm, im)
            vref = min(max(vref, 0.02 * ctrl.Voc0), 0.99 * ctrl.Voc0)
            _sync(ctrl, vref)
            sv = si_ = 0.0; cnt = 0
        if n % record_every == 0:
            T.append(t); VV.append(Vpv); II.append(Ipv2); PP.append(Vpv * Ipv2); PG.append(pv.Pmpp); VR.append(vref); DD.append(D)
    return dict(t=np.array(T), V=np.array(VV), I=np.array(II), P=np.array(PP), Pg=np.array(PG),
                Vref=np.array(VR), D=np.array(DD), nsearch=ctrl.nsearch, searches=list(ctrl.searches))


# ============================================================ quasi-static evaluation
def quasi_static(ctrl, pv, n_samples, noise=0.0, rng=None, sensor=None, vmin=None, vmax_frac=0.99):
    """Algorithm-level test: each MPPT period lands exactly on the commanded voltage.
    pv may be a PVArray or a callable k -> PVArray (time-varying irradiance).
    sensor: Sensor object (overrides `noise`, which is relative Gaussian noise on V and I).
    vmin: lowest reachable voltage (default 0.02 Voc0)."""
    rng = rng or np.random.default_rng(0)
    if sensor is None:
        sensor = Sensor(sv=noise, si=noise, rng=rng)
    vmin = 0.02 * ctrl.Voc0 if vmin is None else vmin
    vref = min(max(ctrl.first(), vmin), vmax_frac * ctrl.Voc0); P = []; ctrl.Vhist = []
    for k in range(n_samples):
        pvk = pv(k) if callable(pv) else pv
        v = vref; i, _ = pvk.I(v)
        P.append(v * i); ctrl.Vhist.append(v)
        vm, im = sensor(v, i)
        vref = ctrl.step(vm, im)
        vref = min(max(vref, vmin), vmax_frac * ctrl.Voc0)
        _sync(ctrl, vref)
    return np.array(P)
