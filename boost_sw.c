/* boost_sw.c -- switching-level boost converter fed by a PV array, with digital cascaded control.
 *
 * Plant (explicit Euler, step dt, semi-implicit PV-capacitor update):
 *   switch on : L diL/dt = v_pv - (R_L + R_on) i_L
 *   switch off: L diL/dt = v_pv - R_L i_L - V_D - v_dc      (diode; i_L clamped at 0 -> DCM)
 *   C  dv_pv/dt = i_pv(v_pv) - i_L
 *   C_dc dv_dc/dt = i_out - (v_dc - V_b)/R_b                (DC link: capacitor + battery/grid source)
 * Sensing: first-order analogue anti-alias filters, gain/offset errors, ADC quantisation.
 * Control (once per switching period, duty applied one period later = computation delay):
 *   outer PI on v_pv   -> i_L reference (with measured i_pv feed-forward)
 *   inner PI on i_L    -> duty ratio (with v_pv and v_dc feed-forward), clamped to [Dmin, Dmax],
 *   conditional-integration anti-windup.
 * Optional protection (P_SR, P_ILIM, P_IPK; 0 = off):
 *   voltage-reference slew-rate limit SR [V/s] applied to the reference used by the outer loop,
 *   current-reference limit ILIM [A] on the outer-loop output,
 *   cycle-by-cycle peak-current limit IPK [A]: the switch is turned off for the rest of the
 *   switching period once i_L exceeds IPK.
 * PWM: trailing-edge sawtooth carrier at f_sw.
 * One call simulates one MPPT period (n_steps) for a fixed voltage reference and returns the mean of
 * the sampled (quantised) v_pv and i_pv over the last settle_frac of the period.
 */
#include <math.h>

enum { S_VPV, S_IL, S_VDC, S_INTV, S_INTI, S_DAPP, S_DNEXT, S_VF, S_IF, S_ILF, S_K, S_VREFF, S_IPKMAX, S_NSTATE };
enum { P_L, P_RL, P_RON, P_VD, P_C, P_CDC, P_VB, P_RB, P_NSW, P_DT, P_KPV, P_KIV, P_KPI, P_KII,
       P_DMIN, P_DMAX, P_BITS, P_VFS, P_IFS, P_WF, P_OFFV, P_OFFI, P_GV, P_GI, P_SETTLE,
       P_SR, P_ILIM, P_IPK, P_NPAR };

static double quant(double x, double fs, double bits) {
    if (bits <= 0) return x;
    double q = fs / pow(2.0, bits);
    double y = floor(x / q + 0.5) * q;
    if (y < 0) y = 0;
    if (y > fs) y = fs;
    return y;
}

static void pv_lookup(const double *I, int n, double V0, double dV, double v, double *i, double *g) {
    double x = (v - V0) / dV; int k = (int)floor(x);
    if (k < 0) { *i = I[0]; *g = 0; return; }
    if (k >= n - 1) { *i = 0; *g = 0; return; }
    double f = x - k; *i = I[k] + f * (I[k + 1] - I[k]); *g = (I[k + 1] - I[k]) / dV;
}

int run_period(double *s, const double *p, const double *Itab, int ntab, double V0, double dV,
               double vref, int n_steps, int rec_every, double *rec, int max_rec, double *out)
{
    const double L = p[P_L], RL = p[P_RL], Ron = p[P_RON], VD = p[P_VD], C = p[P_C], Cdc = p[P_CDC];
    const double Vb = p[P_VB], Rb = p[P_RB], dt = p[P_DT];
    const int Nsw = (int)p[P_NSW];
    const double Tsw = Nsw * dt, wf = p[P_WF];
    double vpv = s[S_VPV], iL = s[S_IL], vdc = s[S_VDC], intv = s[S_INTV], inti = s[S_INTI];
    double dapp = s[S_DAPP], dnext = s[S_DNEXT], vf = s[S_VF], ipf = s[S_IF], ilf = s[S_ILF];
    long k = (long)s[S_K];
    double vreff = s[S_VREFF], ipkmax = s[S_IPKMAX];
    const double SR = p[P_SR], ILIM = p[P_ILIM] > 0 ? p[P_ILIM] : p[P_IFS], IPK = p[P_IPK];
    int tripped = 0;
    int nset = (int)(n_steps * (1.0 - p[P_SETTLE]));
    double sv = 0, si = 0, sp = 0; int cnt = 0, nrec = 0;
    double ipv = 0, g = 0, ploss_sum = 0, pin_sum = 0;
    for (int n = 0; n < n_steps; n++, k++) {
        int ph = (int)(k % Nsw);
        pv_lookup(Itab, ntab, V0, dV, vpv, &ipv, &g);
        if (ph == 0) {                                   /* digital controller sample */
            tripped = 0;
            if (SR > 0) {                                /* reference slew-rate limit */
                double dmax = SR * Tsw, dv = vref - vreff;
                vreff += (dv > dmax) ? dmax : ((dv < -dmax) ? -dmax : dv);
            } else vreff = vref;
            double vm = quant(p[P_GV] * (vf + p[P_OFFV]), p[P_VFS], p[P_BITS]);
            double im = quant(p[P_GI] * (ipf + p[P_OFFI]), p[P_IFS], p[P_BITS]);
            double ilm = quant(p[P_GI] * (ilf + p[P_OFFI]), p[P_IFS], p[P_BITS]);
            double vdm = quant(p[P_GV] * vdc, 2.0 * p[P_VFS], p[P_BITS]);
            if (n >= nset) { sv += vm; si += im; sp += vm * im; cnt++; }
            dapp = dnext;                                /* one-period computation delay */
            double e = vreff - vm;
            double intv_new = intv + Tsw * e;
            double ilref = im - (p[P_KPV] * e + p[P_KIV] * intv_new);
            int satv = 0;
            if (ilref < 0) { ilref = 0; satv = 1; }
            if (ilref > ILIM) { ilref = ILIM; satv = 1; }
            if (!satv) intv = intv_new;
            double ei = ilref - ilm;
            double inti_new = inti + Tsw * ei;
            double vcmd = p[P_KPI] * ei + p[P_KII] * inti_new;
            double d = 1.0 - (vm - vcmd) / (vdm > 1.0 ? vdm : 1.0);
            if (d < p[P_DMIN]) d = p[P_DMIN];
            else if (d > p[P_DMAX]) d = p[P_DMAX];
            else inti = inti_new;
            dnext = d;
        }
        if (IPK > 0 && iL > IPK) tripped = 1;           /* cycle-by-cycle peak-current limit */
        int on = ((double)ph / Nsw) < dapp && !tripped;
        double vsw;                                      /* switch-node voltage */
        if (on) vsw = Ron * iL;
        else vsw = (iL > 0) ? (VD + vdc) : vpv;          /* DCM: inductor voltage zero */
        double diL = (vpv - RL * iL - vsw) / L;
        double iout = (!on && iL > 0) ? iL : 0.0;
        vpv += dt * (ipv - iL) / (C - dt * g);
        iL += dt * diL; if (iL < 0) iL = 0;
        vdc += dt * (iout - (vdc - Vb) / Rb) / Cdc;
        vf += dt * wf * (vpv - vf); ipf += dt * wf * (ipv - ipf); ilf += dt * wf * (iL - ilf);
        if (iL > ipkmax) ipkmax = iL;
        pin_sum += vpv * ipv;
        ploss_sum += iL * iL * (RL + (on ? Ron : 0.0)) + (iout > 0 ? VD * iout : 0.0);
        if (rec && rec_every > 0 && n % rec_every == 0 && nrec < max_rec) {
            double *r = rec + 7 * nrec;
            r[0] = vpv; r[1] = iL; r[2] = ipv; r[3] = vdc; r[4] = dapp; r[5] = vpv * ipv; r[6] = vreff;
            nrec++;
        }
    }
    s[S_VPV] = vpv; s[S_IL] = iL; s[S_VDC] = vdc; s[S_INTV] = intv; s[S_INTI] = inti;
    s[S_DAPP] = dapp; s[S_DNEXT] = dnext; s[S_VF] = vf; s[S_IF] = ipf; s[S_ILF] = ilf; s[S_K] = (double)k;
    s[S_VREFF] = vreff; s[S_IPKMAX] = ipkmax;
    out[0] = cnt ? sv / cnt : vpv; out[1] = cnt ? si / cnt : ipv;
    out[2] = pin_sum / n_steps;                         /* mean true PV power over the period */
    out[3] = ploss_sum / n_steps;                       /* mean conduction + diode loss */
    out[4] = cnt ? sp / cnt : vpv * ipv;
    return nrec;
}
