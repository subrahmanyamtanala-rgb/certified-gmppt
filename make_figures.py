"""make_figures.py -- draws every figure of the paper from the code and the CSV files in data_rev/.

    python make_figures.py            # writes the PNG files to ./figures

Requires numpy, pandas, matplotlib (and gcc for the switching-level waveforms, which are
re-simulated here, about 30 s). Uses plain matplotlib; if the Claude Science figure helpers are
available they are only used to check the layout."""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import gmppt_sim as gs
import bench
import switching as sw
import run_switching as rs

OUT = HERE / 'figures'; OUT.mkdir(exist_ok=True)
DATA = HERE / 'data_rev'

try:  # optional layout check (Claude Science); harmless if absent
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    def apply_figure_style(**k):
        plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
                             'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False,
                             'axes.spines.right': False, 'legend.frameon': False, 'axes.titlelocation': 'left',
                             'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})
    def panel_letter(ax, letter, dx=-0.18, dy=1.02, **k):
        ax.text(dx, dy, letter, transform=ax.transAxes, fontweight='bold', fontsize=10, va='bottom')
    def check_figure(*a, **k): return None

PAT = rs.PAT
COL = {'0.8Voc scan': '#009E73', 'E-0.8Voc scan': '#117733', 'Full scan': '#E69F00', 'PSO': '#CC79A7',
       'GWO': '#7f7f7f', 'DE': '#56B4E9', 'BS-AP&O (v1)': '#8fb7d9', 'BS-AP&O': '#0072B2'}
MK = {'0.8Voc scan': 'v', 'E-0.8Voc scan': 'X', 'Full scan': 's', 'PSO': 'D', 'GWO': '^', 'DE': 'P',
      'BS-AP&O (v1)': 'o', 'BS-AP&O': 'o'}


def fig_pv_curves():
    pvs = {k: gs.PVArray(g) for k, g in PAT.items()}
    apply_figure_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    cols = ['#1b1b1b', '#0072B2', '#D55E00', '#009E73', '#CC79A7']; ls_ = ['-', '--', '-.', ':', (0, (5, 1, 1, 1))]
    for (k, pv), col, ls in zip(pvs.items(), cols, ls_):
        m = pv.Vg >= 0; ax.plot(pv.Vg[m], pv.P[m], color=col, ls=ls, lw=1.2, label=k)
        Vp, Pp = pv.peaks(); ax.plot(Vp, Pp, 'o', mfc='white', mec=col, ms=3.5, mew=0.9)
        ax.plot(pv.Vmpp, pv.Pmpp, '*', color=col, ms=8)
    ax.set_xlabel('String voltage (V)'); ax.set_ylabel('String power (W)'); ax.set_xlim(0, 135); ax.set_ylim(0, 860)
    ax.legend(loc='upper left', handlelength=2.2); ax.set_title('Partial shading creates up to four power peaks')
    fig.savefig(OUT / 'fig_pv_curves.png'); check_figure(fig, str(OUT / 'fig_pv_curves.png'), final_width_in=3.5, min_pt=7)
    plt.close(fig)


def fig_bs_trace():
    pv3 = gs.PVArray(PAT['PSC-3'])
    c = bench.make('BS-AP&O', pv3.Voc, 4); gs.quasi_static(c, pv3, 60, vmin=bench.VMIN_FRAC * pv3.Voc)
    order = list(c.pts.keys()); iv = c._intervals(); Pbl = c._pbest_lo()
    pos = {j + 1: (c.pts[k][0], c.pts[k][0] * c.pts[k][1]) for j, k in enumerate(order)}
    apply_figure_style()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.28))
    mm = pv3.Vg >= 0
    for ax in axs:
        ax.plot(pv3.Vg[mm], pv3.P[mm], color='#9a9a9a', lw=1.0, zorder=1)
        for a, b, ub, w, s in iv: ax.plot([a, b], [ub, ub], color='#0072B2', lw=1.6, solid_capstyle='butt', zorder=2)
        ax.axhline(Pbl * 1.01, color='#D55E00', ls='--', lw=1.0, zorder=2)
        for j in pos: ax.plot(*pos[j], 'o', color='k', ms=3.4, zorder=3)
    axs[0].plot([c.vmin_feas, pv3.Voc], [0, 0], 's', mfc='white', mec='k', ms=5, clip_on=False, zorder=4)
    axs[0].plot([], [], color='#9a9a9a', lw=1.0, label='True P–V curve')
    axs[0].plot([], [], color='#0072B2', lw=1.6, label=r'Interval bound $V_b\,I(V_a)$')
    axs[0].plot([], [], color='#D55E00', ls='--', lw=1.0, label=r'$(1+\delta)\,P_{best}$')
    axs[0].plot([], [], 'o', color='k', ms=3.4, label='Measured sample')
    axs[0].plot([], [], 's', mfc='white', mec='k', ms=5, label='Virtual end point')
    for j in range(1, 6):
        axs[0].annotate(str(j), pos[j], xytext=(0, -11 if j in (2, 5) else 5), textcoords='offset points', ha='center', fontsize=7)
    axs[0].set_xlim(0, 132); axs[0].set_ylim(0, 640); axs[0].set_xlabel('String voltage (V)'); axs[0].set_ylabel('Power (W)')
    axs[0].legend(loc='upper left', ncol=1); axs[0].set_title('Bounds prune all but the two top hills')
    axs[1].set_xlim(45, 93); axs[1].set_ylim(230, 360)
    for j in range(6, len(pos) + 1):
        v, p = pos[j]
        if 45 < v < 93:
            axs[1].annotate(str(j), (v, p), xytext=(7 if j % 2 else -7, -9 if j % 3 else 4), textcoords='offset points', ha='center', fontsize=7)
    axs[1].set_xlabel('String voltage (V)'); axs[1].set_ylabel('Power (W)'); axs[1].set_title('Zoom: later samples on the two top peaks')
    panel_letter(axs[0], 'a'); panel_letter(axs[1], 'b')
    fig.savefig(OUT / 'fig_bs_trace.png'); check_figure(fig, str(OUT / 'fig_bs_trace.png'), final_width_in=7.2, min_pt=7)
    plt.close(fig)


def fig_montecarlo():
    A = pd.read_csv(DATA / 'A_montecarlo_methods.csv')
    A2 = pd.read_csv(DATA / 'A2_enhanced08.csv')
    SA = bench.summarise(pd.concat([A, A2], ignore_index=True), ['n', 'method'])
    meths = ['0.8Voc scan', 'E-0.8Voc scan', 'Full scan', 'PSO', 'GWO', 'DE', 'BS-AP&O (v1)', 'BS-AP&O']
    lab = {'BS-AP&O (v1)': 'BS-AP&O v1 (original)', 'E-0.8Voc scan': 'Enhanced 0.8Voc scan'}
    apply_figure_style()
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=0.42))
    ns_ = sorted(SA.n.unique()); off = np.linspace(-0.95, 0.95, len(meths))
    for j, m in enumerate(meths):
        g = SA[SA.method == m].set_index('n').loc[ns_]
        x = np.array(ns_) + off[j]
        lo = np.maximum(0, 100 * (g.capture - g.ci_lo)); hi = np.maximum(0, 100 * (g.ci_hi - g.capture))
        face = 'white' if m == 'BS-AP&O (v1)' else COL[m]
        axs[0].errorbar(x, 100 * g.capture, yerr=[lo, hi], fmt=MK[m], color=COL[m], ms=3.5, lw=0.8, capsize=0, mfc=face, label=lab.get(m, m))
        axs[1].plot(ns_, g.ns_mean, marker=MK[m], color=COL[m], ms=3.5, lw=1.0, mfc=face)
        axs[2].plot(ns_, 100 * g.eta1_mean, marker=MK[m], color=COL[m], ms=3.5, lw=1.0, mfc=face)
    axs[0].set_ylim(78, 101); axs[0].set_ylabel('Runs on global peak (%)'); axs[0].set_title('Global-peak capture')
    axs[1].set_yscale('log'); axs[1].set_yticks([3, 10, 30, 100]); axs[1].set_yticklabels(['3', '10', '30', '100']); axs[1].set_ylim(3, 160)
    axs[1].set_ylabel('Search samples (mean)'); axs[1].set_title('Search length')
    axs[2].set_ylabel('Energy in first 1 s (%)'); axs[2].set_title('Energy while tracking'); axs[2].set_ylim(65, 100)
    for a in axs: a.set_xlabel('Modules in string'); a.set_xticks(ns_)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.19), handletextpad=0.3, columnspacing=1.0)
    for a, ll in zip(axs, 'abc'): panel_letter(a, ll, dx=-0.3)
    fig.savefig(OUT / 'fig_montecarlo.png'); check_figure(fig, str(OUT / 'fig_montecarlo.png'), final_width_in=7.2, min_pt=7)
    plt.close(fig)


def fig_budget():
    C2 = pd.read_csv(DATA / 'C2_budget.csv')
    g2 = C2.groupby(['n', 'K']).agg(capture=('success', 'mean'), gmed=('gap_all', 'median'),
                                    g10=('gap_all', lambda x: x.quantile(.1)), g90=('gap_all', lambda x: x.quantile(.9))).reset_index()
    apply_figure_style()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw=dict(wspace=0.32))
    for n, c_, m_ in [(8, '#0072B2', 'o'), (12, '#D55E00', 's')]:
        g = g2[g2.n == n]
        axs[0].plot(g.K, 100 * g.capture, marker=m_, color=c_, ms=4, lw=1.1, label=f'{n} modules')
        axs[1].fill_between(g.K, g.g10, g.g90, color=c_, alpha=0.18, lw=0)
        axs[1].plot(g.K, g.gmed, marker=m_, color=c_, ms=4, lw=1.1, label=f'{n} modules')
    axs[0].set_xlabel(r'Search budget $K_{max}$ (samples)'); axs[0].set_ylabel('Runs on global peak (%)'); axs[0].set_title('Capture vs budget')
    axs[1].set_xlabel(r'Search budget $K_{max}$ (samples)'); axs[1].set_ylabel('Certified gap'); axs[1].set_title('Guarantee available at stop')
    axs[0].legend(loc='lower right'); axs[0].set_ylim(75, 101)
    for a in axs:
        a.set_xscale('log'); a.set_xticks([6, 8, 10, 12, 16, 20, 40]); a.set_xticklabels(['6', '8', '10', '12', '16', '20', '40']); a.minorticks_off()
    panel_letter(axs[0], 'a'); panel_letter(axs[1], 'b')
    fig.savefig(OUT / 'fig_budget.png'); check_figure(fig, str(OUT / 'fig_budget.png'), final_width_in=7.2, min_pt=7)
    plt.close(fig)


def _dyn(nm, cfg):
    pvs = {k: gs.PVArray(g) for k, g in PAT.items()}; Voc0 = pvs['PSC-1'].Voc
    sched = [(0.0, pvs['PSC-2']), (1.5, pvs['PSC-3']), (3.0, pvs['PSC-4']), (4.5, gs.PVArray([600] * 4))]
    c = rs.make(nm, Voc0)
    return sw.simulate_sw(c, sched, 6.0, cfg=cfg, noise=0.003, seed=3)


def fig_sw_dynamic():
    Dy = pd.read_csv(DATA / 'F_switching_dynamic_protected.csv'); eta = Dy[Dy.segment == 'all'].set_index('method').eta
    show = ['0.8Voc scan', 'E-0.8Voc scan', 'Full scan', 'PSO', 'GWO', 'BS-AP&O']
    lab = {'E-0.8Voc scan': 'Enhanced 0.8Voc scan'}
    apply_figure_style()
    fig, axs = plt.subplots(len(show), 1, figsize=(7.2, 7.6), sharex=True, gridspec_kw=dict(hspace=0.5))
    for ax, nm in zip(axs, show):
        r = _dyn(nm, rs.PROTECT)
        ax.plot(r['t'], r['Pg'], 'k--', lw=0.9); ax.plot(r['t'][::5], r['P'][::5], color=COL[nm], lw=0.8)
        ax.set_ylim(0, 700); ax.set_xlim(0, 6); ax.set_yticks([0, 300, 600])
        ax.set_title(f"{lab.get(nm, nm)}: {100 * eta[nm]:.1f} % of available energy captured", loc='left', fontsize=8, pad=3)
        for tch in [1.5, 3.0, 4.5]: ax.axvline(tch, color='#cccccc', lw=0.6, zorder=0)
    axs[0].plot([], [], 'k--', lw=0.9, label='Global peak power'); axs[0].legend(loc='lower left', bbox_to_anchor=(0.0, 0.02))
    for tch, labt in [(0.0, 'PSC-2'), (1.5, 'PSC-3'), (3.0, 'PSC-4'), (4.5, 'Uniform 600 W/m²')]:
        axs[0].text(tch + 0.04, 690, labt, fontsize=7, va='top')
    axs[-1].set_xlabel('Time (s)'); fig.supylabel('PV power (W)', fontsize=9, x=0.04)
    fig.savefig(OUT / 'fig_sw_dynamic.png'); check_figure(fig, str(OUT / 'fig_sw_dynamic.png'), final_width_in=7.2, min_pt=7)
    plt.close(fig)


def fig_sw_waveforms():
    runs = {'Without protection': _dyn('BS-AP&O', None), 'With slew-rate and current limits': _dyn('BS-AP&O', rs.PROTECT)}
    apply_figure_style()
    fig, axs = plt.subplots(4, 2, figsize=(7.2, 5.6), sharex=True, sharey='row', gridspec_kw=dict(hspace=0.3, wspace=0.08))
    for j, (ttl, r) in enumerate(runs.items()):
        m = (r['t'] >= 1.45) & (r['t'] < 2.05)
        a = axs[:, j]
        a[0].plot(r['t'][m], r['Vref'][m], color='#D55E00', lw=0.9, label='Reference (after limiter)')
        a[0].plot(r['t'][m], r['V'][m], color='#0072B2', lw=0.8, label='PV voltage')
        a[1].plot(r['t'][m], r['iL'][m], color='#0072B2', lw=0.6)
        a[2].plot(r['t'][m], r['Vdc'][m], color='#0072B2', lw=0.8)
        a[3].plot(r['t'][m], r['D'][m], color='#0072B2', lw=0.6)
        a[0].set_title(f"{ttl}: peak $i_L$ {r['iL'][m].max():.1f} A", fontsize=8, loc='left')
        a[3].set_xlabel('Time (s)')
    axs[0, 0].set_ylabel('$v_{pv}$ (V)'); axs[1, 0].set_ylabel('$i_L$ (A)'); axs[2, 0].set_ylabel('$v_{dc}$ (V)'); axs[3, 0].set_ylabel('Duty')
    axs[0, 0].set_ylim(0, 165); axs[0, 0].legend(loc='upper right', ncol=1, fontsize=7)
    for k, a in enumerate(axs.flat): panel_letter(a, 'abcdefgh'[k], dx=-0.14)
    fig.savefig(OUT / 'fig_sw_waveforms.png'); check_figure(fig, str(OUT / 'fig_sw_waveforms.png'), final_width_in=7.2, min_pt=7)
    plt.close(fig)


if __name__ == '__main__':
    for f in (fig_pv_curves, fig_bs_trace, fig_montecarlo, fig_budget, fig_sw_dynamic, fig_sw_waveforms):
        f(); print(f.__name__, 'done')
