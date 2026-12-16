"""make_tables.py -- prints the numbers of every results table of the paper from the CSV files in data_rev/
and writes them as CSV files to ./tables.   python make_tables.py"""
from pathlib import Path
import pandas as pd
import bench

HERE = Path(__file__).resolve().parent; D = HERE / 'data_rev'; OUT = HERE / 'tables'; OUT.mkdir(exist_ok=True)


def save(name, df):
    df.to_csv(OUT / f'{name}.csv'); print(f'\n=== {name}\n{df.to_string()}')


def main():
    # Table 3: protection settings (BS-AP&O, dynamic profile)
    save('table3_protection', pd.read_csv(D / 'F_protection_sweep.csv').round(4))
    # Table 4: static patterns, protected converter
    S = pd.read_csv(D / 'F_switching_static_protected.csv')
    t4 = S.pivot(index='pattern', columns='method', values=['ns', 't_track', 'eta']).round(4)
    save('table4_static_protected', t4)
    # Table 5: dynamic profile, protected converter
    Dy = pd.read_csv(D / 'F_switching_dynamic_protected.csv')
    save('table5_dynamic_protected', Dy[['method', 'segment', 't_track', 'eta', 'eta_ss', 'Eloss', 'searches', 'iL_peak']].round(4))
    # Table 6: Monte Carlo summary
    A = pd.concat([pd.read_csv(D / 'A_montecarlo_methods.csv'), pd.read_csv(D / 'A2_enhanced08.csv')], ignore_index=True)
    SA = bench.summarise(A, ['n', 'method'])
    t6 = SA.pivot(index='method', columns='n', values='capture').mul(100).round(1)
    t6['ns_min'] = SA.groupby('method').ns_mean.min().round(1); t6['ns_max'] = SA.groupby('method').ns_mean.max().round(1)
    t6['eta1s_min'] = SA.groupby('method').eta1_mean.min().mul(100).round(1)
    t6['eta1s_max'] = SA.groupby('method').eta1_mean.max().mul(100).round(1)
    t6['t_call_us'] = A.groupby('method').us_per_call.mean().round(2)
    save('table6_montecarlo', t6)
    # Table 7: certificate validity
    save('table7_certificate', pd.read_csv(D / 'C5_summary.csv').round(4))
    # Table 8: boundary
    C1 = pd.read_csv(D / 'C1_boundary.csv'); C1['set'] = C1.edge.map({True: 'edge', False: 'random'})
    save('table8_boundary', C1.pivot_table(index=['lo', 'hi'], columns=['set', 'method'], values='success', aggfunc='mean').mul(100).round(1))
    # Table 9: sensor errors
    B = pd.read_csv(D / 'B_summary.csv')
    save('table9_sensor', B.pivot(index='case', columns='method', values='capture').mul(100).round(1))
    # Table 10: arrays
    Dd = pd.concat([pd.read_csv(D / 'D_summary.csv'), pd.read_csv(D / 'D2_summary.csv')])
    save('table10_arrays', Dd.pivot(index='config', columns='method', values='capture').mul(100).round(1))
    # Table 11: detectors
    E = pd.concat([pd.read_csv(D / 'E_dynamic.csv'), pd.read_csv(D / 'E2_enhanced08.csv')])
    E = E[E.noise == 0.005]
    save('table11_detectors', E.pivot_table(index=['method', 'detector'], columns='scenario', values='eta').mul(100).round(1))
    # Table 12: w_min / delta sensitivity
    C3 = pd.read_csv(D / 'C3_sensitivity.csv')
    save('table12_sensitivity', C3.groupby(['wmin', 'delta', 'n']).agg(ns=('ns', 'mean'), capture=('success', 'mean')).unstack('n').round(3))
    # Table 13: adaptive P&O stability
    G = pd.read_csv(D / 'G_summary.csv'); N = pd.read_csv(D / 'G_near_equal.csv')
    key = ['sigma', 'adaptive', 'dvmin', 'M', 'beta']
    t13 = G.merge(N[key + ['hop']].rename(columns={'hop': 'hop_near_equal'}), on=key)
    save('table13_stability', t13[t13.M.isin([0.0, 0.5])].round(4))


if __name__ == '__main__':
    main()
