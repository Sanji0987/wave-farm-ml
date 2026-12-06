# Summary tables for the ec4 checkpoint (STATE.md "Next" items 2-6): dataset scan, run 2A vs run 1 (results.md §11),
# bug-free rescore of run 2A, run 2B. Works on partial results (anything missing is marked).
# usage: python -I analyse_ec4.py <root> [--progress]
#   <root>/results_ec4/summary.md + *.csv ; --progress prints only where each step stands.
import sys, os, json, glob, traceback
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); EC4 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from sim_jobs import collect
from jobs import scan_table, run_files
from collisions import exact_count

ROOT = sys.argv[1]; OUTD = os.path.join(ROOT, 'results_ec4')
N = 49
RUNS = ['loop_s1', 'loop_s2', 'loop_s3', 'random_s1', 'random_s2', 'rules_s1']
# known single values (STATE.md / results.md §8): reference = dataset best (row 9211) re-simulated
REF_KNOWN = {('cf', 100): 4176339.094672, ('cf', 200): 4176606.663917, ('bf', 100): 4069694.657981, ('bf', 200): 4069887.573547}
# each model's elite under-prediction, kW per buoy (as given for the checkpoint)
MODEL_UNDER = [('per-buoy', 1.6, 1.6), ('shape', 1.6, 1.7), ('published', 3.3, 4.7), ('raw', 4.2, 6.1)]
TASK1_NAME = {'shape': 'shape', 'published': 'pipe', 'raw': 'raw'}

md = []
def H(t): md.append(f'\n## {t}\n')
def P(t=''): md.append(t)
def table(df, fmt=None):
    if df is None or len(df) == 0: P('_(no data)_'); return
    cols = list(df.columns); P('| ' + ' | '.join(map(str, cols)) + ' |'); P('|' + '---|' * len(cols))
    for _, r in df.iterrows():
        P('| ' + ' | '.join(_f(r[c]) for c in cols) + ' |')
    P()
def _f(v):
    if isinstance(v, (float, np.floating)):
        if np.isnan(v): return '–'
        return f'{v:,.1f}' if abs(v) >= 100 else (f'{v:.3f}' if abs(v) < 10 else f'{v:.2f}')
    return str(v)
def kw(w): return None if w is None or (isinstance(w, float) and np.isnan(w)) else w / 1e3


def load_runs(run_dir):
    out = {}
    for tag, (f, complete) in run_files(run_dir).items():
        r = json.load(open(f)); r['_complete'] = complete; r['_file'] = f; out[tag] = r
    return out


def results_map(d):
    R = collect(d) if os.path.isdir(d) else pd.DataFrame()
    return {} if len(R) == 0 else dict(zip(R.job_id, R.total_W))


def nsims(run_dir, tag):
    f = os.path.join(run_dir, f'{tag}_simcache.jsonl')
    return sum(1 for _ in open(f)) if os.path.exists(f) else 0


# ---------------------------------------------------------------------------------------------------------- progress
def progress():
    L = []
    def jobs_line(name, d):
        jf = os.path.join(d, 'jobs.csv')
        if not os.path.exists(jf): L.append(f'{name}: not started (no {os.path.relpath(jf, ROOT)})'); return
        nj = sum(1 for _ in open(jf)) - 1; nd = len(results_map(d))
        L.append(f'{name}: {nd}/{nj} simulations done' + (' (complete)' if nd >= nj else ''))
    jobs_line('a  dataset scan', os.path.join(ROOT, 'scan'))
    for name, d in [('b  run 2A', 'run2'), ('d  run 2B', 'run2_bugfree')]:
        rd = os.path.join(ROOT, d); runs = load_runs(rd) if os.path.isdir(rd) else {}
        parts = []
        for t in RUNS:
            if t in runs:
                st = runs[t].get('status', {}); parts.append(f'{t} ' + ('finished' if runs[t]['_complete'] else
                                                                           f'{st.get("rounds_done", "?")}/{st.get("rounds", "?")} rounds') + f' ({nsims(rd, t)} sims)')
            else:
                n = nsims(rd, t); parts.append(f'{t} ' + (f'round 1 in progress ({n} sims)' if n else 'not started'))
        L.append(f'{name} ({d}/): ' + '; '.join(parts))
        if name.startswith('b'): jobs_line('b2 run 2A kR 200 rescore of bests', os.path.join(ROOT, 'run2_kR200')); jobs_line('c  bug-free rescore of 2A', os.path.join(ROOT, 'rescore_2A'))
        else: jobs_line('d2 run 2B kR 200 rescore of bests', os.path.join(ROOT, 'run2_bugfree_kR200'))
    return L


# ---------------------------------------------------------------------------------------------------------- scan
def scan_section():
    H('1. Dataset scan (cache-faithful vs bug-free, kR 100)')
    S = scan_table(ROOT)
    if S is None: P('_scan not run_'); return
    S = S.copy(); S['done'] = S.faithful_W.notna() & S.bugfree_W.notna()
    P(f'{S.done.sum()} of {len(S)} layouts have both totals. Per-layout table: `scan.csv`.')
    P()
    rows = []
    groups = [('elite family, affected', S.group == 'elite_affected'), ('other affected', S.group == 'other_affected'),
              ('all affected', S.group != 'unaffected_random'), ('unaffected (random 100, seed 0)', S.group == 'unaffected_random')]
    for g, m in groups:
        d = S[m & S.done]
        rows.append({'group': g, 'layouts': int(m.sum()), 'done': len(d),
                     'inflation mean kW': d.inflation_W.mean() / 1e3, 'median kW': d.inflation_W.median() / 1e3,
                     'min kW': d.inflation_W.min() / 1e3, 'max kW': d.inflation_W.max() / 1e3,
                     'mean %': d.inflation_pct.mean(), 'max %': d.inflation_pct.max(),
                     'kW/buoy mean': d.inflation_kW_per_buoy.mean(), 'colliding keys mean': d.colliding_keys.mean(),
                     'faithful vs dataset mean %': d.faithful_vs_dataset_pct.mean(),
                     'faithful vs dataset max |%|': d.faithful_vs_dataset_pct.abs().max()})
    T = pd.DataFrame(rows); T.to_csv(os.path.join(OUTD, 'scan_summary.csv'), index=False); table(T)
    u = S[(S.group == 'unaffected_random') & S.done]
    if len(u):
        P(f'- Unaffected layouts: bug-free minus faithful max |diff| = {(u.bugfree_W - u.faithful_W).abs().max():.3g} W '
          f'(expected 0); faithful vs dataset {u.faithful_vs_dataset_pct.min():+.3f}% to {u.faithful_vs_dataset_pct.max():+.3f}% (expected about ±0.2%).')
    a = S[(S.group != 'unaffected_random') & S.done]
    if len(a) > 2:
        from scipy.stats import spearmanr
        P(f'- Affected: inflation vs number of colliding keys, Spearman rho = {spearmanr(a.colliding_keys, a.inflation_W)[0]:.2f}; '
          f'faithful vs dataset {a.faithful_vs_dataset_pct.min():+.3f}% to {a.faithful_vs_dataset_pct.max():+.3f}%; '
          f'bug-free vs dataset {a.bugfree_vs_dataset_pct.min():+.2f}% to {a.bugfree_vs_dataset_pct.max():+.2f}%.')
    bst = S[S.is_dataset_best & S.done]
    if len(bst):
        r = bst.iloc[0]
        P(f'- Dataset best (row {int(r.layout)}): faithful {r.faithful_W:,.1f} W (known {REF_KNOWN[("cf", 100)]:,.1f}), '
          f'bug-free {r.bugfree_W:,.1f} W (known {REF_KNOWN[("bf", 100)]:,.1f}), inflation {r.inflation_pct:.2f}%.')
    P()
    # top-5% survival: corrected dataset power for all 10,218 layouts (affected scanned: dataset x bug-free/faithful)
    p = np.load(os.path.join(EC4, 'prep_perth49.npz')); tp, fam = p['tp'], p['fam']
    n5 = len(tp) // 20; b = int(np.argmax(tp))
    aff_all = S[S.group != 'unaffected_random']
    corr = tp.copy(); missing = 0
    for _, r in aff_all.iterrows():
        if r.done: corr[int(r.layout)] = tp[int(r.layout)] * r.bugfree_W / r.faithful_W
        else: missing += 1
    top_o = set(np.argsort(-tp)[:n5]); top_c = set(np.argsort(-corr)[:n5])
    nb = int(np.argmax(corr)); rank_b = int((corr > corr[b]).sum()) + 1
    elite = fam == fam[b]
    T5 = pd.DataFrame([{'top 5% (n)': n5, 'still in top 5% after correction': len(top_o & top_c),
                        'survival %': 100 * len(top_o & top_c) / n5, 'elite in top 5% before': int(elite[list(top_o)].sum()),
                        'elite in top 5% after': int(elite[list(top_c)].sum()), 'dataset best: new rank': rank_b,
                        'new best row': nb, 'new best family = elite': bool(elite[nb]), 'new best corrected kW': corr[nb] / 1e3,
                        'affected layouts without result': missing}])
    T5.to_csv(os.path.join(OUTD, 'scan_top5.csv'), index=False)
    P('Top-5% survival (dataset power corrected by each affected layout\'s bug-free/faithful ratio; unaffected layouts unchanged):'); P(); table(T5)
    if missing: P(f'**{missing} affected layouts have no result yet; they keep their dataset value above, so survival is overstated.**'); P()
    # inflation per buoy vs each model's elite under-prediction
    e = S[(S.group == 'elite_affected') & S.done]
    t1 = None
    f1 = os.path.join(EC4, 'results_task1', 'elite.csv')
    if os.path.exists(f1):
        t1 = pd.read_csv(f1); t1 = t1[(t1.site == 'perth') & (t1.split == 'c1')]
    rows = []
    for name, lo, hi in MODEL_UNDER:
        r = {'model': name, 'elite under-prediction kW/buoy': f'{lo}' if lo == hi else f'{lo}–{hi}'}
        if t1 is not None and name in TASK1_NAME:
            q = t1[t1.model == TASK1_NAME[name]].under_kW_per_buoy_unique
            r['task-1 elite.csv (Perth c1, unique) kW/buoy'] = f'{q.min():.2f}–{q.max():.2f} (n={len(q)})' if len(q) else '–'
        else:
            r['task-1 elite.csv (Perth c1, unique) kW/buoy'] = '–'
        if len(e):
            m = e.inflation_kW_per_buoy.mean()
            r['elite inflation kW/buoy (mean)'] = m
            r['elite inflation kW/buoy (p10–p90)'] = f'{e.inflation_kW_per_buoy.quantile(.1):.2f}–{e.inflation_kW_per_buoy.quantile(.9):.2f}'
            r['share of under-prediction explained %'] = f'{100 * m / hi:.0f}–{100 * m / lo:.0f}' if lo != hi else f'{100 * m / lo:.0f}'
        rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(os.path.join(OUTD, 'scan_vs_model_underprediction.csv'), index=False)
    P('Inflation per buoy in the elite family vs each model\'s elite under-prediction (kW per buoy):'); P(); table(T)
    if len(e): P(f'({len(e)} of {int((S.group == "elite_affected").sum())} elite layouts done.)')


# ---------------------------------------------------------------------------------------------------------- run stats
def run_stats(run_dir, best_dir, ref100, ref200_known):
    runs = load_runs(run_dir) if os.path.isdir(run_dir) else {}
    B = results_map(best_dir)
    ref200 = B.get('ref_kR200', np.nan)
    st = {'runs': runs, 'ref100': ref100, 'ref200': ref200, 'ref200_known': ref200_known}
    for t, r in runs.items():
        S = r['simulated']; sims = np.array([s['sim_W'] for s in S]) if S else np.array([])
        if not len(sims): continue
        i = int(np.argmax(sims))
        b200 = [v for k, v in B.items() if k.startswith(f'{t}_best{i:02d}_kR')]
        r['_best'] = sims.max(); r['_gain'] = sims.max() - ref100; r['_ibest'] = i
        r['_nbeat'] = int((sims > ref100).sum()); r['_n'] = len(sims)
        r['_best200'] = b200[0] if b200 else np.nan
        r['_gain200'] = r['_best200'] - ref200 if b200 else np.nan
    return st


def s11_column(st):
    """the results.md §11 lines for one set of runs -> dict line -> text"""
    R = st['runs']; ref = st['ref100']; c = {}
    def g(t, k, d=np.nan): return R[t].get(k, d) if t in R else d
    def flag(t): return '' if t in R and R[t]['_complete'] else (' [partial]' if t in R else ' [missing]')
    c['reference (dataset best re-simulated), kR 100 / 200'] = f'{ref/1e3:,.1f} / {st["ref200"]/1e3:,.1f} kW' if not np.isnan(st['ref200']) else f'{ref/1e3:,.1f} kW / –'
    if 'loop_s1' in R:
        rr = R['loop_s1']['rounds']
        c['seed 1 best-so-far by round (kW)'] = ', '.join(f'{z["best_so_far_W"]/1e3:.1f}' for z in rr) + flag('loop_s1')
        c['seed 1 at kR 200: best vs reference'] = (f'{g("loop_s1", "_best200")/1e3:,.1f} vs {st["ref200"]/1e3:,.1f} kW ({g("loop_s1", "_gain200")/1e3:+.1f} kW, '
                                                    f'{100*g("loop_s1", "_gain200")/st["ref200"]:+.2f}%)') if not np.isnan(g('loop_s1', '_gain200')) else '–'
        c['seed 1 proposals beating the reference'] = f'{g("loop_s1", "_nbeat")}/{g("loop_s1", "_n")}'
        bi = g('loop_s1', '_ibest'); sb = R['loop_s1']['simulated'][bi]
        c['seed 1 best layout: distance to nearest dataset layout'] = f'{sb["nearest_dataset_m_per_buoy"]:.1f} m (Hungarian mean per buoy; {sb["n_positions_differ_from_nearest"]} positions differ)'
        c['seed 1 MAE by round, retrained (kW)'] = ', '.join(f'{z["mae_retrained_kW"]:.1f}' for z in rr)
        c['seed 1 MAE by round, never retrained (kW)'] = ', '.join(f'{z["mae_never_retrained_kW"]:.1f}' for z in rr)
        ratios = [z['mae_never_retrained_kW'] / z['mae_retrained_kW'] for z in rr[1:] if z['mae_retrained_kW'] > 0]
        c['never-retrained / retrained MAE from round 2'] = f'{min(ratios):.2f}–{max(ratios):.2f}×' if ratios else '–'
    for t in ['loop_s2', 'loop_s3', 'random_s1', 'random_s2', 'rules_s1']:
        if t in R and '_gain' in R[t]:
            c[f'{t}: gain vs reference (kR 100), proposals beating it'] = f'{R[t]["_gain"]/1e3:+.1f} kW ({100*R[t]["_gain"]/ref:+.2f}%), {R[t]["_nbeat"]}/{R[t]["_n"]}' + flag(t)
        else: c[f'{t}: gain vs reference (kR 100), proposals beating it'] = '– [missing]'
    g200 = [R[t]['_gain200'] / 1e3 for t in ['loop_s1', 'loop_s2', 'loop_s3'] if t in R and not np.isnan(R[t].get('_gain200', np.nan))]
    c['loop gains at kR 200 (kW): s1 / s2 / s3, mean, SD'] = (' / '.join(f'{v:+.1f}' for v in g200) + (f', mean {np.mean(g200):.1f}, SD {np.std(g200, ddof=1):.1f}' if len(g200) > 1 else '')) if g200 else '–'
    lg = [R[t]['_gain'] for t in ['loop_s1', 'loop_s2', 'loop_s3'] if t in R and '_gain' in R[t]]
    cg = [R[t]['_gain'] for t in ['random_s1', 'random_s2', 'rules_s1'] if t in R and '_gain' in R[t]]
    if lg and cg:
        from scipy.stats import mannwhitneyu
        pv = mannwhitneyu(lg, cg, alternative='greater', method='exact').pvalue
        c['worst loop minus best control (kR 100); one-sided Mann–Whitney'] = f'{(min(lg) - max(cg))/1e3:+.1f} kW; {len(lg)} vs {len(cg)}, p = {pv:.3f}'
    opt = [np.mean([s['pred_retrained_W'] - s['sim_W'] for s in R[t]['simulated']]) / 1e3 for t in ['loop_s1', 'loop_s2', 'loop_s3'] if t in R and R[t]['simulated']]
    c['model optimism about its own proposals (mean per loop run, kW)'] = ', '.join(f'{v:+.1f}' for v in opt) if opt else '–'
    mv = {t: np.median([s['n_moved_vs_start'] for s in R[t]['simulated']]) for t in R if R[t]['simulated']}
    c['buoys moved (median per run): loop / random / rules'] = (' / '.join([', '.join(f'{mv[t]:.0f}' for t in ['loop_s1', 'loop_s2', 'loop_s3'] if t in mv),
                                                                            ', '.join(f'{mv[t]:.0f}' for t in ['random_s1', 'random_s2'] if t in mv),
                                                                            ', '.join(f'{mv[t]:.0f}' for t in ['rules_s1'] if t in mv)]))
    lp = [100 * v / ref for v in lg]; cp = [100 * v / ref for v in cg]
    lp2 = [100 * x * 1e3 / st['ref200'] for x in g200]
    c['headline: loop gain range (kR 100; kR 200); model-free range (kR 100)'] = (
        (f'{min(lp):+.2f}% to {max(lp):+.2f}%' if lp else '–') + ' ; ' + (f'{min(lp2):+.2f}% to {max(lp2):+.2f}%' if lp2 else '–') + '; ' +
        (f'{min(cp):+.2f}% to {max(cp):+.2f}%' if cp else '–'))
    return c


RUN1 = {
    'reference (dataset best re-simulated), kR 100 / 200': '4,176.3 / 4,176.6 kW',
    'seed 1 best-so-far by round (kW)': '4151.3, 4155.1, 4176.0, 4194.1, 4194.1, 4201.0, 4201.0',
    'seed 1 at kR 200: best vs reference': '4,201.2 vs 4,176.6 kW (+24.6 kW, +0.59%)',
    'seed 1 proposals beating the reference': '10/42',
    'seed 1 best layout: distance to nearest dataset layout': '39.7 m (run-1 metric)',
    'seed 1 MAE by round, retrained (kW)': '122.4, 49.2, 33.3, 60.6, 27.9, 21.7, 29.3',
    'seed 1 MAE by round, never retrained (kW)': '122.4, 71.2, 55.5, 91.4, 53.9, 40.2, 49.7',
    'never-retrained / retrained MAE from round 2': '1.45–1.93×',
    'loop_s2: gain vs reference (kR 100), proposals beating it': '+6.3 kW (+0.15%), 5/42',
    'loop_s3: gain vs reference (kR 100), proposals beating it': '+22.1 kW (+0.53%), 11/42',
    'random_s1: gain vs reference (kR 100), proposals beating it': '−0.6 kW',
    'random_s2: gain vs reference (kR 100), proposals beating it': '+0.6 kW, 1/42',
    'rules_s1: gain vs reference (kR 100), proposals beating it': '−3.0 kW, 0/42',
    'loop gains at kR 200 (kW): s1 / s2 / s3, mean, SD': '+24.6 / +5.5 / +21.5, mean 17.7, SD 9.9',
    'worst loop minus best control (kR 100); one-sided Mann–Whitney': '+5.7 kW; 3 vs 3, p = 0.05',
    'model optimism about its own proposals (mean per loop run, kW)': '+47 to +54',
    'buoys moved (median per run): loop / random / rules': 'loop 13–16 / random 1–3',
    'headline: loop gain range (kR 100; kR 200); model-free range (kR 100)': '+0.15% to +0.59% (mixed kR); −0.07% to +0.01%',
}


def section11(st2a, st2b):
    H('2. Run 2A vs run 1 (every results.md §11 line), with run 2B alongside')
    c2a = s11_column(st2a) if st2a['runs'] else {}; c2b = s11_column(st2b) if st2b['runs'] else {}
    T = pd.DataFrame([{'§11 line': k, 'run 1 (results.md)': v, 'run 2A (cache-faithful)': c2a.get(k, '–'),
                       'run 2B (bug-free)': c2b.get(k, '–')} for k, v in RUN1.items()])
    T.to_csv(os.path.join(OUTD, 'section11_run1_2A_2B.csv'), index=False); table(T)
    P('Run 2B gains are against the bug-free reference (4,069.7 kW at kR 100, 4,069.9 kW at kR 200). Run 1 "distance" used the run-1 metric; '
      'runs 2A/2B use the Hungarian mean per-buoy distance.')
    for name, st in [('2A', st2a), ('2B', st2b)]:
        part = [t for t in RUNS if t in st['runs'] and not st['runs'][t]['_complete']]
        miss = [t for t in RUNS if t not in st['runs']]
        if part or miss: P(f'- Run {name}: partial {part or "none"}, missing {miss or "none"}.')
    for name, st, key in [('2A', st2a, 'cf'), ('2B', st2b, 'bf')]:
        if not np.isnan(st['ref200']):
            P(f'- Run {name} kR 200 reference re-simulated {st["ref200"]:,.1f} W (known {REF_KNOWN[(key, 200)]:,.1f}; diff {st["ref200"] - REF_KNOWN[(key, 200)]:+.2f} W).')


def per_run_table(st, label):
    rows = []
    for t in RUNS:
        r = st['runs'].get(t)
        if r is None or '_gain' not in r: rows.append({'run': t, 'status': 'missing'}); continue
        rows.append({'run': t, 'status': 'finished' if r['_complete'] else f'partial ({r.get("status", {}).get("rounds_done", "?")} rounds)',
                     'simulated': r['_n'], 'best kW (kR 100)': r['_best'] / 1e3, 'gain kW': r['_gain'] / 1e3, 'gain %': 100 * r['_gain'] / st['ref100'],
                     'beat reference': r['_nbeat'], 'best at kR 200 kW': kw(r['_best200']), 'gain kR 200 kW': kw(r['_gain200'])})
    T = pd.DataFrame(rows); T.to_csv(os.path.join(OUTD, f'{label}_per_run.csv'), index=False); return T


# ---------------------------------------------------------------------------------------------------------- rescore
def rescore_section(st2a):
    H('3. How much of each run-2A gain survives the bug-free rescore')
    Rb = results_map(os.path.join(ROOT, 'rescore_2A'))
    if not Rb: P('_bug-free rescore not run_'); return
    ref_bf = {k: Rb.get(f'ref_bf_kR{k}', np.nan) for k in (100, 200)}
    for k in (100, 200):
        if not np.isnan(ref_bf[k]):
            P(f'- Reference bug-free at kR {k}: {ref_bf[k]:,.1f} W (known {REF_KNOWN[("bf", k)]:,.1f}; diff {ref_bf[k] - REF_KNOWN[("bf", k)]:+.2f} W).')
    P()
    rows, lay = [], []
    for t in RUNS:
        r = st2a['runs'].get(t)
        if r is None or not r['simulated']: rows.append({'run': t, 'status': 'missing'}); continue
        S = r['simulated']; cf = np.array([s['sim_W'] for s in S])
        bf100 = np.array([Rb.get(f'{t}_{i:02d}_bf_kR100', np.nan) for i in range(len(S))])
        bf200 = np.array([Rb.get(f'{t}_{i:02d}_bf_kR200', np.nan) for i in range(len(S))])
        for i, s in enumerate(S):
            lay.append({'run': t, 'proposal': i, 'round': s['round'], 'faithful_kR100_W': cf[i], 'bugfree_kR100_W': bf100[i], 'bugfree_kR200_W': bf200[i],
                        'inflation_W': cf[i] - bf100[i], 'colliding_keys': exact_count(np.array(s['x']), np.array(s['y'])),
                        'n_moved_vs_start': s['n_moved_vs_start'], 'nearest_dataset_m_per_buoy': s['nearest_dataset_m_per_buoy']})
        i = int(np.argmax(cf)); g_cf = cf[i] - st2a['ref100']; g_bf = bf100[i] - ref_bf[100]
        j = int(np.nanargmax(bf100)) if np.isfinite(bf100).any() else -1
        g_cf200 = r.get('_gain200', np.nan); g_bf200 = bf200[i] - ref_bf[200]
        rows.append({'run': t, 'status': 'finished' if r['_complete'] else 'partial', 'rescored': int(np.isfinite(bf100).sum()), 'of': len(S),
                     'faithful gain kW (kR 100)': g_cf / 1e3, 'same layout bug-free gain kW': g_bf / 1e3,
                     'surviving % (kR 100)': 100 * g_bf / g_cf if g_cf > 0 else np.nan,
                     'faithful gain kW (kR 200)': kw(g_cf200), 'same layout bug-free gain kW (kR 200)': g_bf200 / 1e3,
                     'surviving % (kR 200)': 100 * g_bf200 / g_cf200 if g_cf200 and g_cf200 > 0 else np.nan,
                     'best after bug-free re-ranking: gain kW (kR 100)': (bf100[j] - ref_bf[100]) / 1e3 if j >= 0 else np.nan,
                     'beat reference: faithful / bug-free': f'{int((cf > st2a["ref100"]).sum())} / {int((bf100 > ref_bf[100]).sum())}',
                     'mean inflation of its layouts kW': np.nanmean(cf - bf100) / 1e3})
    T = pd.DataFrame(rows); T.to_csv(os.path.join(OUTD, 'rescore_2A_per_run.csv'), index=False)
    pd.DataFrame(lay).to_csv(os.path.join(OUTD, 'rescore_2A_layouts.csv'), index=False)
    table(T)
    P(f'Reference inflation (faithful − bug-free, kR 100): {(st2a["ref100"] - ref_bf[100])/1e3:.1f} kW. Surviving % = bug-free gain of the same '
      'layout (vs the bug-free reference) / faithful gain (vs the faithful reference). Per-layout values: `rescore_2A_layouts.csv`.')
    L = pd.DataFrame(lay)
    if len(L) and L.bugfree_kR100_W.notna().any():
        for grp, m in [('loop', L.run.str.startswith('loop')), ('controls', ~L.run.str.startswith('loop'))]:
            d = L[m & L.bugfree_kR100_W.notna()]
            if len(d): P(f'- {grp} layouts: mean inflation {d.inflation_W.mean()/1e3:.1f} kW, mean colliding keys {d.colliding_keys.mean():.1f}, '
                         f'{int((d.colliding_keys > 0).sum())}/{len(d)} with any.')
        bf_l = [T.loc[T.run == t, 'best after bug-free re-ranking: gain kW (kR 100)'].values for t in ['loop_s1', 'loop_s2', 'loop_s3']]
        bf_c = [T.loc[T.run == t, 'best after bug-free re-ranking: gain kW (kR 100)'].values for t in ['random_s1', 'random_s2', 'rules_s1']]
        bf_l = [v[0] for v in bf_l if len(v) and np.isfinite(v[0])]; bf_c = [v[0] for v in bf_c if len(v) and np.isfinite(v[0])]
        if bf_l and bf_c:
            from scipy.stats import mannwhitneyu
            P(f'- After bug-free re-ranking: worst loop minus best control {min(bf_l) - max(bf_c):+.1f} kW '
              f'(one-sided Mann–Whitney {len(bf_l)} vs {len(bf_c)}, p = {mannwhitneyu(bf_l, bf_c, alternative="greater", method="exact").pvalue:.3f}).')


def main():
    os.makedirs(OUTD, exist_ok=True)
    prog = progress()
    if '--progress' in sys.argv:
        print('\n'.join(prog)); return
    md.append('# ec4 checkpoint tables (generated by ec4/analyse_ec4.py)\n')
    P(f'Generated {pd.Timestamp.now():%Y-%m-%d %H:%M}. Root: `{os.path.abspath(ROOT)}`.'); P()
    P('Where each step stands:'); P(); [P(f'- {l}') for l in prog]
    for fn in [scan_section]:
        try: fn()
        except Exception: P(f'**{fn.__name__} failed:**\n```\n{traceback.format_exc()}\n```')
    st2a = run_stats(os.path.join(ROOT, 'run2'), os.path.join(ROOT, 'run2_kR200'), json.load(open(os.path.join(ROOT, 'run2', 'reference_best.json')))['simulated_W']
                     if os.path.exists(os.path.join(ROOT, 'run2', 'reference_best.json')) else REF_KNOWN[('cf', 100)], REF_KNOWN[('cf', 200)])
    st2b = run_stats(os.path.join(ROOT, 'run2_bugfree'), os.path.join(ROOT, 'run2_bugfree_kR200'), REF_KNOWN[('bf', 100)], REF_KNOWN[('bf', 200)])
    for fn, args in [(section11, (st2a, st2b)), (rescore_section, (st2a,))]:
        try: fn(*args)
        except Exception: P(f'**{fn.__name__} failed:**\n```\n{traceback.format_exc()}\n```')
    try:
        H('4. Run 2B (bug-free) per run'); table(per_run_table(st2b, 'run2B'))
        P('Gains vs the bug-free reference 4,069,694.7 W (kR 100) and the bug-free kR 200 reference re-simulated in step d.')
        H('5. Run 2A (cache-faithful) per run'); table(per_run_table(st2a, 'run2A'))
    except Exception: P(f'**per-run tables failed:**\n```\n{traceback.format_exc()}\n```')
    open(os.path.join(OUTD, 'summary.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(prog)); print(f'wrote {OUTD}/summary.md and CSVs')


if __name__ == '__main__':
    main()
