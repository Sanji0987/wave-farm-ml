# Job lists for sim_jobs.py, and the per-layout scan table.
#   python -I jobs.py scan <root> [--n-affected all|K] [--n-random 100] [--seed 0]
#       -> <root>/scan/jobs.csv (both modes, kR 100) + <root>/scan/meta.csv.  Kept if it already exists (resume).
#          Affected = any colliding cache key (fast screen, 578 of 10,218 expected); random unaffected: seed 0.
#          With --n-affected K < all: the dataset's best layout + K-1 random affected (dry run).
#   python -I jobs.py scan-table <root>          -> <root>/scan.csv (meta + both totals, inflation)
#   python -I jobs.py rescore <run dir> <outdir> -> <outdir>/jobs.csv: every simulated layout of every run (finished
#          .json, else .partial.json) + the reference, bug-free (exact 1), kR 100 and kR 200
#   python -I jobs.py best <run dir> <outdir> --exact 0|1 [--kR 200] -> each run's best layout + the reference
import sys, os, json, glob, argparse
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); EC4 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
CSV = os.path.join(EC4, 'data', 'WEC_Perth_49.csv'); PREP = os.path.join(EC4, 'prep_perth49.npz')
N = 49


def job_rows(ids, exact, kR, XS, YS):
    return pd.DataFrame(np.c_[np.asarray(XS, float), np.asarray(YS, float)], columns=[f'x{i}' for i in range(1, N + 1)] + [f'y{i}' for i in range(1, N + 1)]) \
             .assign(job_id=ids, exact=exact, kR=kR)[['job_id', 'exact', 'kR'] + [f'x{i}' for i in range(1, N + 1)] + [f'y{i}' for i in range(1, N + 1)]]


def reference_layout():
    p = np.load(PREP); b = int(np.argmax(p['tp']))
    return p['UX'][b], p['UY'][b], b


def run_files(run_dir):
    """tag -> (json path, complete?) ; finished .json preferred over .partial.json"""
    out = {}
    for f in sorted(glob.glob(os.path.join(run_dir, '*_s*.partial.json'))):
        out[os.path.basename(f)[:-len('.partial.json')]] = (f, False)
    for f in sorted(glob.glob(os.path.join(run_dir, '*_s*.json'))):
        if f.endswith('.partial.json'): continue
        out[os.path.basename(f)[:-len('.json')]] = (f, True)
    return out


def scan(root, n_aff, n_rand, seed):
    from collisions import affected_mask, exact_count
    d = os.path.join(root, 'scan'); os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, 'jobs.csv')):
        print('scan/jobs.csv exists, kept'); return
    p = np.load(PREP); UX, UY, tp, fam = p['UX'], p['UY'], p['tp'], p['fam']
    b = int(np.argmax(tp)); elite = fam == fam[b]
    top5 = np.zeros(len(tp), bool); top5[np.argsort(-tp)[:len(tp) // 20]] = True
    hit = affected_mask(UX, UY)
    print(f'affected (fast screen): {hit.sum()} of {len(hit)}; elite {hit[elite].sum()}/{elite.sum()}; top 5% {hit[top5].mean():.3f}')
    rng = np.random.default_rng(seed)
    aff = np.flatnonzero(hit)
    unaff = np.sort(rng.choice(np.flatnonzero(~hit), n_rand, replace=False))
    if n_aff != 'all' and int(n_aff) < len(aff):
        others = rng.permutation(aff[aff != b])[:int(n_aff) - 1]
        aff = np.sort(np.r_[b, others]).astype(int)
    idx = np.r_[aff, unaff]
    keys = np.array([exact_count(UX[k], UY[k]) for k in idx])
    group = np.where(~hit[idx], 'unaffected_random', np.where(elite[idx], 'elite_affected', 'other_affected'))
    meta = pd.DataFrame({'layout': idx, 'group': group, 'family': fam[idx], 'elite_family': elite[idx], 'top5pct': top5[idx],
                         'is_dataset_best': idx == b, 'dataset_W': tp[idx], 'colliding_keys': keys})
    bad = meta[(meta.group == 'unaffected_random') & (meta.colliding_keys > 0) | (meta.group != 'unaffected_random') & (meta.colliding_keys == 0)]
    if len(bad): print(f'WARNING: fast screen and exact key count disagree for {len(bad)} layouts: {bad.layout.tolist()[:10]}')
    meta.to_csv(os.path.join(d, 'meta.csv'), index=False)
    J = pd.concat([job_rows([f'L{k}_cf' for k in idx], 0, 100, UX[idx], UY[idx]),
                   job_rows([f'L{k}_bf' for k in idx], 1, 100, UX[idx], UY[idx])])
    J.to_csv(os.path.join(d, 'jobs.csv'), index=False)
    print(f'scan: {len(idx)} layouts ({(group != "unaffected_random").sum()} affected, {(group == "unaffected_random").sum()} unaffected) -> {len(J)} jobs')


def scan_table(root):
    from sim_jobs import collect
    d = os.path.join(root, 'scan')
    if not os.path.exists(os.path.join(d, 'meta.csv')): print('no scan/meta.csv'); return None
    meta = pd.read_csv(os.path.join(d, 'meta.csv')); R = collect(d)
    if len(R) == 0:
        meta['faithful_W'] = np.nan; meta['bugfree_W'] = np.nan
    else:
        R['layout'] = R.job_id.str.extract(r'^L(\d+)_')[0].astype(int)
        cf = R[R.exact == 0].set_index('layout').total_W; bf = R[R.exact == 1].set_index('layout').total_W
        meta['faithful_W'] = meta.layout.map(cf); meta['bugfree_W'] = meta.layout.map(bf)
    meta['inflation_W'] = meta.faithful_W - meta.bugfree_W
    meta['inflation_pct'] = 100 * meta.inflation_W / meta.bugfree_W
    meta['inflation_kW_per_buoy'] = meta.inflation_W / 1e3 / N
    meta['faithful_vs_dataset_pct'] = 100 * (meta.faithful_W / meta.dataset_W - 1)
    meta['bugfree_vs_dataset_pct'] = 100 * (meta.bugfree_W / meta.dataset_W - 1)
    meta.to_csv(os.path.join(root, 'scan.csv'), index=False)
    print(f'scan.csv: {len(meta)} layouts, {meta.faithful_W.notna().sum()} with faithful, {meta.bugfree_W.notna().sum()} with bug-free total')
    return meta


def rescore(run_dir, outdir):
    os.makedirs(outdir, exist_ok=True); parts = []
    for tag, (f, complete) in run_files(run_dir).items():
        rec = json.load(open(f)); S = rec['simulated']
        if not S: continue
        ids = [f'{tag}_{i:02d}' for i in range(len(S))]
        XS = [s['x'] for s in S]; YS = [s['y'] for s in S]
        for kR in (100, 200): parts.append(job_rows([f'{j}_bf_kR{kR}' for j in ids], 1, kR, XS, YS))
        print(f'{tag}: {len(S)} layouts ({"finished" if complete else "PARTIAL run"})')
    if not parts: print('no run-2A layouts found'); return 2
    x, y, _ = reference_layout()
    for kR in (100, 200): parts.append(job_rows([f'ref_bf_kR{kR}'], 1, kR, [x], [y]))
    J = pd.concat(parts); J.to_csv(os.path.join(outdir, 'jobs.csv'), index=False)
    print(f'rescore: {len(J)} jobs -> {outdir}/jobs.csv'); return 0


def best(run_dir, outdir, exact, kR):
    os.makedirs(outdir, exist_ok=True); parts = []
    for tag, (f, complete) in run_files(run_dir).items():
        rec = json.load(open(f)); S = rec['simulated']
        if not S: continue
        i = int(np.argmax([s['sim_W'] for s in S]))
        parts.append(job_rows([f'{tag}_best{i:02d}_kR{kR}'], exact, kR, [S[i]['x']], [S[i]['y']]))
        print(f'{tag}: best = proposal {i} ({S[i]["sim_W"]:,.1f} W at kR 100){"" if complete else " [PARTIAL run]"}')
    if not parts: print('no runs found'); return 2
    x, y, _ = reference_layout(); parts.append(job_rows([f'ref_kR{kR}'], exact, kR, [x], [y]))
    J = pd.concat(parts); J.to_csv(os.path.join(outdir, 'jobs.csv'), index=False)
    print(f'best: {len(J)} jobs (exact={exact}, kR {kR}) -> {outdir}/jobs.csv'); return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('a'); ap.add_argument('b', nargs='?')
    ap.add_argument('--n-affected', default='all'); ap.add_argument('--n-random', type=int, default=100); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--exact', type=int, default=0); ap.add_argument('--kR', type=int, default=200)
    o = ap.parse_args()
    if o.cmd == 'scan': scan(o.a, o.n_affected, o.n_random, o.seed)
    elif o.cmd == 'scan-table': scan_table(o.a)
    elif o.cmd == 'rescore': sys.exit(rescore(o.a, o.b))
    elif o.cmd == 'best': sys.exit(best(o.a, o.b, o.exact, o.kR))
    else: sys.exit(f'unknown command {o.cmd}')
