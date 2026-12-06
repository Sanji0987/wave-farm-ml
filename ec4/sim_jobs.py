# Run many single-layout simulations in parallel (vectorised simulator sim_vec, run_batch.m), resumable.
# usage: python -I sim_jobs.py <jobs.csv> <outdir> [--procs 24] [--chunk 2]
#   jobs.csv: header job_id,exact,kR,x1..xN,y1..yN ; exact 0 = cache-faithful (original's bug), 1 = bug-free (SIM_EXACT=1)
#   outdir/parts/: one Octave run per chunk (<= chunk layouts, same exact/kR): .ids, .in.csv, .out.csv (one row per
#   finished layout, flushed as it finishes), .log.  outdir/results.csv = every finished job (rebuilt at the end, also
#   when stopped by SIGTERM).  Re-running the same command skips finished jobs (resume).
# Exit 0 = all jobs done; 1 = some jobs failed (after one retry); 143 = stopped by SIGTERM (partial results kept).
import sys, os, time, signal, subprocess, argparse
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EC4 = os.path.dirname(HERE)
RUN_BATCH = os.path.join(EC4, 'loop_work', 'wave-farm-ml', 'simulator', 'run_batch.m')
SIM = os.path.join(EC4, 'sim_vec'); CLIM = os.path.join(EC4, 'climate', 'climate_Perth.mat')
K_PTO, D_PTO = '407400', '96500'


def collect(outdir):
    """all finished rows from outdir/parts -> DataFrame (job_id, exact, kR, total_W, q, sim_seconds, pb1..pbN)."""
    pdir = os.path.join(outdir, 'parts'); rows = []
    if not os.path.isdir(pdir): return pd.DataFrame()
    for f in sorted(os.listdir(pdir)):
        if not f.endswith('.ids'): continue
        stem = f[:-4]; ids = open(os.path.join(pdir, f)).read().split()
        meta = stem.split('__')[0]                      # e<exact>_k<kR>
        exact, kR = int(meta.split('_')[0][1:]), int(meta.split('_')[1][1:])
        fo = os.path.join(pdir, stem + '.out.csv')
        if not os.path.exists(fo): continue
        for jid, line in zip(ids, open(fo).read().splitlines()):
            v = line.strip().split(',')
            if len(v) < 4: continue                      # a half-written last line (killed mid-write)
            try: vals = [float(z) for z in v]
            except ValueError: continue
            rows.append([jid, exact, kR] + vals)
    if not rows: return pd.DataFrame()
    n = max(len(r) for r in rows) - 6
    df = pd.DataFrame([r for r in rows if len(r) == n + 6],
                      columns=['job_id', 'exact', 'kR', 'total_W', 'q', 'sim_seconds'] + [f'pb{i}' for i in range(1, n + 1)])
    return df.drop_duplicates('job_id', keep='first')


def write_results(outdir, njobs=None):
    df = collect(outdir)
    if len(df): df.to_csv(os.path.join(outdir, 'results.csv'), index=False)
    print(f'{time.strftime("%F %T")} results.csv: {len(df)}' + (f' of {njobs} jobs' if njobs else ''), flush=True)
    return df


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('jobs'); ap.add_argument('outdir')
    ap.add_argument('--procs', type=int, default=int(os.environ.get('PROCS', 24))); ap.add_argument('--chunk', type=int, default=2)
    a = ap.parse_args()
    jobs = pd.read_csv(a.jobs)
    pdir = os.path.join(a.outdir, 'parts'); os.makedirs(pdir, exist_ok=True)
    done = set(collect(a.outdir).get('job_id', pd.Series(dtype=str)).tolist())
    todo = jobs[~jobs.job_id.isin(done)]
    print(f'{time.strftime("%F %T")} {len(jobs)} jobs, {len(done & set(jobs.job_id))} already done, {len(todo)} to run; '
          f'{a.procs} processes, chunks of {a.chunk}', flush=True)
    run_id = time.strftime('%Y%m%d%H%M%S')
    if len(todo) <= 2 * a.procs: a.chunk = 1        # small job lists: one layout per process, all in parallel
    chunks = []
    for (exact, kR), g in todo.groupby(['exact', 'kR'], sort=False):
        for c0 in range(0, len(g), a.chunk):
            chunks.append((int(exact), int(kR), g.iloc[c0:c0 + a.chunk]))
    chunks.sort(key=lambda c: -c[1])                   # kR 200 (slower) first, for load balance
    running, failed, k = [], [], 0
    stop = {'v': False}

    def on_term(sig, frm):
        stop['v'] = True
        for p, *_ in running:
            if p.poll() is None: p.terminate()
    signal.signal(signal.SIGTERM, on_term)

    def launch(exact, kR, g, tag):
        stem = os.path.join(pdir, f'e{exact}_k{kR}__{run_id}_{tag}')
        open(stem + '.ids', 'w').write('\n'.join(g.job_id) + '\n')
        np.savetxt(stem + '.in.csv', g.drop(columns=['job_id', 'exact', 'kR']).to_numpy(float), delimiter=',', fmt='%.4f')
        env = dict(os.environ, SIM_EXACT=str(exact), OMP_NUM_THREADS='1')
        p = subprocess.Popen(['octave-cli', '--no-gui', '--norc', RUN_BATCH, SIM, CLIM, stem + '.in.csv', K_PTO, D_PTO, str(kR),
                              stem + '.out.csv'], stdout=open(stem + '.log', 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
        return p, exact, kR, g, stem, tag

    queue = [(e, kR, g, f'{i:05d}') for i, (e, kR, g) in enumerate(chunks)]
    retried = set(); t0 = time.time(); nfin = 0
    while (queue or running) and not stop['v']:
        while queue and len(running) < a.procs and not stop['v']:
            running.append(launch(*queue.pop(0)))
        time.sleep(2)
        for item in list(running):
            p, exact, kR, g, stem, tag = item
            if p.poll() is None: continue
            running.remove(item)
            nrow = len(open(stem + '.out.csv').read().splitlines()) if os.path.exists(stem + '.out.csv') else 0
            if p.returncode != 0 or nrow < len(g):
                left = g.iloc[nrow:]
                print(f'{time.strftime("%F %T")} chunk {os.path.basename(stem)} exit {p.returncode}, {nrow}/{len(g)} rows', flush=True)
                if not stop['v']:
                    if stem not in retried:
                        retried.add(stem); queue.append((exact, kR, left, tag + 'r'))
                    else:
                        failed += list(left.job_id)
            nfin += nrow
            if nfin and nrow:
                el = time.time() - t0
                print(f'{time.strftime("%F %T")} {nfin}/{len(todo)} done this session, {el/60:.1f} min, '
                      f'ETA {el / nfin * (len(todo) - nfin) / 60:.0f} min', flush=True)
    for p, *_ in running:
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired: p.kill()
    df = write_results(a.outdir, len(jobs))
    if stop['v']:
        print('stopped by SIGTERM; partial results kept', flush=True); sys.exit(143)
    missing = set(jobs.job_id) - set(df.get('job_id', []))
    if failed or missing:
        print(f'FAILED jobs: {len(missing)} missing: {sorted(missing)[:20]}', flush=True); sys.exit(1)
    sys.exit(0)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--collect':
        write_results(sys.argv[2])
    else:
        main()
