# Integral-cache key collisions of the original simulator, per layout.
# exact_count(): Python port of vec/dbg_collide.m (same key arithmetic, same double evaluation order, s = -16):
#   key = 173*(173*(173*(23*p) + s) + nu) + R over all ordered buoy pairs (incl. self, R = 0) and all (n,m,nd,md,nu);
#   a key "collides" when it is shared by more than one distinct (p, nu, R) (R rounded to 1e-6 m).
# affected_mask(): the fast screen of vec/count_collisions.py (boolean only), used to pick the 578 affected layouts.
import numpy as np

S_KEY = -16.0
_PN = []
for n in range(4):
    for m in range(n + 1):
        for nd in range(4):
            for md in range(nd + 1):
                for nu in sorted({md - m, md + m}):
                    _PN.append((n + nd, nu))
_PN = np.array(_PN, float)
_BASE = 173.0 * (173.0 * (173.0 * (23.0 * _PN[:, 0]) + S_KEY) + _PN[:, 1])


def exact_count(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    dx = x[:, None] - x[None, :]; dy = y[:, None] - y[None, :]
    R = np.sqrt(dx * dx + dy * dy).ravel()
    key = (_BASE[:, None] + R[None, :]).ravel()
    p = np.repeat(_PN[:, 0], R.size); nu = np.repeat(_PN[:, 1], R.size)
    Rr = np.tile(np.floor(R * 1e6 + 0.5) / 1e6, len(_PN))
    trip = np.unique(np.stack([key, p, nu, Rr], 1), axis=0)
    _, c = np.unique(trip[:, 0], return_counts=True)
    return int((c > 1).sum())


def affected_mask(UX, UY):
    nus = {}
    for n in range(4):
        for m in range(n + 1):
            for nd in range(4):
                for md in range(nd + 1):
                    nus.setdefault(n + nd, set()).update({md - m, md + m})
    dnu = sorted({abs(a - b) for s in nus.values() for a in s for b in s if a != b})
    shifts = [173.0 * k for k in dnu]
    iu, ju = np.triu_indices(UX.shape[1], 1)
    hit = np.zeros(len(UX), bool)
    for k in range(len(UX)):
        R = np.unique(np.round(np.hypot(UX[k, iu] - UX[k, ju], UY[k, iu] - UY[k, ju]), 6))
        R = np.r_[0.0, R]
        S = set(R.tolist())
        hit[k] = any(round(r + s, 6) in S for r in R for s in shifts)
    return hit


if __name__ == '__main__':      # check against vec/dbg_collide.m: python3 collisions.py <pos 2xN csv> ...
    import sys
    for f in sys.argv[1:]:
        P = np.loadtxt(f, delimiter=',', ndmin=2)
        print(f'{f}: {exact_count(P[0], P[1])} colliding keys')
