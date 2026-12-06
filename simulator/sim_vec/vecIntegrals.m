function INT = vecIntegrals(K, s, Rv)
% Vectorised replacement for the per-key integrals of arraySubmergedSphereParfor.m (ec4_checks, 29 Nov 2026).
%   I(p, nu, R) = int_0^inf x^p (x+K)/(x-K) exp(s x) J_nu(x R) dx,  p = 0..6, nu = 0..6, for every R in Rv (R >= 0).
% Same path as the original: [0, 0.7K] -> K+0.1Ki -> 1.25K -> 1.5K (passes above the pole at x = K), then the real axis.
% Real-axis tail [1.5K, inf): split at x0 = max(1.5K, C/R) (capped at 1.5K + XCAP):
%   [1.5K, x0]  composite Gauss-Legendre in tau = log(x / 1.5K)
%   [x0, inf)   = Re( int over x = x0 + i t, t >= 0, of g(x) H1_nu(x R) dx )   (g real on the real axis, no poles to the right of K;
%               H1 decays upward; starting at x0*R >= C keeps |Y_nu| small, so no cancellation)
% Returns INT(p+1, nu+1, j) for Rv(j). Negative orders: J_{-nu} = (-1)^nu J_nu (exact in Octave, checked).
P = (0:6).'; NU = 0:6; nR = numel(Rv); Rv = Rv(:).';
INT = zeros(7, 7, nR);
C = 25; XCAP = 4.5;
[gx, gw] = gl(20);

g = @(X) (X + K) ./ (X - K) .* exp(s * X);        % times x^p, handled with powers below

% ---- 1) contour [0, 1.5K], 4 straight segments; nodes shared by all R with the same panel count
pts = [0, 0.7*K, K + 0.1*K*1i, 1.25*K, 1.5*K];
for sg = 1:4
  a = pts(sg); b = pts(sg + 1); Lseg = abs(b - a);
  npan = ceil(Rv * Lseg / 4) + 1;                % <= 4 rad of phase per 20-node panel
  for np = unique(npan)
    idx = find(npan == np);
    [X, W] = panels(a, b, np, gx, gw);           % row vectors
    G = (X .^ P) .* (W .* g(X));                 % 7 x nX
    Z = Rv(idx).' * X;                           % nRg x nX
    for k = 1:7
      INT(:, k, idx) = INT(:, k, idx) + reshape(G * besselj(NU(k), Z).', 7, 1, numel(idx));
    end
  end
end

% ---- 2) real segment [1.5K, x0(R)], log substitution, 24 panels x 20 nodes (per-R nodes)
x1 = 1.5 * K;
x0 = min(x1 + XCAP, max(x1, C ./ Rv));            % R = 0 -> cap
has_real = x0 > x1;
if any(has_real)
  idx = find(has_real);
  tau1 = log(x0(idx) / x1);                       % per R
  [u, wu] = panels(0, 1, 24, gx, gw);             % nodes on [0,1]
  T = tau1.' * u;                                 % nRg x nX
  X = x1 * exp(T);
  W = (tau1.' * wu) .* X;                         % dx = x dtau
  base = W .* g(X);
  Z = X .* Rv(idx).';
  for k = 1:7
    Jk = besselj(NU(k), Z);
    for pp = 1:7
      INT(pp, k, idx) = INT(pp, k, idx) + reshape(sum(base .* X .^ P(pp) .* Jk, 2), 1, 1, numel(idx));
    end
  end
end

% ---- 3) rotated tail from x0 upward: x = x0 + i u / R, u in [0, 48]
has_rot = (x0 < x1 + XCAP) & (Rv > 0);
if any(has_rot)
  idx = find(has_rot);
  [u, wu] = panels(0, 48, 12, gx, gw);
  Rg = Rv(idx).';
  X = x0(idx).' + 1i * (u ./ Rg);                 % nRg x nX
  W = (1i ./ Rg) .* wu;
  base = W .* g(X);
  Z = X .* Rg;
  for k = 1:7
    Hk = besselh(NU(k), 1, Z);
    for pp = 1:7
      INT(pp, k, idx) = INT(pp, k, idx) + reshape(real(sum(base .* X .^ P(pp) .* Hk, 2)), 1, 1, numel(idx));
    end
  end
end
end

function [X, W] = panels(a, b, np, gx, gw)
% composite Gauss-Legendre on the straight segment a -> b (complex allowed), np equal panels
e = linspace(0, 1, np + 1); h = diff(e);
mid = (e(1:end-1) + e(2:end)) / 2;
t = mid + (h / 2) .* gx(:);                       % nodes per panel in columns
w = (h / 2) .* gw(:);
X = a + (b - a) * t(:).'; W = (b - a) * w(:).';
end

function [x, w] = gl(n)
% Gauss-Legendre nodes/weights on [-1, 1] (Golub-Welsch)
k = 1:n-1; beta = k ./ sqrt(4 * k.^2 - 1);
[V, D] = eig(diag(beta, 1) + diag(beta, -1));
[x, i] = sort(diag(D)); w = 2 * V(1, i).^2; x = x.';
end
