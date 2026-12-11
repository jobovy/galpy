#include <math.h>
#include <galpy_potentials.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
//TruncatedTwoPowerSphericalPotential: two-power profiles with an r^-1 cusp,
//(1+r/a)^-k beyond it, closed-form for NFW (k=2) and Hernquist (k=3) and
//integrated by quadrature (or tabulated) otherwise, with the Baltz, Marshall &
//Oguri (2009) truncation (rc^2/(rc^2+r^2))^n. Mirrors
//TruncatedTwoPowerSphericalPotential.py, which has the derivation.
//Arguments: amp, a, k, n, Nt, then either rc (Nt = 0) or tgrid[Nt] followed
//by the power-basis coefficients of log rc(t)'s not-a-knot cubic spline, four per
//interval (highest power first); for k other than 2 and 3, then the quadrature
//(P panels of the N-point Gauss-Legendre rule: P, N, its nodes[N] and
//weights[N]) and interp; for interp = 1, then the grid of the tables (xi0, hxi,
//Nxi, eta0, heta, Neta) and the tables of ln F and ln H, each
//[Neta+1][Nxi+1][3][nq] (nq = 3, or 1 for Neta = 0) of their derivatives in
//xi = ln(r/a) and eta = ln(rc/a).
#define TTPS_SMALL_X 0.1
#define TTPS_LARGE_X 10.0
#define TTPS_NSERIES 20
// binomial(-m,i), the coefficient of s^i in (1+s)^(-m)
static double ttps_binom_neg(double m, int i) {
  double out = 1.0;
  int ii;
  for (ii = 1; ii <= i; ii++)
    out *= (double)(m + ii - 1) / ii;
  return (i % 2) ? -out : out;
}
// tau^(2n) P / (1+tau^2)^p without forming tau^(2n)
static double ttps_c(double P, int p, double rn, double opT, int n) {
  return rn * P * pow(opT, n - p);
}
// Partial-fraction coefficients of the enclosed-mass (F, which=0) or
// outer-potential (H, which=1) integrand: A[0..k-1] here, and the j-th
// (B_j, C_j) pair through ttps_BC
static void ttps_A(int k, int n, int which, double tau, double *A) {
  double T = tau * tau, opT = 1.0 + T, rn = pow(T / opT, n);
  if (k == 2 && which == 0) {
    A[0] = ttps_c(T - (2 * n - 1), n + 1, rn, opT, n);
    A[1] = ttps_c(-1.0, n, rn, opT, n);
  } else if (k == 2) {
    A[0] = ttps_c(2.0 * n, n + 1, rn, opT, n);
    A[1] = ttps_c(1.0, n, rn, opT, n);
  } else if (which == 0) {
    A[0] = ttps_c(3 * n * T - n * (2 * n - 1), n + 2, rn, opT, n);
    A[1] = ttps_c(T - (2 * n - 1), n + 1, rn, opT, n);
    A[2] = ttps_c(-1.0, n, rn, opT, n);
  } else {
    A[0] = ttps_c(n * (2 * n + 1) - n * T, n + 2, rn, opT, n);
    A[1] = ttps_c(2.0 * n, n + 1, rn, opT, n);
    A[2] = ttps_c(1.0, n, rn, opT, n);
  }
}
static void ttps_BC(int k, int n, int which, double tau, int j, double *B,
                    double *C) {
  double T = tau * tau, opT = 1.0 + T, rn = pow(T / opT, n);
  int m = n - j + 1;
  if (k == 2 && which == 0) {
    *B = ttps_c((2 * m - 1) - T, m + 1, rn, opT, n);
    *C = ttps_c(2.0 * T - 2 * (m - 1), m + 1, rn, opT, n);
  } else if (k == 2) {
    *B = ttps_c(-2.0 * m, m + 1, rn, opT, n);
    *C = ttps_c((2 * m - 1) - T, m + 1, rn, opT, n);
  } else if (which == 0) {
    *B = ttps_c(m * (2 * m - 1) - 3 * m * T, m + 2, rn, opT, n);
    *C = ttps_c(-T * T + (5 * m - 2) * T - (m - 1) * (2 * m - 1), m + 2, rn,
                opT, n);
  } else {
    *B = ttps_c(m * T - m * (2 * m + 1), m + 2, rn, opT, n);
    *C = ttps_c(m * (2 * m - 1) - 3 * m * T, m + 2, rn, opT, n);
  }
}
// log[(1+x)/sqrt(1+x^2/tau^2)], in a form that stays bounded at large x
static double ttps_log_ratio(double x, double tau) {
  double v;
  if (x > (tau > 1.0 ? tau : 1.0)) {
    v = 1.0 / x;
    return log(tau) + log1p(v) - 0.5 * log1p(tau * v * tau * v);
  }
  return log1p(x) - 0.5 * log1p((x / tau) * (x / tau));
}
static double ttps_F_closed(double x, double tau, int k, int n) {
  double A[3], B, C, out, xq, r, L, lx, J, q;
  int j;
  ttps_A(k, n, 0, tau, A);
  xq = x < 1e100 ? x : 1e100;
  r = xq / tau;
  L = log1p(r * r);
  lx = log1p(x);
  out = A[0] * ttps_log_ratio(x, tau);
  for (j = 2; j <= k; j++)
    out -= A[j - 1] / (j - 1) * expm1(-(j - 1) * lx);
  for (j = 2; j <= n; j++) {
    ttps_BC(k, n, 0, tau, j, &B, &C);
    out -= B / (2 * (j - 1) * pow(tau, 2 * (j - 1))) * expm1(-(j - 1) * L);
  }
  J = atan(r) / tau;
  ttps_BC(k, n, 0, tau, 1, &B, &C);
  out += C * J;
  q = xq * xq + tau * tau;
  for (j = 1; j < n; j++) {
    J = xq * pow(1.0 / q, j) / (2 * j * tau * tau) +
        (2 * j - 1) / (2 * j * tau * tau) * J;
    ttps_BC(k, n, 0, tau, j + 1, &B, &C);
    out += C * J;
  }
  return out;
}
static double ttps_H_closed(double x, double tau, int k, int n) {
  double A[3], B, C, out, q, K;
  int j;
  ttps_A(k, n, 1, tau, A);
  out = A[0] * (log(tau) - ttps_log_ratio(x, tau));
  for (j = 2; j <= k; j++)
    out += A[j - 1] / ((j - 1) * pow(1.0 + x, j - 1));
  q = x * x + tau * tau;
  for (j = 2; j <= n; j++) {
    ttps_BC(k, n, 1, tau, j, &B, &C);
    out += B / (2 * (j - 1) * pow(q, j - 1));
  }
  K = atan2(tau, x) / tau;
  ttps_BC(k, n, 1, tau, 1, &B, &C);
  out += C * K;
  for (j = 1; j < n; j++) {
    K = (2 * j - 1) / (2 * j * tau * tau) * K -
        x / (2 * j * tau * tau * pow(q, j));
    ttps_BC(k, n, 1, tau, j + 1, &B, &C);
    out += C * K;
  }
  return out;
}
static double ttps_H_series(double x, double tau, double k, int n) {
  double v = 1.0 / x, w2 = (tau * v) * (tau * v), out = 0.0, w2j = 1.0, inner;
  int i, j;
  for (j = 0; j <= TTPS_NSERIES / 2; j++) {
    inner = 0.0;
    for (i = TTPS_NSERIES - 2 * j; i >= 0; i--)
      inner = inner * v + ttps_binom_neg(k, i) / (k + 2 * n - 1 + i + 2 * j);
    out += ttps_binom_neg(n, j) * w2j * inner;
    w2j *= w2;
  }
  return pow(v, k - 1) * pow(w2, n) * out;
}
// D_m = d_m mu^m: the Taylor coefficients of the enclosed-mass integrand,
// scaled by its radius of convergence mu = min(1,tau)
static void ttps_series_coeffs(double tau, double mu, double k, int n,
                               double *D) {
  double rho2 = (mu / tau) * (mu / tau), mu_p[TTPS_NSERIES + 1],
         rho2_p[TTPS_NSERIES / 2 + 1];
  int m, j;
  mu_p[0] = 1.0;
  rho2_p[0] = 1.0;
  for (m = 1; m <= TTPS_NSERIES; m++)
    mu_p[m] = mu_p[m - 1] * mu;
  for (j = 1; j <= TTPS_NSERIES / 2; j++)
    rho2_p[j] = rho2_p[j - 1] * rho2;
  for (m = 0; m <= TTPS_NSERIES; m++) {
    D[m] = 0.0;
    for (j = 0; j <= m / 2; j++)
      D[m] += ttps_binom_neg(k, m - 2 * j) * ttps_binom_neg(n, j) *
              mu_p[m - 2 * j] * rho2_p[j];
  }
}
// The other outer slopes (k other than 2 and 3)
// int_x^inf s^p / [(1+s)^k (1+s^2/tau^2)^n] ds, p = 0, 1, from the asymptotic
// series, with the positive power of 1/x (0 at x = inf for any k > 0)
static double ttps_tail_series(double x, double tau, double k, int n, int p) {
  double v = 1.0 / x, w2 = (tau * v) * (tau * v), out = 0.0, w2j = 1.0, inner;
  int i, j;
  for (j = 0; j <= TTPS_NSERIES / 2; j++) {
    inner = 0.0;
    for (i = TTPS_NSERIES - 2 * j; i >= 0; i--)
      inner = inner * v + ttps_binom_neg(k, i) / (k + 2 * n - 1 - p + i + 2 * j);
    out += ttps_binom_neg(n, j) * w2j * inner;
    w2j *= w2;
  }
  return pow(tau, 2 * n) * pow(v, k + 2 * n - 1 - p) * out;
}
// int_0^x 1 / [(1+s)^k (1+s^2/tau^2)^n] ds from the Taylor series
static double ttps_E_series(double x, double tau, double k, int n) {
  double mu = tau < 1.0 ? tau : 1.0, D[TTPS_NSERIES + 1], u = x / mu, P = 0.0;
  int m;
  ttps_series_coeffs(tau, mu, k, n, D);
  for (m = TTPS_NSERIES; m >= 0; m--)
    P = P * u + D[m] / (m + 1);
  return x * P;
}
// F(x)/x^p, p = 0, 1, 2, from the Taylor series
static double ttps_F_series(double x, double tau, double k, int n, int p) {
  double mu = tau < 1.0 ? tau : 1.0, D[TTPS_NSERIES + 1], u = x / mu, P = 0.0;
  int m;
  ttps_series_coeffs(tau, mu, k, n, D);
  for (m = TTPS_NSERIES; m >= 0; m--)
    P = P * u + D[m] / (m + 2);
  return p < 2 ? pow(x, 2 - p) * P : P;
}
// the arguments of the other outer slopes, after the rc arguments
static double *ttps_gen(double *args) {
  int Nt = (int) *(args + 4);
  return args + 5 + (Nt == 0 ? 1 : Nt + 4 * (Nt - 1));
}
// int_lo^hi s^p / [(1+s)^k (1+s^2/tau^2)^n] ds by the composite
// Gauss-Legendre rule in ln s
static double ttps_quad(double lo, double hi, double tau, double k, int n,
                        int p, double *gen) {
  int P = (int) gen[0], N = (int) gen[1], i, j;
  double a = log(lo), L = log(hi) - a, xi, s, out = 0.0;
  for (j = 0; j < P; j++)
    for (i = 0; i < N; i++) {
      xi = a + L * ((j + 0.5 + 0.5 * gen[2 + i]) / P);
      s = exp(xi);
      out += exp((1.0 + p) * xi - k * log1p(s) -
                 n * log1p((s / tau) * (s / tau))) *
             (gen[2 + N + i] / (2 * P));
    }
  return L * out;
}
// the grid and tables of interp = 1, or NULL
static double *ttps_tab(double *gen) {
  int N = (int) gen[1];
  return gen[2 + 2 * N] ? gen + 3 + 2 * N : NULL;
}
// the quintic Hermite basis on [0,1]: [node][order]
static void ttps_qh_basis(double t, double b[2][3]) {
  double t2 = t * t, t3 = t2 * t, t4 = t3 * t, t5 = t4 * t;
  b[0][0] = 1.0 - 10.0 * t3 + 15.0 * t4 - 6.0 * t5;
  b[0][1] = t - 6.0 * t3 + 8.0 * t4 - 3.0 * t5;
  b[0][2] = 0.5 * (t2 - 3.0 * t3 + 3.0 * t4 - t5);
  b[1][0] = 10.0 * t3 - 15.0 * t4 + 6.0 * t5;
  b[1][1] = -4.0 * t3 + 7.0 * t4 - 3.0 * t5;
  b[1][2] = 0.5 * (t3 - 2.0 * t4 + t5);
}
// the (bi)quintic Hermite interpolant of table which (0: ln F, 1: ln H)
static double ttps_tab_interp(double *tab, int which, double xi, double eta) {
  int Nxi = (int) tab[2], Neta = (int) tab[5], nq = Neta ? 3 : 1;
  double xi0 = tab[0], hxi = tab[1], eta0 = tab[3], heta = tab[4];
  double *D = tab + 6 + which * (Neta + 1) * (Nxi + 1) * 3 * nq, *Dn;
  double u = (xi - xi0) / hxi, v, bx[2][3], be[2][3], wx[2][3], hq[3];
  double out = 0.0, inner, emax = eta0 + Neta * heta;
  int i, j, a, b, p, q;
  i = (int) floor(u);
  i = i < 0 ? 0 : (i > Nxi - 1 ? Nxi - 1 : i);
  ttps_qh_basis(u - i, bx);
  for (a = 0; a < 2; a++) {
    wx[a][0] = bx[a][0];
    wx[a][1] = bx[a][1] * hxi;
    wx[a][2] = bx[a][2] * (hxi * hxi);
  }
  if (!Neta) {
    for (a = 0; a < 2; a++)
      for (p = 0; p < 3; p++)
        out += D[(i + a) * 3 + p] * wx[a][p];
    return out;
  }
  // (rc(t) leaves the table only by round-off)
  v = ((eta < eta0 ? eta0 : (eta > emax ? emax : eta)) - eta0) / heta;
  j = (int) floor(v);
  j = j < 0 ? 0 : (j > Neta - 1 ? Neta - 1 : j);
  ttps_qh_basis(v - j, be);
  hq[0] = 1.0;
  hq[1] = heta;
  hq[2] = heta * heta;
  for (b = 0; b < 2; b++)
    for (a = 0; a < 2; a++) {
      Dn = D + ((j + b) * (Nxi + 1) + i + a) * 9;
      for (q = 0; q < 3; q++) {
        inner = 0.0;
        for (p = 0; p < 3; p++)
          inner += Dn[3 * p + q] * wx[a][p];
        out += inner * be[b][q] * hq[q];
      }
    }
  return out;
}
// F(x) for x >= _SMALL_X min(1,tau): the Taylor series at x0 = _SMALL_X
// min(1,tau) plus the quadrature from x0 (or the table) up to X = _LARGE_X
// max(1,tau), beyond it F(X) plus the asymptotic series of int_X^x
static double ttps_F_general(double x, double tau, double k, int n,
                             double *gen) {
  double X = TTPS_LARGE_X * (tau > 1.0 ? tau : 1.0), xm = x > X ? X : x;
  double x0 = TTPS_SMALL_X * (tau < 1.0 ? tau : 1.0), *tab = ttps_tab(gen), F;
  if (tab)
    F = exp(ttps_tab_interp(tab, 0, log(xm), log(tau)));
  else
    F = ttps_F_series(x0, tau, k, n, 0) + ttps_quad(x0, xm, tau, k, n, 1, gen);
  if (x > X)
    F += ttps_tail_series(X, tau, k, n, 1) - ttps_tail_series(x, tau, k, n, 1);
  return F;
}
// H(x) for x <= _LARGE_X max(1,tau): the asymptotic series at x1 = _LARGE_X
// max(1,tau) plus the quadrature to x1 (or the table) down to X = _SMALL_X
// min(1,tau), below it H(X) plus the Taylor series of int_x^X
static double ttps_H_general(double x, double tau, double k, int n,
                             double *gen) {
  double X = TTPS_SMALL_X * (tau < 1.0 ? tau : 1.0), xm = x < X ? X : x;
  double x1 = TTPS_LARGE_X * (tau > 1.0 ? tau : 1.0), *tab = ttps_tab(gen), H;
  if (tab)
    H = exp(ttps_tab_interp(tab, 1, log(xm), log(tau)));
  else
    H = ttps_tail_series(x1, tau, k, n, 0) + ttps_quad(xm, x1, tau, k, n, 0, gen);
  if (x < X)
    H += ttps_E_series(X, tau, k, n) - ttps_E_series(x, tau, k, n);
  return H;
}
// F(x)/x^p, p = 0, 1, 2 (gen: the arguments of the other outer slopes, or
// NULL for the closed forms)
static double ttps_Fx(double x, double tau, double k, int n, int p,
                      double *gen) {
  if (x < TTPS_SMALL_X * (tau < 1.0 ? tau : 1.0))
    return ttps_F_series(x, tau, k, n, p);
  if (gen)
    return ttps_F_general(x, tau, k, n, gen) / pow(x, p);
  return ttps_F_closed(x, tau, (int) k, n) / pow(x, p);
}
static double ttps_H(double x, double tau, double k, int n, double *gen) {
  double nu = tau > 1.0 ? tau : 1.0;
  if (x > TTPS_LARGE_X * nu)
    return gen ? ttps_tail_series(x, tau, k, n, 0) : ttps_H_series(x, tau, k, n);
  if (gen)
    return ttps_H_general(x, tau, k, n, gen);
  return ttps_H_closed(x, tau, (int) k, n);
}
// The arguments of the other outer slopes, or NULL for the closed forms
static double *ttps_general(double *args) {
  double k = *(args + 2);
  return (k == 2.0 || k == 3.0) ? NULL : ttps_gen(args);
}
int TruncatedTwoPowerSphericalPotential_nargs(double *args) {
  double *gen = ttps_general(args), *tab;
  int nrc = (int) (ttps_gen(args) - args), N, Nxi, Neta;
  if (!gen)
    return nrc;
  N = (int) gen[1];
  tab = ttps_tab(gen);
  if (!tab)
    return nrc + 3 + 2 * N;
  Nxi = (int) tab[2];
  Neta = (int) tab[5];
  return nrc + 3 + 2 * N + 6 + 2 * (Nxi + 1) * (Neta + 1) * 3 * (Neta ? 3 : 1);
}
// rc(t): exp of the log rc spline, held at its end values outside tgrid
static double ttps_rc(double t, double *args) {
  int Nt = (int) *(args + 4);
  double *tgrid, *c, dt;
  int lo, hi, mid;
  if (Nt == 0)
    return *(args + 5);
  tgrid = args + 5;
  c = args + 5 + Nt;
  if (t < tgrid[0])
    t = tgrid[0];
  if (t > tgrid[Nt - 1])
    t = tgrid[Nt - 1];
  lo = 0;
  hi = Nt - 2;
  while (lo < hi) { // last interval with tgrid[i] <= t
    mid = (lo + hi + 1) / 2;
    if (tgrid[mid] <= t)
      lo = mid;
    else
      hi = mid - 1;
  }
  c += 4 * lo;
  dt = t - tgrid[lo];
  return exp(((c[0] * dt + c[1]) * dt + c[2]) * dt + c[3]);
}
double TruncatedTwoPowerSphericalPotentialrdens(
    double r, double t, struct potentialArg *potentialArgs) {
  double *args = potentialArgs->args;
  double a = *(args + 1);
  double k = *(args + 2);
  int n = (int) *(args + 3);
  double tau = ttps_rc(t, args) / a, x = r / a;
  return pow(1.0 + (x / tau) * (x / tau), -n) / (x * pow(1.0 + x, k)) /
         (4.0 * M_PI * a * a * a);
}
double TruncatedTwoPowerSphericalPotentialrevaluate(
    double r, double t, struct potentialArg *potentialArgs) {
  double *args = potentialArgs->args;
  double a = *(args + 1);
  double k = *(args + 2), *gen = ttps_general(args);
  int n = (int) *(args + 3);
  double tau = ttps_rc(t, args) / a, x = r / a;
  return -(ttps_Fx(x, tau, k, n, 1, gen) + ttps_H(x, tau, k, n, gen)) / a;
}
double TruncatedTwoPowerSphericalPotentialrforce(
    double r, double t, struct potentialArg *potentialArgs) {
  double *args = potentialArgs->args;
  double a = *(args + 1);
  double k = *(args + 2), *gen = ttps_general(args);
  int n = (int) *(args + 3);
  double tau = ttps_rc(t, args) / a, x = r / a;
  return -ttps_Fx(x, tau, k, n, 2, gen) / (a * a);
}
double TruncatedTwoPowerSphericalPotentialr2deriv(
    double r, double t, struct potentialArg *potentialArgs) {
  double *args = potentialArgs->args;
  double a = *(args + 1);
  double k = *(args + 2), *gen = ttps_general(args);
  int n = (int) *(args + 3);
  double tau = ttps_rc(t, args) / a, x = r / a;
  double mu = tau < 1.0 ? tau : 1.0, D[TTPS_NSERIES + 1], u, P;
  int m;
  if (x < TTPS_SMALL_X * mu) {
    // the 1/x terms of 4 pi rho and -2 M / r^3 cancel analytically
    ttps_series_coeffs(tau, mu, k, n, D);
    u = x / mu;
    P = 0.0;
    for (m = TTPS_NSERIES; m >= 1; m--)
      P = P * u + D[m] * m / (m + 2);
    return P / mu / (a * a * a);
  }
  P = gen ? ttps_F_general(x, tau, k, n, gen) : ttps_F_closed(x, tau, (int) k, n);
  return (pow(1.0 + (x / tau) * (x / tau), -n) / (x * pow(1.0 + x, k)) -
          2.0 * P / (x * x * x)) /
         (a * a * a);
}
