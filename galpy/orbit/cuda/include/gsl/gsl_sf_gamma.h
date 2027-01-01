// GSL's gamma functions for the GPU: the regularized incomplete gamma function
// P(a,x) for 0 < a < 10 with GSL's own algorithm (series for x < 20, above that
// 1-Q with Q from its continued fraction or its asymptotic series)
#pragma once
#include <math.h>
#define GAMMA_INC_EPS 2.2204460492503131e-16
static double gsl_sf_gamma(double a){
  return tgamma(a);
}
static double gsl_sf_lnbeta(double a,double b){
  return lgamma(a) + lgamma(b) - lgamma(a + b);
}
static double gamma_inc_D(double a,double x){
  return exp(a * log(x) - x - lgamma(a + 1.));
}
static double gamma_inc_P_series(double a,double x){
  double sum= 1., term= 1.;
  for (int n=1; n < 10000; n++){
    term*= x / (a + n);
    sum+= term;
    if ( n >= x - a && term < GAMMA_INC_EPS * sum ) break;
  }
  return gamma_inc_D(a,x) * sum;
}
static double gamma_inc_Q_large_x(double a,double x){
  double sum= 1., term= 1., last= 1.;
  for (int n=1; n < 5000; n++){
    term*= (a - n) / x;
    if ( fabs(term) > fabs(last) || fabs(term) < GAMMA_INC_EPS * fabs(sum) )
      break;
    sum+= term;
    last= term;
  }
  return gamma_inc_D(a,x) * a / x * sum;
}
static double gamma_inc_Q_CF(double a,double x){
  // modified Lentz algorithm; all terms are positive for x >= 20, a < 10
  double hn= 1., Cn= 1e47, Dn= 1.;
  for (int n=2; n < 5000; n++){
    double an= (n % 2 ? 0.5 * (n - 1) : 0.5 * n - a) / x;
    Dn= 1. / (1. + an * Dn);
    Cn= 1. + an / Cn;
    hn*= Cn * Dn;
    if ( fabs(Cn * Dn - 1.) < GAMMA_INC_EPS ) break;
  }
  return gamma_inc_D(a,x) * a / x * hn;
}
static double gsl_sf_gamma_inc_P(double a,double x){
  if ( x <= 0. ) return 0.;
  if ( x < 20. ) return gamma_inc_P_series(a,x);
  return 1. - ( a > 0.2 * x ? gamma_inc_Q_CF(a,x) : gamma_inc_Q_large_x(a,x) );
}
static double gsl_sf_gamma_inc(double a,double x){
  return tgamma(a) * ( 1. - gsl_sf_gamma_inc_P(a,x) );
}
