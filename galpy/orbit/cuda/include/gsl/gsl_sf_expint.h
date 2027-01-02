// The exponential integral E1(x) for the GPU, for x > 0: its series for x <= 1 and
// its continued fraction above that
#pragma once
#include <math.h>
static double gsl_sf_expint_E1(double x){
  if ( x <= 1. ) {
    double term= -1., sum= 0.;
    for (int k=1; k < 30; k++){
      term*= -x / k;
      sum+= term / k;
      if ( fabs(term) < 1e-17 * fabs(sum) ) break;
    }
    return sum - 0.57721566490153286061 - log(x);
  }
  double b= x + 1., d= 1. / b, c= 1e300, out= d;
  for (int k=1; k < 1000; k++){
    b+= 2.;
    d= 1. / (b - (double) k * k * d);
    c= b - (double) k * k / c;
    out*= c * d;
    if ( fabs(c * d - 1.) < 2.3e-16 ) break;
  }
  return out * exp(-x);
}
// Declared for galpy_potentials.h; not supported yet
double gsl_sf_Ci(double x);
