// GSL's Gegenbauer polynomials for the GPU, with GSL's recursion
#pragma once
static int gsl_sf_gegenpoly_array(int nmax,double lambda,double x,double * out){
  out[0]= 1.;
  if ( nmax > 0 ) out[1]= 2. * lambda * x;
  for (int n=2; n <= nmax; n++)
    out[n]= ( 2. * (n + lambda - 1.) * x * out[n-1] - (n + 2. * lambda - 2.) * out[n-2] ) / n;
  return 0;
}
