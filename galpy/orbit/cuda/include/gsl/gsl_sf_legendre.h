// The associated Legendre functions P_l^m(x) of GSL 2 for the GPU, without a
// normalization and stored as P[l(l+1)/2+m], and their derivatives with respect to x
#pragma once
#include <math.h>
#define GSL_MAJOR_VERSION 2
#define GSL_SF_LEGENDRE_NONE 0
static int gsl_sf_legendre_Pl_array(int lmax,double x,double * P){
  P[0]= 1.;
  if ( lmax > 0 ) P[1]= x;
  for (int l=2; l <= lmax; l++)
    P[l]= ( (2 * l - 1) * x * P[l-1] - (l - 1) * P[l-2] ) / l;
  return 0;
}
static int gsl_sf_legendre_Pl_deriv_array(int lmax,double x,double * P,double * dP){
  gsl_sf_legendre_Pl_array(lmax,x,P);
  dP[0]= 0.;
  if ( lmax > 0 ) dP[1]= 1.;
  for (int l=2; l <= lmax; l++)
    dP[l]= dP[l-2] + (2 * l - 1) * P[l-1];
  return 0;
}
static int gsl_sf_legendre_array_e(int norm,int lmax,double x,double csphase,double * P){
  double s= sqrt((1. - x) * (1. + x)), Pmm= 1.;
  for (int m=0; m <= lmax; m++) {
    if ( m > 0 ) Pmm*= csphase * (2 * m - 1) * s;
    double P2= 0., P1= Pmm;
    P[m*(m+1)/2+m]= Pmm;
    for (int l=m+1; l <= lmax; l++) {
      double Pl= ( (2 * l - 1) * x * P1 - (l + m - 1) * P2 ) / (l - m);
      P[l*(l+1)/2+m]= Pl;
      P2= P1;
      P1= Pl;
    }
  }
  return 0;
}
static int gsl_sf_legendre_deriv_array_e(int norm,int lmax,double x,double csphase,
                                         double * P,double * dP){
  double s2= (1. - x) * (1. + x);
  gsl_sf_legendre_array_e(norm,lmax,x,csphase,P);
  for (int l=0; l <= lmax; l++)
    for (int m=0; m <= l; m++)
      dP[l*(l+1)/2+m]= ( (l < m + 1 ? 0. : (l + m) * P[l*(l-1)/2+m])
                         - l * x * P[l*(l+1)/2+m] ) / s2;
  return 0;
}
