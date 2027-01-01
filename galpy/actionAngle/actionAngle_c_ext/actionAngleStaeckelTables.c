/*
  C code for the interpolated actionAngleStaeckel: evaluates many tensor-product
  B-splines in three variables on the same knots at many points
*/
#ifdef _WIN32
#include <Python.h>
#endif
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#define CHUNKSIZE 64
#define MAXDEGREE 7
#ifdef _MSC_VER
#define restrict __restrict
#endif
//Macros to export functions in DLL on different OS
#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#elif defined(__GNUC__)
#define EXPORT __attribute__((visibility("default")))
#else
// Just do nothing?
#define EXPORT
#endif
//Function declarations
EXPORT void actionAngleStaeckelTables_eval(int,double *,int,int *,double *,int,
					   int,double *,double *);
//The k+1 B-splines of degree k, for n coefficients, that are not zero at x (those of
//the first or last interval outside of the knots); returns the index of the first
static int bsplines(const double * t,int n,int k,double x,double * b){
  int lo= k, hi= n, mid, ii, jj;
  double saved, tmp;
  while ( hi - lo > 1 ) {
    mid= (lo + hi) / 2;
    if ( t[mid] <= x ) lo= mid;
    else hi= mid;
  }
  b[0]= 1.;
  for (jj=1; jj <= k; jj++) {
    saved= 0.;
    for (ii=0; ii < jj; ii++) {
      double right= t[lo+ii+1], left= t[lo+1-jj+ii];
      tmp= b[ii] / (right - left);
      b[ii]= saved + (right - x) * tmp;
      saved= (x - left) * tmp;
    }
    b[jj]= saved;
  }
  return lo - k;
}
/*
  npt points x (three columns), splines of degree k with n coefficients in each
  variable, knots one variable after the other, coefs of shape n[0] x n[1] x n[2] x m,
  of which the first mout are evaluated; out has mout columns
*/
void actionAngleStaeckelTables_eval(int npt,double * x,int k,int * n,double * knots,
				    int m,int mout,double * coefs,double * out){
  int ii;
  const double * t[3]= {knots,knots + n[0] + k + 1,knots + n[0] + n[1] + 2 * (k + 1)};
#pragma omp parallel for schedule(static,CHUNKSIZE)
  for (ii=0; ii < npt; ii++) {
    int a, b, c, l, i[3];
    double w[3][MAXDEGREE+1];
    double * restrict o= out + (size_t) ii * mout;
    for (a=0; a < 3; a++) i[a]= bsplines(t[a],n[a],k,x[3*ii+a],w[a]);
    memset(o,0,mout * sizeof(double));
    for (a=0; a <= k; a++)
      for (b=0; b <= k; b++) {
	const double * restrict block= coefs
	  + (((size_t) (i[0]+a) * n[1] + i[1]+b) * n[2] + i[2]) * m;
	for (c=0; c <= k; c++) {
	  const double * restrict row= block + (size_t) c * m;
	  const double f= w[0][a] * w[1][b] * w[2][c];
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
	  for (l=0; l < mout; l++) o[l]+= f * row[l];
	}
      }
  }
}
