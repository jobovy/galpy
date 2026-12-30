// CylSplinePotential: quintic splines in (asinh(R/Rs),asinh(|z|/zs)) for each
// azimuthal harmonic, with a sum of multipoles outside of the grid. Follows
// CylSplinePotential.py, which sets up the coefficients
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <galpy_potentials.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#define CSP_NB 6 // non-zero basis functions of a quintic spline
#define CSP_NL 5 // multipoles per harmonic outside of the grid
#define CSP_NTERMS (2 * CSP_NL + 1)
#define CSP_NSTACK 256 // work space that does not need malloc

// Forces and second derivatives at the last point of a thread
struct cylspline_last {
  double R, Z, phi;
  double D[9];
  int order; // highest order of the derivatives that are kept; 0: none
  char pad[24]; // threads do not write to the same cache line
};
struct cylspline_data {
  int M, ncu, ncv, zsym;
  double amp, Rmax, zmax, Rs, zs, du, dv, slope;
  double *coeffs;  // [part][iu][iv][m][cos/sin]
  double *outside; // [m][term][cos/sin]
  int nthreads;    // threads can share this struct
  struct cylspline_last *last; // [thread]
};
// Phi, its derivatives (R,z), and its second derivatives (RR,zz,Rz)
#define CSP_NDERIV 6
static const int nderiv_order[3]= {1,3,6};
// Derivatives in cylspline_last.D
enum {CSP_R, CSP_Z, CSP_PHI, CSP_RR, CSP_ZZ, CSP_RZ, CSP_PP, CSP_RP, CSP_ZP};

static void freeCylSplineData(void *data){
  struct cylspline_data *d= (struct cylspline_data *) data;
  free(d->coeffs);
  free(d->outside);
  free(d->last);
  free(d);
}
void initCylSplinePotentialArgs(struct potentialArg * potentialArgs,
				double ** pot_args){
  struct cylspline_data *d= (struct cylspline_data *)
    malloc ( sizeof (struct cylspline_data) );
  double *args= *pot_args;
  size_t n;
  d->amp= *args++;
  d->M= (int) *args++;
  d->ncu= (int) *args++;
  d->ncv= (int) *args++;
  d->zsym= (int) *args++;
  d->Rmax= *args++;
  d->zmax= *args++;
  d->Rs= *args++;
  d->zs= *args++;
  d->du= *args++;
  d->dv= *args++;
  d->slope= *args++;
  n= (size_t) ( d->zsym ? 1 : 2 ) * d->ncu * d->ncv * d->M * 2;
  d->coeffs= (double *) malloc ( n * sizeof(double) );
  memcpy(d->coeffs,args,n * sizeof(double));
  args+= n;
  n= (size_t) d->M * CSP_NTERMS * 2;
  d->outside= (double *) malloc ( n * sizeof(double) );
  memcpy(d->outside,args,n * sizeof(double));
  args+= n;
  d->nthreads= 1;
#ifdef _OPENMP
  d->nthreads= omp_get_max_threads();
#endif
  d->last= (struct cylspline_last *)
    calloc ( d->nthreads , sizeof(struct cylspline_last) );
  *pot_args= args;
  potentialArgs->pot_data= d;
  potentialArgs->free_pot_data= freeCylSplineData;
}
// The non-zero basis functions of a uniform quintic spline and their first two
// derivatives with respect to x, at the fraction x of an interval
static inline void quintic_basis(double x,double B[3][CSP_NB]){
  int ii, k;
  double b[CSP_NB]= {1.,0.,0.,0.,0.,0.};
  double d3[4]= {0.,0.,0.,0.};
  for (k=1; k < CSP_NB; k++) {
    if ( k == 4 )
      for (ii=0; ii < 4; ii++) d3[ii]= b[ii];
    if ( k == 5 ) {
      B[1][0]= -b[0];
      for (ii=1; ii < 5; ii++) B[1][ii]= b[ii-1] - b[ii];
      B[1][5]= b[4];
    }
    b[k]= x * b[k-1] / k;
    for (ii=k-1; ii > 0; ii--)
      b[ii]= ( ( x + k - ii ) * b[ii-1] + ( ii + 1 - x ) * b[ii] ) / k;
    b[0]*= ( 1. - x ) / k;
  }
  for (ii=0; ii < CSP_NB; ii++) B[0][ii]= b[ii];
  B[2][0]= d3[0];
  B[2][1]= d3[1] - 2. * d3[0];
  B[2][2]= d3[2] - 2. * d3[1] + d3[0];
  B[2][3]= d3[3] - 2. * d3[2] + d3[1];
  B[2][4]= -2. * d3[3] + d3[2];
  B[2][5]= d3[3];
}
// Add sgn times a spline, and its derivatives with respect to (u,v) up to
// order, to the harmonics g[derivative][m][cos/sin]
static void add_spline(const struct cylspline_data *d,const double *coeffs,
		       int iu,int iv,double basu[3][CSP_NB],double basv[3][CSP_NB],
		       int order,const double *sgn,double *g){
  int ii, jj, kk, m, n= 2 * d->M;
  int nm= d->M == 1 ? 1 : n; // (no sine for m=0)
  for (ii=0; ii < CSP_NB; ii++) {
    const double *row= coeffs + ( (size_t) ( iu + ii ) * d->ncv + iv ) * n;
    for (m=0; m < nm; m++) {
      const double *c= row + m;
      double *gm= g + m;
      // The sums over the splines in v, for each derivative in v
      double sv[3]= {0.,0.,0.};
      for (kk=0; kk <= order; kk++) {
	for (jj=0; jj < CSP_NB; jj++) sv[kk]+= basv[kk][jj] * c[jj*n];
	sv[kk]*= sgn[kk%2];
      }
      gm[0]+= basu[0][ii] * sv[0];
      if ( order == 0 ) continue;
      gm[n]+= basu[1][ii] * sv[0];
      gm[2*n]+= basu[0][ii] * sv[1];
      if ( order == 1 ) continue;
      gm[3*n]+= basu[2][ii] * sv[0];
      gm[4*n]+= basu[0][ii] * sv[2];
      gm[5*n]+= basu[1][ii] * sv[1];
    }
  }
}
static void harmonics_inside(const struct cylspline_data *d,double R,double Z,
			     int order,double *g){
  int iu, iv, m, kk, n= 2 * d->M;
  double basu[3][CSP_NB], basv[3][CSP_NB];
  double absz= fabs(Z);
  double sgn[2]= {1., Z < 0. ? -1. : 1.};
  double hR= sqrt( R * R + d->Rs * d->Rs );
  double hz= sqrt( Z * Z + d->zs * d->zs );
  double u= asinh( R / d->Rs ) / d->du;
  double v= asinh( absz / d->zs ) / d->dv;
  iu= (int) u;
  iv= (int) v;
  if ( iu > d->ncu - CSP_NB ) iu= d->ncu - CSP_NB;
  if ( iv > d->ncv - CSP_NB ) iv= d->ncv - CSP_NB;
  quintic_basis(u-iu,basu);
  quintic_basis(v-iv,basv);
  memset(g,0,nderiv_order[order] * n * sizeof(double));
  add_spline(d,d->coeffs,iu,iv,basu,basv,order,sgn,g);
  if ( !d->zsym ) { // odd in z
    double odd[2]= {sgn[1],1.};
    add_spline(d,d->coeffs+(size_t) d->ncu * d->ncv * n,iu,iv,basu,basv,order,odd,g);
  }
  // From g(u,v) to tanh(u)^p g as a function of (R,z)
  double th= R / hR;
  double sech2= 1. - th * th;
  double ur= 1. / hR, vz= 1. / hz;
  double urr= -R * ur * ur * ur, vzz= -Z * vz * vz * vz;
  ur/= d->du;
  urr/= d->du;
  vz/= d->dv;
  vzz/= d->dv;
  double uu= 1. / hR; // du/dR
  for (m=0; m < d->M; m++) {
    int p= m == 0 ? 0 : 2 - m % 2;
    double f= p == 0 ? 1. : p == 1 ? th : th * th;
    double df= p == 0 ? 0. : p == 1 ? sech2 : 2. * th * sech2;
    double d2f= ( p == 2 ? 2. * sech2 * sech2 : 0. ) - 2. * p * f * sech2;
    // with respect to R
    double fR= df * uu;
    double fRR= d2f * uu * uu - df * R * uu * uu * uu;
    for (kk=2*m; kk < 2*m+2; kk++) {
      double g0= g[kk];
      g[kk]= f * g0;
      if ( order == 0 ) continue;
      double gu= g[kk+n], gv= g[kk+2*n];
      g[kk+n]= fR * g0 + f * gu * ur;
      g[kk+2*n]= f * gv * vz;
      if ( order == 1 ) continue;
      double guu= g[kk+3*n], gvv= g[kk+4*n], guv= g[kk+5*n];
      g[kk+3*n]= fRR * g0 + 2. * fR * gu * ur
	+ f * ( guu * ur * ur + gu * urr );
      // (gv has the sign of z, and vzz that of -z)
      g[kk+4*n]= f * ( gvv * vz * vz + gv * vzz );
      g[kk+5*n]= ( fR * gv + f * guv * ur ) * vz;
    }
  }
}
static void harmonics_outside(const struct cylspline_data *d,double R,double Z,
			      int order,double *g){
  int m, ii, kk, n= 2 * d->M;
  double r2= R * R + Z * Z;
  double r= sqrt(r2);
  double x= Z / r;
  // not exactly on the axis, where derivatives of P_l^m diverge
  if ( x > 1. - 1e-14 ) x= 1. - 1e-14;
  if ( x < -1. + 1e-14 ) x= -1. + 1e-14;
  double s2= 1. - x * x;
  double s= sqrt(s2);
  double q= sqrt( d->Rmax * d->Rmax + d->zmax * d->zmax ) / r;
  double fpow= pow(q,d->slope-2.);
  double qm= q; // q^(m+1)
  double Pmm= 1.;
  int step= d->zsym ? 2 : 1;
  for (m=0; m < d->M; m++) {
    const double *c= d->outside + 2 * CSP_NTERMS * m;
    double S[6][2]; // derivatives in (r,theta): 0,r,t,rr,tt,rt
    double Pprev= 0., P= Pmm, ql= qm;
    int l= m;
    for (kk=0; kk < 6; kk++) S[kk][0]= S[kk][1]= 0.;
    for (ii=0; ii < CSP_NL; ii++) {
      double dP= ( l * x * P - ( l + m ) * Pprev ) / s; // d/dtheta
      double d2P= -x / s * dP - ( l * ( l + 1. ) - m * m / s2 ) * P;
      double pows[2]= {-l-1.,2.-d->slope};
      double fs[2]= {ql,fpow};
      int jj, cs;
      for (jj=0; jj < 2; jj++) {
	double f= fs[jj], p= pows[jj];
	double dfdr= p * f / r;
	double d2fdr2= ( p - 1. ) * dfdr / r;
	for (cs=0; cs < 2; cs++) {
	  double a= c[2*(jj*CSP_NL+ii)+cs];
	  S[0][cs]+= a * f * P;
	  S[1][cs]+= a * dfdr * P;
	  S[2][cs]+= a * f * dP;
	  S[3][cs]+= a * d2fdr2 * P;
	  S[4][cs]+= a * f * d2P;
	  S[5][cs]+= a * dfdr * dP;
	}
      }
      for (jj=0; jj < step; jj++) {
	double Pnext= ( ( 2. * l + 1. ) * x * P - ( l + m ) * Pprev )
	  / ( l - m + 1. );
	Pprev= P;
	P= Pnext;
	ql*= q;
	l++;
      }
    }
    for (kk=0; kk < 2; kk++) {
      double *h= g + 2 * m + kk;
      h[0]= S[0][kk] + ( m == 0 ? c[2*(CSP_NTERMS-1)+kk] : 0. );
      if ( order == 0 ) continue;
      h[n]= S[1][kk] * R / r + S[2][kk] * Z / r2;
      h[2*n]= S[1][kk] * Z / r - S[2][kk] * R / r2;
      if ( order == 1 ) continue;
      double r3= r * r2, r4= r2 * r2;
      h[3*n]= S[3][kk] * R * R / r2 + S[1][kk] * Z * Z / r3
	+ 2. * S[5][kk] * R * Z / r3 + S[4][kk] * Z * Z / r4
	- 2. * S[2][kk] * R * Z / r4;
      h[4*n]= S[3][kk] * Z * Z / r2 + S[1][kk] * R * R / r3
	- 2. * S[5][kk] * R * Z / r3 + S[4][kk] * R * R / r4
	+ 2. * S[2][kk] * R * Z / r4;
      h[5*n]= ( S[3][kk] - S[1][kk] / r ) * R * Z / r2
	+ S[5][kk] * ( Z * Z - R * R ) / r3
	+ ( S[2][kk] * ( R * R - Z * Z ) - S[4][kk] * R * Z ) / r4;
    }
    qm*= q;
    Pmm*= ( 2. * m + 1. ) * s;
  }
}
static inline void harmonics(const struct cylspline_data *d,double R,double Z,
			     int order,double *g){
  if ( R <= d->Rmax && fabs(Z) <= d->zmax )
    harmonics_inside(d,R,Z,order,g);
  else
    harmonics_outside(d,R,Z,order,g);
}
// The forces (order=1), or also the second derivatives (order=2), of Phi, kept
// for the next one at the same point
static struct cylspline_last cylspline_derivs(double R,double Z,double phi,int order,
					      struct potentialArg * potentialArgs){
  struct cylspline_data *d= (struct cylspline_data *) potentialArgs->pot_data;
  struct cylspline_last out;
  double *D= out.D;
  int m, ii, n= 2 * d->M, tid= 0;
#ifdef _OPENMP
  tid= omp_get_thread_num();
#endif
  if ( tid < d->nthreads ) {
    const struct cylspline_last *last= d->last + tid;
    if ( last->order >= order && last->R == R && last->Z == Z && last->phi == phi )
      return *last;
  }
  double stack[CSP_NSTACK];
  double *work= CSP_NDERIV * n <= CSP_NSTACK ? stack :
    (double *) malloc ( CSP_NDERIV * n * sizeof(double) );
  harmonics(d,R,Z,order,work);
  for (ii=0; ii < 9; ii++) D[ii]= 0.;
  double c1= cos(phi), s1= sin(phi), c= 1., s= 0.;
  for (m=0; m < d->M; m++) {
    const double *h= work + 2 * m;
    double a[CSP_NDERIV], b[CSP_NDERIV]; // and its d/d(m phi)
    for (ii=0; ii < nderiv_order[order]; ii++) {
      a[ii]= h[ii*n] * c + h[ii*n+1] * s;
      b[ii]= m * ( h[ii*n+1] * c - h[ii*n] * s );
    }
    D[CSP_R]+= a[1];
    D[CSP_Z]+= a[2];
    D[CSP_PHI]+= b[0];
    if ( order > 1 ) {
      D[CSP_RR]+= a[3];
      D[CSP_ZZ]+= a[4];
      D[CSP_RZ]+= a[5];
      D[CSP_PP]-= m * m * a[0];
      D[CSP_RP]+= b[1];
      D[CSP_ZP]+= b[2];
    }
    double cnew= c * c1 - s * s1;
    s= s * c1 + c * s1;
    c= cnew;
  }
  for (ii=0; ii < 9; ii++) D[ii]*= d->amp;
  if ( work != stack ) free(work);
  out.order= order;
  out.R= R;
  out.Z= Z;
  out.phi= phi;
  if ( tid < d->nthreads ) d->last[tid]= out;
  return out;
}
double CylSplinePotentialEval(double R,double Z,double phi,double t,
			      struct potentialArg * potentialArgs){
  struct cylspline_data *d= (struct cylspline_data *) potentialArgs->pot_data;
  double stack[CSP_NSTACK];
  double *g= 2 * d->M <= CSP_NSTACK ? stack :
    (double *) malloc ( 2 * d->M * sizeof(double) );
  double out= 0.;
  int m;
  harmonics(d,R,Z,0,g);
  for (m=0; m < d->M; m++)
    out+= m == 0 ? g[0] : g[2*m] * cos(m*phi) + g[2*m+1] * sin(m*phi);
  if ( g != stack ) free(g);
  return d->amp * out;
}
double CylSplinePotentialRforce(double R,double Z,double phi,double t,
				struct potentialArg * potentialArgs){
  return -cylspline_derivs(R,Z,phi,1,potentialArgs).D[CSP_R];
}
double CylSplinePotentialzforce(double R,double Z,double phi,double t,
				struct potentialArg * potentialArgs){
  return -cylspline_derivs(R,Z,phi,1,potentialArgs).D[CSP_Z];
}
double CylSplinePotentialphitorque(double R,double Z,double phi,double t,
				   struct potentialArg * potentialArgs){
  return -cylspline_derivs(R,Z,phi,1,potentialArgs).D[CSP_PHI];
}
double CylSplinePotentialR2deriv(double R,double Z,double phi,double t,
				 struct potentialArg * potentialArgs){
  return cylspline_derivs(R,Z,phi,2,potentialArgs).D[CSP_RR];
}
double CylSplinePotentialz2deriv(double R,double Z,double phi,double t,
				 struct potentialArg * potentialArgs){
  return cylspline_derivs(R,Z,phi,2,potentialArgs).D[CSP_ZZ];
}
double CylSplinePotentialRzderiv(double R,double Z,double phi,double t,
				 struct potentialArg * potentialArgs){
  return cylspline_derivs(R,Z,phi,2,potentialArgs).D[CSP_RZ];
}
double CylSplinePotentialphi2deriv(double R,double Z,double phi,double t,
				   struct potentialArg * potentialArgs){
  return cylspline_derivs(R,Z,phi,2,potentialArgs).D[CSP_PP];
}
double CylSplinePotentialRphideriv(double R,double Z,double phi,double t,
				   struct potentialArg * potentialArgs){
  return cylspline_derivs(R,Z,phi,2,potentialArgs).D[CSP_RP];
}
double CylSplinePotentialzphideriv(double R,double Z,double phi,double t,
				   struct potentialArg * potentialArgs){
  return cylspline_derivs(R,Z,phi,2,potentialArgs).D[CSP_ZP];
}
double CylSplinePotentialDens(double R,double Z,double phi,double t,
			      struct potentialArg * potentialArgs){
  struct cylspline_data *d= (struct cylspline_data *) potentialArgs->pot_data;
  struct cylspline_last last= cylspline_derivs(R,Z,phi,2,potentialArgs);
  const double *D= last.D;
  double lap= D[CSP_ZZ];
  if ( R < 1e-4 * d->Rs ) { // see CylSplinePotential._dens
    double *work= (double *) malloc ( 2 * CSP_NDERIV * d->M * sizeof(double) );
    harmonics(d,R,Z,2,work);
    lap+= 2. * d->amp * work[3*2*d->M];
    free(work);
  }
  else
    lap+= D[CSP_RR] + D[CSP_R] / R + D[CSP_PP] / R / R;
  return lap / 4. / M_PI;
}
double CylSplinePotentialPlanarRforce(double R,double phi,double t,
				      struct potentialArg * potentialArgs){
  return CylSplinePotentialRforce(R,0.,phi,t,potentialArgs);
}
double CylSplinePotentialPlanarphitorque(double R,double phi,double t,
					 struct potentialArg * potentialArgs){
  return CylSplinePotentialphitorque(R,0.,phi,t,potentialArgs);
}
double CylSplinePotentialPlanarR2deriv(double R,double phi,double t,
				       struct potentialArg * potentialArgs){
  return CylSplinePotentialR2deriv(R,0.,phi,t,potentialArgs);
}
double CylSplinePotentialPlanarphi2deriv(double R,double phi,double t,
					 struct potentialArg * potentialArgs){
  return CylSplinePotentialphi2deriv(R,0.,phi,t,potentialArgs);
}
double CylSplinePotentialPlanarRphideriv(double R,double phi,double t,
					 struct potentialArg * potentialArgs){
  return CylSplinePotentialRphideriv(R,0.,phi,t,potentialArgs);
}
