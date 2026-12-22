/*
  C code for the triaxial Staeckel approximation of Sanders & Binney (2015);
  follows actionAngleStaeckelTriaxial.py, which has the notation
*/
#ifdef _WIN32
#include <Python.h>
#endif
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_roots.h>
#include <gsl/gsl_integration.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#define CHUNKSIZE 10
#include <galpy_potentials.h>
#include <integrateFullOrbit.h>
#include <actionAngle.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
//Constants with the same values as in actionAngleStaeckelTriaxial.py
#define NSCAN 24
#define USTEP 0.1
#define NUSTEP 250
#define SMALL 1.e-4
#define HCURV 3.e-3
#define MINCOS 1.e-3
#define MAXITER 100
//Columns of the input: coordinates (u,p,q), their momenta, signs of (x,y,z),
//delta1^2, delta2^2, v^2, v^T L v; and of the output: actions, frequencies,
//angles, class, smallest and largest (u,p,q)
#define NCOLIN 13
#define NCOLOUT 16
//Macros to export functions in DLL on different OS
#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#elif defined(__GNUC__)
#define EXPORT __attribute__((visibility("default")))
#else
// Just do nothing?
#define EXPORT
#endif
/*
  Structure for the function G(tau) along coordinate k of a phase-space point
*/
struct triaxialArg{
  int k;
  double Dx, Dy, d1;
  double E;
  double tau0, m, ref; // tau of the point, references of the other two
  double a, F0, G0;
  bool mirror; // y = pi/2 - q rather than y = q
  int npot;
  struct potentialArg * pots;
};
/*
  Function Declarations
*/
EXPORT void actionAngleStaeckelTriaxial_eval(int,double *,int,int *,double *,
					     tfuncs_type_arr,int,int,double *,
					     int *);
//Whether the potentials, also those inside of wrappers, have their value in C
static bool hasPotentialEval(int npot,struct potentialArg * pots){
  int ii;
  for (ii=0; ii < npot; ii++)
    if ( (pots+ii)->potentialEval == NULL
	 || ( (pots+ii)->wrappedPotentialArg
	      && !hasPotentialEval((pots+ii)->nwrapped,
				   (pots+ii)->wrappedPotentialArg) ) )
      return false;
  return true;
}
static inline double root0(double x){
  return x > 0. ? sqrt(x) : 0.;
}
//The potential at ellipsoidal coordinates
static double potEllipsoidal(double lam,double mu,double nu,
			     struct triaxialArg * p){
  int ii;
  double out= 0.;
  double x= root0((lam-p->Dx) * (p->Dx-mu) * (p->Dx-nu) / (p->d1 * p->Dx));
  double y= root0((lam-p->Dy) * (mu-p->Dy) * (p->Dy-nu) / (p->d1 * p->Dy));
  double z= root0(lam * mu * nu / (p->Dx * p->Dy));
  double R= sqrt(x*x+y*y);
  double phi= atan2(y,x);
  for (ii=0; ii < p->npot; ii++)
    out+= (p->pots+ii)->potentialEval(R,z,phi,0.,p->pots+ii);
  return out;
}
static double potProfile(double t,struct triaxialArg * p){
  if ( p->k == 0 ) return potEllipsoidal(t,p->m,p->ref,p);
  if ( p->k == 1 ) return potEllipsoidal(p->m,t,p->ref,p);
  return potEllipsoidal(p->m,p->ref,t,p);
}
static inline double tauOf(double q,struct triaxialArg * p){
  double s= p->k == 0 ? sinh(q) : sin(q);
  if ( p->k == 0 ) return p->Dx + p->d1 * s * s;
  if ( p->k == 1 ) return p->Dy + p->d1 * s * s;
  return p->Dy * s * s;
}
//Factor between 2G and the squared momentum
static inline double weight(double tau,struct triaxialArg * p){
  if ( p->k == 0 ) return 1. / tau;
  if ( p->k == 1 ) return -1. / tau;
  return 1. / (p->Dx - tau);
}
//The squared momentum as a function of y = q or pi/2 - q
static double momentum2(double y,void * params){
  struct triaxialArg * p= (struct triaxialArg *) params;
  double t= tauOf(p->mirror ? 0.5 * M_PI - y : y,p);
  double G= p->E * (t * t - p->tau0 * p->tau0) - p->a * (t - p->tau0)
    - ((t - p->m) * (t - p->ref) * potProfile(t,p) - p->F0) + p->G0;
  return 2. * G * weight(t,p);
}
//The first zero of the squared momentum between x0 and end, or end
static double turningPoint(double x0,double end,struct triaxialArg * p,
			   gsl_root_fsolver * s,bool * reached){
  int ii;
  double x, inside= x0;
  gsl_function F;
  F.function= &momentum2;
  F.params= p;
  *reached= false;
  for (ii=1; ii <= NSCAN; ii++) {
    x= ii == NSCAN ? end : x0 + (end - x0) * ii / NSCAN;
    if ( momentum2(x,p) < 0. ) break;
    inside= x;
  }
  if ( ii > NSCAN ) {
    *reached= true;
    return end;
  }
  // rounding can put the point itself just outside of its range
  if ( momentum2(inside,p) <= 0. ) return inside;
  gsl_root_fsolver_set(s,&F,inside < x ? inside : x,inside < x ? x : inside);
  for (ii=0; ii < MAXITER; ii++) {
    if ( gsl_root_fsolver_iterate(s) != GSL_SUCCESS ) break;
    if ( gsl_root_test_interval(gsl_root_fsolver_x_lower(s),
				gsl_root_fsolver_x_upper(s),
				1.e-15,4.e-16) != GSL_CONTINUE ) break;
  }
  return gsl_root_fsolver_root(s);
}
//y = center + ampl sin(psi), or psi for a rotation
struct motion{
  double center, ampl, omega;
  bool rot, tiny;
};
static double actionIntegral(double psi1,double psi2,struct motion * o,
			     struct triaxialArg * p,int order,
			     double * glx,double * glw){
  int ii;
  double psi, y, dy, out= 0.;
  double half= 0.5 * (psi2 - psi1);
  for (ii=0; ii < order; ii++) {
    psi= psi1 + half * (1. + *(glx+ii));
    y= o->rot ? psi : o->center + o->ampl * sin(psi);
    dy= o->rot ? 1. : o->ampl * fabs(cos(psi));
    out+= *(glw+ii) * root0(momentum2(y,p)) * dy;
  }
  return half * out;
}
//Derivatives with respect to E and the two other integrals
static void derivIntegrals(double psi1,double psi2,struct motion * o,
			   struct triaxialArg * p,int order,
			   double * glx,double * glw,double * out){
  int ii;
  double psi, y, sn, cs, dt, tau;
  double half= 0.5 * (psi2 - psi1);
  *out= *(out+1)= *(out+2)= 0.;
  for (ii=0; ii < order; ii++) {
    psi= psi1 + half * (1. + *(glx+ii));
    // smooth, but 0/0 at the turning points: evaluate slightly away from them
    cs= fabs(cos(psi));
    sn= sin(psi);
    if ( cs < MINCOS ) {
      cs= MINCOS;
      sn= copysign(sqrt(1. - cs * cs),sn);
    }
    y= o->rot ? psi : o->center + o->ampl * sn;
    tau= tauOf(p->mirror ? 0.5 * M_PI - y : y,p);
    dt= o->tiny ? 1. / o->omega
      : (o->rot ? 1. : o->ampl * cs) / root0(momentum2(y,p));
    dt*= half * *(glw+ii) * weight(tau,p);
    *out+= dt * (tau - p->Dx) * (tau - p->Dy);
    *(out+1)+= dt * (tau - p->Dy);
    *(out+2)+= dt;
  }
}
//Everything for a single point; mode: 0 = class and limits, 1 = actions, 2 = also
//frequencies, 3 = also angles. Returns 1 for an unbound orbit
static int evalPoint(double * in,double * out,int npot,
		     struct potentialArg * pots,int mode,int order,
		     double * glx,double * glw,gsl_root_fsolver * s){
  int ii, jj, k;
  double coords[3], qmin[3], qmax[3], M[3][3], W[3]= {0.,0.,0.};
  bool at_min[3], at_max[3];
  double * mom= in+3;
  double * signs= in+6;
  double d1= *(in+9), Dy= *(in+10), v2= *(in+11), vLv= *(in+12);
  double Dx= d1 + Dy;
  struct triaxialArg par[3];
  for (k=0; k < 3; k++) {
    coords[k]= *(in+k);
    par[k].k= k;
    par[k].d1= d1;
    par[k].Dy= Dy;
    par[k].Dx= Dx;
    par[k].mirror= false;
    par[k].npot= npot;
    par[k].pots= pots;
  }
  double lam= tauOf(coords[0],par);
  double mu= tauOf(coords[1],par+1);
  double nu= tauOf(coords[2],par+2);
  double E= 0.5 * v2 + potEllipsoidal(lam,mu,nu,par);
  double tau0[3]= {lam,mu,nu}, ms[3]= {mu,lam,lam}, ns[3]= {nu,nu,mu};
  for (k=0; k < 3; k++) {
    struct triaxialArg * p= par+k;
    p->E= E;
    p->tau0= tau0[k];
    p->m= ms[k];
    p->ref= k < 2 ? 0. : mu;
    p->G0= 0.5 * mom[k] * mom[k] / weight(tau0[k],p);
    double Phi0= potProfile(p->tau0,p);
    p->a= E * (p->tau0 + p->m) - (p->tau0 - p->ref) * Phi0
      - 0.5 * (vLv - ns[k] * v2);
    p->F0= (p->tau0 - p->m) * (p->tau0 - p->ref) * Phi0;
    double qend= 0.5 * M_PI;
    qmin[k]= turningPoint(coords[k],0.,p,s,at_min+k);
    if ( k == 0 ) {
      qend= coords[0] + USTEP;
      for (ii=0; ii < NUSTEP && momentum2(qend,p) >= 0.; ii++) qend+= USTEP;
      if ( ii == NUSTEP ) return 1;
    }
    qmax[k]= turningPoint(coords[k],qend,p,s,at_max+k);
    if ( k == 0 ) at_max[0]= false;
  }
  *(out+9)= at_min[0] + 2 * at_max[2];
  for (k=0; k < 3; k++) {
    *(out+10+k)= qmin[k];
    *(out+13+k)= qmax[k];
  }
  if ( mode == 0 ) return 0;
  for (k=0; k < 3; k++) {
    struct triaxialArg * p= par+k;
    struct motion o;
    bool plane= at_min[k] || at_max[k];
    o.rot= at_min[k] && at_max[k];
    p->mirror= at_max[k] && !at_min[k];
    o.center= plane ? 0. : 0.5 * (qmin[k] + qmax[k]);
    o.ampl= (plane ? 1. : 0.5) * (qmax[k] - qmin[k]);
    double start= plane ? 0. : - 0.5 * M_PI;
    double period= plane ? 0.5 * M_PI : M_PI;
    // sign of the rotation of tubes
    double sense= k == 0 ? 1. : signs[k-1] * signs[k] * mom[k];
    double sign= o.rot && sense < 0. ? -1. : 1.;
    *(out+k)= sign / period * actionIntegral(start,start+period,&o,p,order,
					     glx,glw);
    if ( mode == 1 ) continue;
    // Small oscillations are harmonic
    o.tiny= o.ampl < SMALL;
    o.omega= 1.;
    if ( o.tiny )
      o.omega= root0(-0.5 * (16. * (momentum2(o.center+HCURV,p)
				    + momentum2(o.center-HCURV,p))
			     - momentum2(o.center+2.*HCURV,p)
			     - momentum2(o.center-2.*HCURV,p)
			     - 30. * momentum2(o.center,p))
		     / (12. * HCURV * HCURV));
    double full[3], part[3];
    derivIntegrals(start,start+period,&o,p,order,glx,glw,full);
    for (jj=0; jj < 3; jj++) M[k][jj]= sign / period * full[jj];
    if ( mode == 2 ) continue;
    // y, its momentum, and the phase at the point, not just in the octant
    double y= p->mirror ? 0.5 * M_PI - coords[k] : coords[k];
    double py= p->mirror ? -mom[k] : mom[k];
    double psi;
    if ( o.rot )
      psi= sign * atan2(signs[k] * sin(y),signs[k-1] * cos(y));
    else {
      if ( plane ) {
	double refl= p->mirror ? signs[0] : signs[k];
	y*= refl;
	py*= refl;
      }
      if ( o.tiny )
	psi= atan2(o.omega * (y - o.center),py);
      else {
	psi= asin(fmax(-1.,fmin(1.,(y - o.center) / o.ampl)));
	if ( py < 0. ) psi= M_PI - psi;
      }
    }
    double nper= floor((psi - start) / period);
    derivIntegrals(start+nper*period,psi,&o,p,order,glx,glw,part);
    for (jj=0; jj < 3; jj++) W[jj]+= nper * full[jj] + part[jj];
  }
  if ( mode == 1 ) return 0;
  // Omega_j = (M^-1)_{0j}, theta_j = W_i (M^-1)_{ij}
  double det= 0.;
  double inv[3][3];
  for (ii=0; ii < 3; ii++)
    for (jj=0; jj < 3; jj++)
      inv[jj][ii]= M[(ii+1)%3][(jj+1)%3] * M[(ii+2)%3][(jj+2)%3]
	- M[(ii+1)%3][(jj+2)%3] * M[(ii+2)%3][(jj+1)%3];
  for (jj=0; jj < 3; jj++) det+= M[0][jj] * inv[jj][0];
  for (jj=0; jj < 3; jj++) {
    *(out+3+jj)= inv[0][jj] / det;
    if ( mode == 3 ) {
      double angle= (W[0] * inv[0][jj] + W[1] * inv[1][jj]
		     + W[2] * inv[2][jj]) / det;
      *(out+6+jj)= angle - 2. * M_PI * floor(0.5 * angle / M_PI);
    }
  }
  return 0;
}
/*
NAME:
   actionAngleStaeckelTriaxial_eval
PURPOSE:
   evaluate the orbit class, actions, frequencies, and angles
INPUT:
   ndata - number of phase-space points
   in - [ndata,NCOLIN] array, see above
   npot, pot_type, pot_args, pot_tfuncs - the potential
   mode - 0 = class and limits, 1 = actions, 2 = also frequencies, 3 = also angles
   order - order of the Gauss-Legendre integration
OUTPUT:
   out - [ndata,NCOLOUT] array, see above
   err - number of unbound orbits, or -1 when a potential has no C
         implementation of its value
*/
void actionAngleStaeckelTriaxial_eval(int ndata,
				      double * in,
				      int npot,
				      int * pot_type,
				      double * pot_args,
				      tfuncs_type_arr pot_tfuncs,
				      int mode,
				      int order,
				      double * out,
				      int * err){
  int ii, tid, nunbound= 0;
#ifdef _OPENMP
  int nthreads= ndata < omp_get_max_threads() ? ndata : omp_get_max_threads();
#else
  int nthreads= 1;
#endif
  // one copy of the potentials for each thread, because they can have caches
  struct potentialArg * pots= (struct potentialArg *)			\
    calloc ( nthreads * npot , sizeof (struct potentialArg) );
  gsl_root_fsolver ** solvers= (gsl_root_fsolver **)	\
    malloc ( nthreads * sizeof (gsl_root_fsolver *) );
  for (tid=0; tid < nthreads; tid++) {
    int * t_type= pot_type;
    double * t_args= pot_args;
    tfuncs_type_arr t_tfuncs= pot_tfuncs;
    parse_leapFuncArgs_Full(npot,pots+tid*npot,&t_type,&t_args,&t_tfuncs);
    *(solvers+tid)= gsl_root_fsolver_alloc(gsl_root_fsolver_brent);
  }
  double * glx= (double *) malloc ( order * sizeof(double) );
  double * glw= (double *) malloc ( order * sizeof(double) );
  gsl_integration_glfixed_table * T= gsl_integration_glfixed_table_alloc(order);
  for (ii=0; ii < order; ii++)
    gsl_integration_glfixed_point(-1.,1.,ii,glx+ii,glw+ii,T);
  gsl_integration_glfixed_table_free(T);
  gsl_error_handler_t * old= gsl_set_error_handler_off();
  *err= hasPotentialEval(npot,pots) ? 0 : -1;
  if ( *err == 0 ) {
    UNUSED int chunk= CHUNKSIZE;
#pragma omp parallel for num_threads(nthreads) schedule(dynamic,chunk) private(ii) reduction(+:nunbound)
    for (ii=0; ii < ndata; ii++) {
#ifdef _OPENMP
      int t= omp_get_thread_num();
#else
      int t= 0;
#endif
      nunbound+= evalPoint(in+ii*NCOLIN,out+ii*NCOLOUT,npot,pots+t*npot,mode,order,
			   glx,glw,*(solvers+t));
    }
    *err= nunbound;
  }
  gsl_set_error_handler(old);
  for (tid=0; tid < nthreads; tid++)
    gsl_root_fsolver_free(*(solvers+tid));
  free(solvers);
  free_potentialArgs(nthreads*npot,pots);
  free(pots);
  free(glx);
  free(glw);
}
