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
#include <float.h>
#include <gsl/gsl_errno.h>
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
#define SCANSTEP (0.5 * M_PI / NSCAN)
#define NUSTEP 400
static const double SMALL_AMPL[3]= {1.e-3,1.e-3,1.e-4};
static const double HCURV[3]= {1.e-2,1.e-2,3.e-3};
#define HARMONIC 1.e-4
#define NCURV 12
#define CURVTOL 1.e-9
#define CURVBEST 1.e-3
#define MINCOS 1.e-3
#define MINCOS_NOISE 0.3
#define MAXORDER 1024
#define NORDERS 4 // the given order and 64, 256, and 1024
#define TAIL 1.e-4
#define MINMOM 1.e-6
#define ROUNDING (64. * DBL_EPSILON)
#define NOISE 1.e-6
#define NOISE_AMPL 0.3
#define MAXITER 100
//Columns of the input: coordinates (u,p,q), their momenta, signs of (x,y,z),
//delta1^2, delta2^2, v^2 / 2, v^T (L-nu) v / 2, and the kinetic part of G(tau) at
//tau = delta1^2+delta2^2, delta2^2, and 0; and of the output: actions,
//frequencies, angles, class, smallest and largest (u,p,q)
#define NCOLIN 16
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
  double coords[3]; // (u,p,q) of the point
  double sn[3], cs[3]; // their sines and cosines (hyperbolic for u)
  double T, lower, upper, G0, Phi0; // see _separate and _G in Python
  bool mirror; // y = pi/2 - q rather than y = q
  int npot;
  struct potentialArg * pots;
};
/*
  Structure for a Gauss-Legendre rule, with the weights for the last two
  Legendre coefficients of the integrand
*/
struct glRule{
  int order;
  double * x, * w, * tail1, * tail2;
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
//The potential at the ellipsoidal coordinates with sines sn and cosines cs
static double potEllipsoidal(double * sn,double * cs,struct triaxialArg * p){
  int ii;
  double out= 0.;
  double lam= p->Dx + p->d1 * sn[0] * sn[0];
  double mu= p->Dy + p->d1 * sn[1] * sn[1];
  // always in the octant x,y,z >= 0, also for a potential without the symmetry
  double x= sqrt(p->d1 * (p->Dx - p->Dy * sn[2] * sn[2]) / p->Dx)
    * fabs(sn[0] * cs[1]);
  double y= sqrt(p->d1) * cs[0] * fabs(sn[1] * cs[2]);
  double z= sqrt(lam * mu / p->Dx) * fabs(sn[2]);
  double R= sqrt(x*x+y*y);
  double phi= atan2(y,x);
  for (ii=0; ii < p->npot; ii++)
    out+= (p->pots+ii)->potentialEval(R,z,phi,0.,p->pots+ii);
  return out;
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
//The squared momentum as a function of y = q or pi/2 - q, and its rounding error
//from the terms that it is the sum of; see _G in Python
static double momentum2AndError(double y,struct triaxialArg * p,double * err){
  int ii, k= p->k;
  double sn[3], cs[3], tau, diff, dm, dn, kin1, kin2, kin3;
  double x= p->mirror ? 0.5 * M_PI - y : y, x0= p->coords[k];
  for (ii=0; ii < 3; ii++) {
    sn[ii]= p->sn[ii];
    cs[ii]= p->cs[ii];
  }
  if ( k == 0 ) {
    sn[0]= sinh(x);
    cs[0]= sqrt(1. + sn[0] * sn[0]);
    diff= p->d1 * sinh(x-x0) * sinh(x+x0);
    tau= p->Dx + p->d1 * sn[0] * sn[0];
  }
  else {
    sn[k]= sin(x);
    cs[k]= cos(x);
    diff= (k == 1 ? p->d1 : p->Dy) * sin(x-x0) * sin(x+x0);
    tau= k == 1 ? p->Dy + p->d1 * sn[1] * sn[1] : p->Dy * sn[2] * sn[2];
  }
  // lambda-mu, lambda-nu, and mu-nu; tau minus the other two
  double nuy= p->Dy * cs[2] * cs[2];
  double lm= p->d1 * (sn[0] * sn[0] + cs[1] * cs[1]);
  double ln= p->d1 * cs[0] * cs[0] + nuy;
  double mn= p->d1 * sn[1] * sn[1] + nuy;
  if ( k == 0 ) { dm= lm; dn= ln; }
  else if ( k == 1 ) { dm= -lm; dn= mn; }
  else { dm= -ln; dn= -mn; }
  // The kinetic part, interpolated between the point and a symmetry plane
  if ( k == 0 && diff >= 0. ) {
    kin1= diff * p->T * dm;
    kin2= diff * p->upper;
    kin3= p->G0;
  }
  else {
    double size= k == 2 ? p->Dy : p->d1;
    double * near= diff >= 0. ? cs : sn, * near0= diff >= 0. ? p->cs : p->sn;
    double sq= near[k] * near[k], sq0= near0[k] * near0[k];
    kin1= diff * p->T * size * (diff >= 0. ? -sq : sq);
    kin2= fabs(diff) / (size * sq0) * (diff >= 0. ? p->upper : p->lower);
    kin3= sq / sq0 * p->G0;
  }
  double Phi= potEllipsoidal(sn,cs,p), w= 2. * weight(tau,p);
  if ( err )
    *err= ROUNDING * fabs(w)
      * ( fabs(kin1) + fabs(kin2) + fabs(kin3)
	  + fabs(dm * dn) * (fabs(Phi) + fabs(p->Phi0)) );
  return w * (kin1 + kin2 + kin3 - dm * dn * (Phi - p->Phi0));
}
static double momentum2(double y,struct triaxialArg * p){
  return momentum2AndError(y,p,NULL);
}
//The zero of the squared momentum between a and b, where it is fa and fb, with
//the method of Chandrupatla (1997)
static double findZero(double a,double fa,double b,double fb,
		       struct triaxialArg * p){
  int ii;
  double c= a, fc= fa, x, fx, t= 0.5;
  for (ii=0; ii < MAXITER; ii++) {
    x= a + t * (b - a);
    fx= momentum2(x,p);
    if ( (fx > 0.) == (fa > 0.) ) {
      c= a;
      fc= fa;
    }
    else {
      c= b;
      fc= fb;
      b= a;
      fb= fa;
    }
    a= x;
    fa= fx;
    // half of the tolerance relative to the size of the interval
    double tol= (1.e-15 + 4.e-16 * fabs(a)) / fabs(b - a);
    if ( fa == 0. || tol > 0.5 ) break;
    // inverse quadratic interpolation where that is safe, otherwise bisection
    double xi= (a - b) / (c - b), phi= (fa - fb) / (fc - fb);
    if ( phi * phi < xi && (1. - phi) * (1. - phi) < 1. - xi )
      t= fa / (fb - fa) * fc / (fb - fc)
	+ (c - a) / (b - a) * fa / (fc - fa) * fb / (fc - fb);
    else
      t= 0.5;
    t= fmin(1. - tol,fmax(tol,t));
  }
  return fabs(fa) < fabs(fb) ? a : b;
}
//The first zero of the squared momentum between x0 and end, or end
static double turningPoint(double x0,double end,struct triaxialArg * p,
			   bool * reached){
  int ii;
  double x, f, inside= x0, finside= momentum2(x0,p);
  int nscan= (int) fmin(NSCAN,ceil(fabs(end - x0) / SCANSTEP));
  *reached= false;
  for (ii=1; ii <= nscan; ii++) {
    x= ii == nscan ? end : x0 + (end - x0) * ii / nscan;
    f= momentum2(x,p);
    if ( f < 0. )
      // rounding can put the point itself just outside of its range
      return finside <= 0. ? inside : findZero(inside,finside,x,f,p);
    inside= x;
    finside= f;
  }
  *reached= true;
  return end;
}
//y = center + ampl sin(psi), or psi for a rotation
struct motion{
  double center, ampl, omega, mincos;
  bool rot, tiny;
};
//saved: the squared momentum at the nodes of the last order, *nsaved of them
static double actionIntegral(double psi1,double psi2,struct motion * o,
			     struct triaxialArg * p,struct glRule * rules,
			     double * saved,int * nsaved){
  int ii, jj;
  double psi, y, f, tail1, tail2, out= 0.;
  double half= 0.5 * (psi2 - psi1);
  // increase the order until the integral is converged
  for (jj=0; jj < NORDERS; jj++) {
    struct glRule * gl= rules+jj;
    if ( jj > 0 && gl->order <= rules->order ) continue;
    out= tail1= tail2= 0.;
    for (ii=0; ii < gl->order; ii++) {
      psi= psi1 + half * (1. + *(gl->x+ii));
      y= o->rot ? psi : o->center + o->ampl * sin(psi);
      *(saved+ii)= momentum2(y,p);
      f= root0(*(saved+ii)) * (o->rot ? 1. : o->ampl * fabs(cos(psi)));
      out+= *(gl->w+ii) * f;
      tail1+= *(gl->tail1+ii) * f;
      tail2+= *(gl->tail2+ii) * f;
    }
    *nsaved= gl->order;
    if ( fabs(tail1) + fabs(tail2) <= TAIL * fabs(out) ) break;
  }
  return half * out;
}
//Derivatives with respect to E and the two other integrals; saved as in
//actionIntegral, for the same phases
static void derivIntegrals(double psi1,double psi2,struct motion * o,
			   struct triaxialArg * p,struct glRule * rules,
			   double * saved,int nsaved,double * out){
  int ii, jj, kk;
  double psi, y, sn, cs, dt, largest;
  double half= 0.5 * (psi2 - psi1);
  double tau[MAXORDER], mom2[MAXORDER];
  for (jj=0; jj < NORDERS; jj++) {
    struct glRule * gl= rules+jj;
    if ( jj > 0 && gl->order <= rules->order ) continue;
    largest= DBL_MIN;
    for (ii=0; ii < gl->order; ii++) {
      psi= psi1 + half * (1. + *(gl->x+ii));
      // smooth, but 0/0 at the turning points: evaluate slightly away from them
      cs= fabs(cos(psi));
      sn= sin(psi);
      bool known= gl->order == nsaved;
      if ( cs < o->mincos ) {
	known= known && o->rot;
	cs= o->mincos;
	sn= copysign(sqrt(1. - cs * cs),sn);
      }
      y= o->rot ? psi : o->center + o->ampl * sn;
      if ( o->rot ) cs= 1.;
      *(tau+ii)= tauOf(p->mirror ? 0.5 * M_PI - y : y,p);
      // (p/cos(psi))^2
      *(mom2+ii)= o->tiny ? 1.
	: (known ? *(saved+ii) : momentum2(y,p)) / cs / cs;
      if ( *(mom2+ii) > largest ) largest= *(mom2+ii);
    }
    double tail1[3]= {0.,0.,0.}, tail2[3]= {0.,0.,0.};
    *out= *(out+1)= *(out+2)= 0.;
    for (ii=0; ii < gl->order; ii++) {
      dt= o->tiny ? 1. / o->omega
	: (o->rot ? 1. : o->ampl)
	/ sqrt(fmax(*(mom2+ii),MINMOM * MINMOM * largest));
      dt*= weight(*(tau+ii),p);
      double f[3]= {dt * (*(tau+ii) - p->Dx) * (*(tau+ii) - p->Dy),
		    dt * (*(tau+ii) - p->Dy),dt};
      for (kk=0; kk < 3; kk++) {
	*(out+kk)+= *(gl->w+ii) * f[kk];
	tail1[kk]+= *(gl->tail1+ii) * f[kk];
	tail2[kk]+= *(gl->tail2+ii) * f[kk];
      }
    }
    bool converged= true;
    for (kk=0; kk < 3; kk++)
      converged= converged
	&& fabs(tail1[kk]) + fabs(tail2[kk]) <= TAIL * fabs(*(out+kk));
    if ( converged ) break;
  }
  for (kk=0; kk < 3; kk++) *(out+kk)*= half;
}
//The second derivative of the squared momentum at y, where it is f0, for a step h
static double secondDeriv(double y,double h,double f0,struct triaxialArg * p){
  return (16. * (momentum2(y+h,p) + momentum2(y-h,p)) - 30. * f0
	  - momentum2(y+2.*h,p) - momentum2(y-2.*h,p)) / (12. * h * h);
}
//and with steps that are reduced until this only adds rounding error, and its relative
//change per dy^2; see _curvature in Python
static double curvature(double y,double h,double f0,double error,
			struct triaxialArg * p,double * anharmonic){
  int ii;
  double new, size, change, best= INFINITY, width= h;
  double last= secondDeriv(y,h,f0,p), out= last;
  for (ii=0; ii < NCURV; ii++) {
    new= secondDeriv(y,h/4.,f0,p);
    size= fmax(fabs(new),fabs(last));
    change= fabs(new - last) / (size > 0. ? size : 1.);
    bool rounded= change * size <= 16. * error / h / h;
    bool better= change < best;
    bool done= rounded || change < CURVTOL || (!better && best < CURVBEST);
    if ( better ) {
      out= rounded ? last : new;
      best= change;
      width= h;
    }
    if ( done ) break;
    last= new;
    h/= 4.;
  }
  *anharmonic= sqrt(best) / width / width;
  return out;
}
//The rules for the given order and the higher ones, which GSL has tabulated;
//returns the memory to free
static double * setupRules(struct glRule * rules,int order){
  int ii, jj, orders[NORDERS]= {order,64,256,MAXORDER}, total= 0;
  for (jj=0; jj < NORDERS; jj++) total+= orders[jj];
  double * nodes= (double *) malloc ( 4 * total * sizeof(double) );
  double * next= nodes;
  for (jj=0; jj < NORDERS; jj++) {
    int n= orders[jj];
    struct glRule * gl= rules+jj;
    gl->order= n;
    gl->x= next;
    gl->w= next+n;
    gl->tail1= next+2*n;
    gl->tail2= next+3*n;
    next+= 4 * n;
    gsl_integration_glfixed_table * T= gsl_integration_glfixed_table_alloc(n);
    for (ii=0; ii < n; ii++) {
      gsl_integration_glfixed_point(-1.,1.,ii,gl->x+ii,gl->w+ii,T);
      double x= *(gl->x+ii), w= *(gl->w+ii);
      // P_{n-1} from the weight, and P_{n-2} from the recurrence with P_n = 0
      double P1= sqrt(2. * (1. - x * x) / w) / n * ((n-1-ii) % 2 ? -1. : 1.);
      *(gl->tail1+ii)= (2. * n - 1.) * w * P1;
      *(gl->tail2+ii)= (2. * n - 3.) * w * P1 * x * (2. * n - 1.)
	/ (n > 1 ? n - 1. : 1.);
    }
    gsl_integration_glfixed_table_free(T);
  }
  return nodes;
}
//Everything for a single point; mode: 0 = class and limits, 1 = actions, 2 = also
//frequencies, 3 = also angles. Returns 1 for an unbound orbit
static int evalPoint(double * in,double * out,int npot,
		     struct potentialArg * pots,int mode,
		     struct glRule * rules){
  int ii, jj, k;
  double coords[3], qmin[3], qmax[3], M[3][3], W[3]= {0.,0.,0.};
  bool at_min[3], at_max[3];
  double * mom= in+3;
  double * signs= in+6;
  double d1= *(in+9), Dy= *(in+10);
  double Dx= d1 + Dy;
  struct triaxialArg par[3];
  double sn[3], cs[3];
  for (k=0; k < 3; k++) {
    coords[k]= *(in+k);
    sn[k]= k == 0 ? sinh(coords[k]) : sin(coords[k]);
    cs[k]= k == 0 ? cosh(coords[k]) : cos(coords[k]);
  }
  for (k=0; k < 3; k++) {
    struct triaxialArg * p= par+k;
    p->k= k;
    p->d1= d1;
    p->Dy= Dy;
    p->Dx= Dx;
    p->mirror= false;
    p->npot= npot;
    p->pots= pots;
    for (ii=0; ii < 3; ii++) {
      p->coords[ii]= coords[ii];
      p->sn[ii]= sn[ii];
      p->cs[ii]= cs[ii];
    }
    p->T= *(in+11);
    p->lower= *(in+13+k);
    p->upper= *(in+12+k);
    p->G0= 0.5 * mom[k] * mom[k] / weight(tauOf(coords[k],p),p);
    p->Phi0= k == 0 ? potEllipsoidal(sn,cs,p) : par[0].Phi0;
    double qend= 0.5 * M_PI;
    double qstart= coords[k];
    qmin[k]= turningPoint(coords[k],0.,p,at_min+k);
    if ( k == 0 ) {
      for (ii=0; ii < NUSTEP; ii++) {
	qend= qstart + SCANSTEP;
	if ( momentum2(qend,p) < 0. ) break;
	qstart= qend;
      }
      if ( ii == NUSTEP ) return 1;
    }
    qmax[k]= turningPoint(qstart,qend,p,at_max+k);
    if ( k == 0 ) at_max[0]= false;
  }
  // which coordinates reach the symmetry planes
  *(out+9)= 8 * at_min[0] + 4 * at_min[1] + 2 * at_max[1] + at_max[2];
  for (k=0; k < 3; k++) {
    *(out+10+k)= qmin[k];
    *(out+13+k)= qmax[k];
  }
  if ( mode == 0 ) return 0;
  for (k=0; k < 3; k++) {
    struct triaxialArg * p= par+k;
    struct motion o;
    bool plane= at_min[k] || at_max[k];
    double saved[MAXORDER];
    int nsaved;
    o.rot= at_min[k] && at_max[k];
    p->mirror= at_max[k] && !at_min[k];
    o.center= plane ? 0. : 0.5 * (qmin[k] + qmax[k]);
    o.ampl= (plane ? 1. : 0.5) * (qmax[k] - qmin[k]);
    double start= plane ? 0. : - 0.5 * M_PI;
    double period= plane ? 0.5 * M_PI : M_PI;
    // sign of the rotation of tubes
    double sense= k == 0 ? 1. : signs[k-1] * signs[k] * mom[k];
    double sign= o.rot && sense < 0. ? -1. : 1.;
    *(out+k)= sign / period
      * actionIntegral(start,start+period,&o,p,rules,saved,&nsaved);
    if ( mode == 1 ) continue;
    // Stay away from the turning points if p^2 is close to its rounding error,
    // see _integrate_setup in Python
    double error, pc= momentum2AndError(o.center,p,&error);
    double noise= pc > 0. ? error / pc : 1.;
    o.mincos= fmin(MINCOS_NOISE,fmax(MINCOS,pow(noise / 64.,0.2)));
    // Small oscillations are harmonic
    o.tiny= false;
    if ( o.ampl < SMALL_AMPL[k] || ( noise > NOISE && o.ampl < NOISE_AMPL ) ) {
      double a2= o.ampl * o.ampl;
      double anharmonic;
      double curv= curvature(o.center,fmax(HCURV[k],0.5 * o.ampl),pc,error,p,
			     &anharmonic);
      double harmonic= fabs(-0.5 * curv * a2 / pc - 1.);
      if ( o.ampl < SMALL_AMPL[k] ) harmonic= fmin(harmonic,anharmonic * a2);
      harmonic= fmax(harmonic,2. * a2);
      o.tiny= pc <= 0. || !( harmonic > fmax(pow(noise,0.6),HARMONIC) );
      // without a valid curvature (rounding), from p^2 at the center
      double omega2= curv < 0. ? -0.5 * curv : pc / a2;
      o.omega= o.tiny && omega2 > 0. ? sqrt(omega2) : 1.;
    }
    double full[3], part[3];
    derivIntegrals(start,start+period,&o,p,rules,saved,nsaved,full);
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
    derivIntegrals(start+nper*period,psi,&o,p,rules,saved,0,part);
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
   order - order of the Gauss-Legendre integration (at most 1024); integrals
           that are not converged use higher ones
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
  for (tid=0; tid < nthreads; tid++) {
    int * t_type= pot_type;
    double * t_args= pot_args;
    tfuncs_type_arr t_tfuncs= pot_tfuncs;
    parse_leapFuncArgs_Full(npot,pots+tid*npot,&t_type,&t_args,&t_tfuncs);
  }
  struct glRule rules[NORDERS];
  // (not needed for the class and limits)
  double * nodes= mode > 0 ? setupRules(rules,order) : NULL;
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
      nunbound+= evalPoint(in+ii*NCOLIN,out+ii*NCOLOUT,npot,pots+t*npot,mode,rules);
    }
    *err= nunbound;
  }
  gsl_set_error_handler(old);
  free_potentialArgs(nthreads*npot,pots);
  free(pots);
  free(nodes);
}
