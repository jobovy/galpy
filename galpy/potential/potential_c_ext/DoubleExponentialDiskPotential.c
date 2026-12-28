#include <math.h>
#include <gsl/gsl_sf_bessel.h>
#include <galpy_potentials.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
//Double exponential disk potential
//int_0^inf f(k) B(kR) dk with the rule described in DoubleExponentialDiskPotential.py,
//which also provides the nodes and weights (derivation: doc/source/notes/doubleexpdisk.rst)
//args: amp, -4 pi alpha amp, alpha, beta, n, kR_split, panel width, max k/alpha,
//scale of k in the plane, scale of k|z| above it,
//then arrays of size n: panel nodes and weights, tail nodes, and
//Re, Im of the tail weights for J0(x), J1(x), and J0(x)-J1(x)/x
enum dexpIntegrand { DEXP_POT, DEXP_RFORCE, DEXP_ZFORCE, DEXP_R2, DEXP_Z2, DEXP_RZ };
//Bessel function of each integrand, as an index into the tail weights
static const int dexpBessel[6]= {0,1,0,2,0,1};
//f(k) x (alpha^2+k^2)^1.5 x (beta+k); d= (e^{-k|z|}-e^{-beta|z|})/(beta-k)
static inline double dexpReal(enum dexpIntegrand type,double k,double beta,
			      double fz,double ebetafz){
  double q= beta - k;
  double aq= fabs(q);
  double d= ( q > 0. ? exp( -k * fz ) : ebetafz )
    * ( aq > 0. ? -expm1( -aq * fz ) / aq : fz );
  switch ( type ) {
  case DEXP_POT: return ebetafz + beta * d;
  case DEXP_RFORCE: return k * ( ebetafz + beta * d );
  case DEXP_ZFORCE: return k * d;
  case DEXP_R2: return k * k * ( ebetafz + beta * d );
  case DEXP_Z2: return k * ( ebetafz - k * d );
  default: return k * k * d;
  }
}
//Re[ (wr + i wi) f(k) ] for k= kr + i ki, ki > 0
static inline double dexpTail(enum dexpIntegrand type,double kr,double ki,
			      double wr,double wi,double alpha2,double beta,
			      double fz,double ebetafz){
  double dr, di, fr, fi, tr, ti, a, b, c, n;
  // d with the larger exponential in front, for q= beta - k= qr - i ki:
  // -e^{-k|z|} expm1(-q|z|) / q if qr > 0, else e^{-beta|z|} expm1(q|z|) / q
  double qr= beta - kr;
  double snb, csb, em, sh;
  a= -fabs(qr) * fz;
  b= ( qr > 0. ? ki : -ki ) * fz;
  em= expm1(a);
  snb= sin(b);
  csb= cos(b);
  sh= sin(0.5 * b);
  tr= em * csb - 2. * sh * sh;
  ti= ( em + 1. ) * snb;
  if ( qr > 0. ) { // multiply by -e^{-kz}
    c= -exp( -kr * fz );
    fr= c * ( tr * csb + ti * snb );
    fi= c * ( ti * csb - tr * snb );
  }
  else {
    fr= ebetafz * tr;
    fi= ebetafz * ti;
  }
  // divide by q= qr - i ki
  n= qr * qr + ki * ki;
  dr= ( fr * qr - fi * ki ) / n;
  di= ( fi * qr + fr * ki ) / n;
  // f(k) numerator
  switch ( type ) {
  case DEXP_POT:
  case DEXP_RFORCE:
  case DEXP_R2:
    fr= ebetafz + beta * dr;
    fi= beta * di;
    break;
  case DEXP_Z2:
    fr= ebetafz - kr * dr + ki * di;
    fi= -kr * di - ki * dr;
    break;
  default:
    fr= dr;
    fi= di;
  }
  if ( type != DEXP_POT ) {
    tr= fr * kr - fi * ki;
    fi= fr * ki + fi * kr;
    fr= tr;
  }
  if ( type == DEXP_R2 || type == DEXP_RZ ) {
    tr= fr * kr - fi * ki;
    fi= fr * ki + fi * kr;
    fr= tr;
  }
  // times the weight
  tr= wr * fr - wi * fi;
  ti= wr * fi + wi * fr;
  // denominator: p sqrt(p) (beta+k), p= alpha^2+k^2 with Im p > 0
  a= alpha2 + kr * kr - ki * ki;
  b= 2. * kr * ki;
  n= sqrt( a * a + b * b );
  if ( a > 0. ) {
    c= sqrt( 0.5 * ( n + a ) );
    sh= 0.5 * b / c;
  }
  else {
    sh= sqrt( 0.5 * ( n - a ) );
    c= 0.5 * b / sh;
  }
  fr= a * c - b * sh;
  fi= a * sh + b * c;
  c= beta + kr;
  a= fr * c - fi * ki;
  b= fr * ki + fi * c;
  return ( tr * a + ti * b ) / ( a * a + b * b );
}
static double dexpIntegral(enum dexpIntegrand type,double R,double z,
			   double * args){
  int ii, jj;
  double s, es, k, x, B, p, out= 0.;
  double alpha= *(args+2);
  double beta= *(args+3);
  int n= (int) *(args+4);
  double kRsplit= *(args+5);
  double * xs= args + 10;
  double * ws= xs + n;
  double * ys= ws + n;
  double * hr= ys + n + 2 * n * dexpBessel[type];
  double * hi= hr + n;
  double alpha2= alpha * alpha;
  double fz= fabs(z);
  double ebetafz= exp( - beta * fz );
  double Rmin= kRsplit / *(args+7) / alpha;
  double kscale= *(args+8);
  if ( kscale * fz > *(args+9) ) kscale= *(args+9) / fz;
  double smax= asinh( kRsplit / ( R > Rmin ? R : Rmin ) / kscale );
  int npanels= (int) ceil( smax / *(args+6) );
  double ds= smax / npanels;
  for (ii=0; ii < npanels; ii++)
    for (jj=0; jj < n; jj++) {
      s= ds * ( ii + *(xs+jj) );
      es= exp(s);
      k= 0.5 * kscale * ( es - 1. / es );
      x= k * R;
      switch ( dexpBessel[type] ) {
      case 0: B= gsl_sf_bessel_J0(x); break;
      case 1: B= gsl_sf_bessel_J1(x); break;
      default:
	B= gsl_sf_bessel_J0(x) - ( x > 0. ? gsl_sf_bessel_J1(x) / x : 0.5 );
      }
      p= alpha2 + k * k;
      out+= *(ws+jj) * 0.5 * kscale * ( es + 1. / es ) * B
	* dexpReal(type,k,beta,fz,ebetafz) / ( p * sqrt(p) * ( beta + k ) );
    }
  out*= ds;
  if ( R > Rmin ) {
    s= 0.;
    for (jj=0; jj < n; jj++)
      s+= dexpTail(type,kRsplit/R,*(ys+jj)/R,*(hr+jj),*(hi+jj),
		   alpha2,beta,fz,ebetafz);
    out+= s / R;
  }
  return out;
}
double DoubleExponentialDiskPotentialEval(double R,double z, double phi,
					  double t,
					  struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  return *(args+1) * dexpIntegral(DEXP_POT,R,z,args);
}
double DoubleExponentialDiskPotentialRforce(double R,double z, double phi,
					    double t,
					    struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  return *(args+1) * dexpIntegral(DEXP_RFORCE,R,z,args);
}
double DoubleExponentialDiskPotentialPlanarRforce(double R,double phi,
						  double t,
						  struct potentialArg * potentialArgs){
  return DoubleExponentialDiskPotentialRforce(R,0.,phi,t,potentialArgs);
}
double DoubleExponentialDiskPotentialzforce(double R,double z,double phi,
					    double t,
					    struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  if ( z == 0. ) return 0.;
  return ( z > 0. ? 1. : -1. ) * *(args+1) * *(args+3)
    * dexpIntegral(DEXP_ZFORCE,R,z,args);
}
double DoubleExponentialDiskPotentialR2deriv(double R,double z, double phi,
					     double t,
					     struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  return -*(args+1) * dexpIntegral(DEXP_R2,R,z,args);
}
double DoubleExponentialDiskPotentialPlanarR2deriv(double R,double phi,
						   double t,
						   struct potentialArg * potentialArgs){
  return DoubleExponentialDiskPotentialR2deriv(R,0.,phi,t,potentialArgs);
}
double DoubleExponentialDiskPotentialz2deriv(double R,double z, double phi,
					     double t,
					     struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  return -*(args+1) * *(args+3) * dexpIntegral(DEXP_Z2,R,z,args);
}
double DoubleExponentialDiskPotentialRzderiv(double R,double z, double phi,
					     double t,
					     struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  if ( z == 0. ) return 0.;
  return ( z > 0. ? 1. : -1. ) * *(args+1) * *(args+3)
    * dexpIntegral(DEXP_RZ,R,z,args);
}
double DoubleExponentialDiskPotentialDens(double R,double z, double phi,
					  double t,
					  struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  //Get args
  double amp= *args;
  double alpha= *(args+2);
  double beta= *(args+3);
  // calculate density
  return amp * exp ( - alpha * R - beta * fabs ( z ) );
}
