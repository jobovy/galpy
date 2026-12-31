#include <math.h>
#include <gsl/gsl_sf_gamma.h>
#include <galpy_potentials.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
//PowerSphericalPotentialwCutoff
//8 arguments: amp, alpha, rc, a= 1.5-alpha/2, Gamma(a), 2 pi rc^(3-alpha),
//             cached_r2, cached_force (6 for planar orbits, without the cache)
// Lower incomplete gamma function gamma(a,x) for a > 0 without recomputing
// Gamma(a)= gamma_a and, for the series, without a division in each term
static double lower_gamma_inc(double a,double x,double gamma_a){
  int n;
  double term, sum, denom, last;
  if ( x < 20. ) {
    // x^a e^-x / a x [ 1 + x/(a+1) + x^2/(a+1)/(a+2) + ... ], as sum/denom
    term= sum= denom= 1.;
    for (n=1; n < 200; n++){
      term*= x;
      denom*= a + n;
      sum= sum * ( a + n ) + term;
      if ( ! ( term > 1e-17 * sum ) ) break;
    }
    return exp(a * log(x) - x) * sum / ( a * denom );
  }
  else if ( x > 5. * a ) {
    // Gamma(a) - x^(a-1) e^-x [ 1 + (a-1)/x + (a-1)(a-2)/x^2 + ... ]
    term= sum= last= 1.;
    denom= 1. / x;
    for (n=1; n < 200; n++){
      term*= ( a - n ) * denom;
      if ( ! ( fabs(term) < fabs(last) && fabs(term) > 1e-17 * fabs(sum) ) )
        break;
      sum+= term;
      last= term;
    }
    return gamma_a - exp(( a - 1. ) * log(x) - x) * sum;
  }
  return gamma_a * galpy_gamma_inc_P(a,x);
}
static double mass(double r2,double * args){
  double rc= *(args + 2);
  return *(args + 5) * lower_gamma_inc(*(args + 3),r2 / rc / rc,*(args + 4));
}
double PowerSphericalPotentialwCutoffEval(double R,double Z, double phi,
					  double t,
					  struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  //Get args
  double amp= *args++;
  double alpha= *args++;
  double rc= *args;
  //Radius
  double r2= R*R+Z*Z;
  double r= sqrt(r2);
  return amp * 2. * M_PI * pow(rc,3.-alpha) / r * ( r / rc * ( gsl_sf_gamma ( 1. - 0.5 * alpha ) - galpy_gamma_inc ( 1. - 0.5 * alpha , r2 / rc / rc ) ) - ( gsl_sf_gamma ( 1.5 - 0.5 * alpha ) - galpy_gamma_inc ( 1.5 - 0.5 * alpha , r2 / rc / rc) ) );
}
double PowerSphericalPotentialwCutoffRforce(double R,double Z, double phi,
					    double t,
					    struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  //Get args
  double amp= *args;
  //Radius
  double r2= R*R+Z*Z;
  double force;
  if ( r2 == *(args + 6) ) {
      force= *(args + 7);
  } else {
      force= -amp * mass(r2,args) / ( r2 * sqrt(r2) );
      //Setup caching
      *(args + 6)= r2;
      *(args + 7)= force;
  }
  //Calculate Rforce
  return force * R;
}
double PowerSphericalPotentialwCutoffPlanarRforce(double R,double phi,
						  double t,
						  struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  //Get args
  double amp= *args;
  //Radius
  double r2= R*R;
  //Calculate Rforce
  return - amp * mass(r2,args) / r2;
}
double PowerSphericalPotentialwCutoffzforce(double R,double Z,double phi,
					    double t,
					    struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  //Get args
  double amp= *args;
  //Radius
  double r2= R*R+Z*Z;
  double force;
  if ( r2 == *(args + 6) ) {
      force= *(args + 7);
  } else {
      force= -amp * mass(r2,args) / ( r2 * sqrt(r2) );
      //Setup caching
      *(args + 6)= r2;
      *(args + 7)= force;
  }
  //Calculate zforce
  return force * Z;
}
double PowerSphericalPotentialwCutoffPlanarR2deriv(double R,double phi,
						   double t,
						   struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  //Get args
  double amp= *args;
  double alpha= *(args + 1);
  double rc= *(args + 2);
  //Radius
  double r2= R*R;
  //Calculate R2deriv
  return amp * ( 4. * M_PI * pow(r2,- 0.5 * alpha) * exp(-r2/rc/rc) - 2. * mass(r2,args) / ( r2 * sqrt(r2) ) );
}
double PowerSphericalPotentialwCutoffR2deriv(double R,double Z, double phi,
					     double t,
					     struct potentialArg * potentialArgs){
  //Spherical: Phi''(r)=PlanarR2deriv(r), Phi'(r)=-PlanarRforce(r) (incl. amp)
  double r2= R * R + Z * Z;
  double r= sqrt( r2 );
  double Phipp= PowerSphericalPotentialwCutoffPlanarR2deriv(r,phi,t,potentialArgs);
  double Phip= -PowerSphericalPotentialwCutoffPlanarRforce(r,phi,t,potentialArgs);
  double ir2= 1. / r2;
  double ir3= ir2 / r;
  //R2deriv = Phi''*R^2/r^2 + Phi'*z^2/r^3
  return Phipp * R * R * ir2 + Phip * Z * Z * ir3;
}
double PowerSphericalPotentialwCutoffz2deriv(double R,double Z, double phi,
					     double t,
					     struct potentialArg * potentialArgs){
  double r2= R * R + Z * Z;
  double r= sqrt( r2 );
  double Phipp= PowerSphericalPotentialwCutoffPlanarR2deriv(r,phi,t,potentialArgs);
  double Phip= -PowerSphericalPotentialwCutoffPlanarRforce(r,phi,t,potentialArgs);
  double ir2= 1. / r2;
  double ir3= ir2 / r;
  //z2deriv = Phi''*z^2/r^2 + Phi'*R^2/r^3
  return Phipp * Z * Z * ir2 + Phip * R * R * ir3;
}
double PowerSphericalPotentialwCutoffRzderiv(double R,double Z, double phi,
					     double t,
					     struct potentialArg * potentialArgs){
  double r2= R * R + Z * Z;
  double r= sqrt( r2 );
  double Phipp= PowerSphericalPotentialwCutoffPlanarR2deriv(r,phi,t,potentialArgs);
  double Phip= -PowerSphericalPotentialwCutoffPlanarRforce(r,phi,t,potentialArgs);
  double ir2= 1. / r2;
  double ir3= ir2 / r;
  //Rzderiv = R*z*(Phi''/r^2 - Phi'/r^3)
  return R * Z * ( Phipp * ir2 - Phip * ir3 );
}
double PowerSphericalPotentialwCutoffDens(double R,double Z, double phi,
					  double t,
					  struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  //Get args
  double amp= *args++;
  double alpha= *args++;
  double rc= *args;
  //Radius
  double r2= R * R + Z * Z;
  double r= sqrt(r2);
  return amp * pow(r,-alpha) * exp ( -r2 / rc / rc );
}
