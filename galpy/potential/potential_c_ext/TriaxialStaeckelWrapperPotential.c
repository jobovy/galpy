#include <math.h>
#include <galpy_potentials.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
//TriaxialStaeckelWrapperPotential, see the Python version for the method
//args: amp, Dx, Dy, lambda0, mu0, nu0, F0, (L,a,b) of the correction of
//F(lambda) and of F(nu), the slope and the second derivatives at Dy and Dx of that
//of F(mu), and the last point at which the gradient was computed, (R,z,phi), with
//that gradient, (dPhi/dx,dPhi/dy,dPhi/dz)
#define NREF 3
#define NCORR 7
#define NCORRMU 13
#define NCACHE 16
// x^2 (1-x)^3 / 2, with second derivative 1 at x=0, and its derivative; 0 for x > 1
static double staeckel_triaxial_h(double x){
  return x < 1. ? 0.5 * x * x * ( 1. - x ) * ( 1. - x ) * ( 1. - x ) : 0.;
}
static double staeckel_triaxial_dh(double x){
  return x < 1. ? 0.5 * x * ( 1. - x ) * ( 1. - x ) * ( 2. - 5. * x ) : 0.;
}
// F and dF/dtau (if dF is not NULL) for coordinate k
static double staeckel_triaxial_F(int k,double tau,double * dF,
				  struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  double foci[3]= { args[1], args[2], 0. };
  double other0= args[NREF+(k == 0 ? 1 : 0)];
  double other1= args[NREF+(k == 2 ? 1 : 2)];
  double slope[3], x[3];
  double R, phi, Phi, FR, Fphi, Fz, c, s, dPhi, a, b, F, fac;
  double sign, L, d, y;
  double * corr;
  int ii;
  // the squares of (x,y,z) are linear in tau
  for (ii=0; ii < 3; ii++) {
    double e= foci[ii], e1= foci[(ii+1)%3], e2= foci[(ii+2)%3];
    slope[ii]= ( other0 - e ) * ( other1 - e ) / ( e1 - e ) / ( e2 - e );
    x[ii]= sqrt( fabs( slope[ii] * ( tau - e ) ) );
  }
  R= sqrt( x[0] * x[0] + x[1] * x[1] );
  phi= atan2( x[1] , x[0] );
  // evaluatePotentials does not take phi
  Phi= 0.;
  for (ii=0; ii < potentialArgs->nwrapped; ii++) {
    struct potentialArg * wrapped= potentialArgs->wrappedPotentialArg + ii;
    Phi+= wrapped->potentialEval(R,x[2],phi,0.,wrapped);
  }
  a= tau - other0;
  b= tau - other1;
  F= a * b * Phi;
  fac= k > 0 ? args[NREF+3] / ( other0 - other1 ) : 0.;
  F+= b * fac;
  if ( dF ) {
    // coordinates that vary are not exactly zero, because of the division below
    for (ii=0; ii < 3; ii++)
      if ( slope[ii] != 0. && x[ii] < 1e-6 ) x[ii]= 1e-6;
    R= sqrt( x[0] * x[0] + x[1] * x[1] );
    phi= atan2( x[1] , x[0] );
    FR= calcRforce(R,x[2],phi,0.,potentialArgs->nwrapped,
		   potentialArgs->wrappedPotentialArg);
    Fphi= calcphitorque(R,x[2],phi,0.,potentialArgs->nwrapped,
			potentialArgs->wrappedPotentialArg) / R;
    Fz= calczforce(R,x[2],phi,0.,potentialArgs->nwrapped,
		   potentialArgs->wrappedPotentialArg);
    c= x[0] / R;
    s= x[1] / R;
    dPhi= -0.5 * ( slope[0] * ( c * FR - s * Fphi ) / fmax( x[0] , 1e-6 )
		   + slope[1] * ( s * FR + c * Fphi ) / fmax( x[1] , 1e-6 )
		   + slope[2] * Fz / fmax( x[2] , 1e-6 ) );
    *dF= ( a + b ) * Phi + a * b * dPhi + fac;
  }
  if ( k == 1 ) {
    // correction of the slope and the second derivative at both foci
    corr= args + NCORRMU;
    L= foci[0] - foci[1];
    d= ( tau - foci[1] ) / L;
    y= d * ( 1. - d );
    F+= corr[0] * L * y * ( 1. - 2. * d ) * ( 1. + 3. * y );
    if ( dF ) *dF+= corr[0] * ( 1. - 30. * y * y );
    // from here d and y are the distances to the foci over the range L
    y= 1. - d;
    d*= L / fmin( L , foci[1] );
    y*= L / fmin( L , foci[1] );
    L= fmin( L , foci[1] );
    F+= L * L * ( corr[1] * staeckel_triaxial_h(d)
		  + corr[2] * staeckel_triaxial_h(y) );
    if ( dF ) *dF+= L * ( corr[1] * staeckel_triaxial_dh(d)
			  - corr[2] * staeckel_triaxial_dh(y) );
  } else {
    // correction that joins F to that of the next coordinate at the focus
    corr= args + NCORR + ( k == 0 ? 0 : 3 );
    sign= k == 0 ? 1. : -1.;
    L= corr[0];
    d= sign * ( tau - ( k == 0 ? foci[0] : foci[1] ) );
    y= 1. - d / L;
    if ( y > 0. ) {
      F+= ( corr[1] + corr[2] * d ) * y * y * y * y;
      if ( dF )
	*dF+= sign * ( corr[2] * y - 4. / L * ( corr[1] + corr[2] * d ) )
	  * y * y * y;
    }
  }
  return F;
}
static void staeckel_triaxial_coords(double x2,double y2,double z2,
				     double Dx,double Dy,double * tau){
  double b, c, q, r, angle, dx, dy, eps= 2e-5 * Dx;
  // tau^3 - b tau^2 + c tau - d = 0
  b= Dx + Dy + x2 + y2 + z2;
  c= Dx * Dy + x2 * Dy + y2 * Dx + z2 * ( Dx + Dy );
  q= ( b * b - 3. * c ) / 9.;
  r= ( 2. * b * b * b - 9. * b * c + 27. * z2 * Dx * Dy ) / 54.;
  angle= r / ( q * sqrt(q) );
  angle= acos( fmin( fmax( angle , -1. ) , 1. ) ) / 3.;
  tau[0]= b / 3. + 2. * sqrt(q) * cos( angle );
  tau[1]= b / 3. + 2. * sqrt(q) * cos( angle + 4. * M_PI / 3. );
  tau[2]= b / 3. + 2. * sqrt(q) * cos( angle + 2. * M_PI / 3. );
  tau[0]= fmax( tau[0] , Dx );
  tau[1]= fmin( fmax( tau[1] , Dy ) , Dx );
  tau[2]= fmin( fmax( tau[2] , 0. ) , Dy );
  // keep coordinates apart where two meet at a focus
  dx= fmax( eps - 0.5 * ( tau[0] - tau[1] ) , 0. );
  dy= fmax( eps - 0.5 * ( tau[1] - tau[2] ) , 0. );
  tau[0]+= dx;
  tau[1]+= dy - dx;
  tau[2]-= dy;
}
double TriaxialStaeckelWrapperPotentialEval(double R,double z,double phi,
					    double t,
					    struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  double tau[3];
  double x= R * cos(phi), y= R * sin(phi);
  double out= 0.;
  int k;
  staeckel_triaxial_coords(x*x,y*y,z*z,args[1],args[2],tau);
  for (k=0; k < 3; k++)
    out+= staeckel_triaxial_F(k,tau[k],NULL,potentialArgs)
      / ( tau[k] - tau[(k+1)%3] ) / ( tau[k] - tau[(k+2)%3] );
  return args[0] * out;
}
// The gradient in (x,y,z), kept for the other components of the force
static double * staeckel_triaxial_gradient(double R,double z,double phi,
					   struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  double * cache= args + NCACHE;
  double foci[3]= { args[1], args[2], 0. };
  double x[3], tau[3], F[3], dF[3], den[3];
  double dPhi;
  int i, j, k;
  if ( cache[0] == R && cache[1] == z && cache[2] == phi )
    return cache + 3;
  x[0]= R * cos(phi);
  x[1]= R * sin(phi);
  x[2]= z;
  staeckel_triaxial_coords(x[0]*x[0],x[1]*x[1],z*z,args[1],args[2],tau);
  for (k=0; k < 3; k++) {
    F[k]= staeckel_triaxial_F(k,tau[k],dF+k,potentialArgs);
    den[k]= ( tau[k] - tau[(k+1)%3] ) * ( tau[k] - tau[(k+2)%3] );
  }
  for (i=0; i < 3; i++) cache[3+i]= 0.;
  for (k=0; k < 3; k++) {
    dPhi= dF[k] / den[k];
    for (i=1; i < 3; i++) {
      j= (k+i)%3;
      dPhi+= ( F[j] / den[j] + F[k] / den[k] ) / ( tau[j] - tau[k] );
    }
    for (i=0; i < 3; i++)
      cache[3+i]+= dPhi * 2. * x[i] * ( tau[k] - foci[(i+1)%3] )
	* ( tau[k] - foci[(i+2)%3] ) / den[k];
  }
  cache[0]= R;
  cache[1]= z;
  cache[2]= phi;
  return cache + 3;
}
double TriaxialStaeckelWrapperPotentialRforce(double R,double z,double phi,
					      double t,
					      struct potentialArg * potentialArgs){
  double * grad= staeckel_triaxial_gradient(R,z,phi,potentialArgs);
  return -potentialArgs->args[0] * ( cos(phi) * grad[0] + sin(phi) * grad[1] );
}
double TriaxialStaeckelWrapperPotentialzforce(double R,double z,double phi,
					      double t,
					      struct potentialArg * potentialArgs){
  double * grad= staeckel_triaxial_gradient(R,z,phi,potentialArgs);
  return -potentialArgs->args[0] * grad[2];
}
double TriaxialStaeckelWrapperPotentialphitorque(double R,double z,double phi,
						 double t,
						 struct potentialArg * potentialArgs){
  double * grad= staeckel_triaxial_gradient(R,z,phi,potentialArgs);
  return potentialArgs->args[0] * R * ( sin(phi) * grad[0] - cos(phi) * grad[1] );
}
