#include <math.h>
#include <galpy_potentials.h>
//TriaxialStaeckelWrapperPotential, see the Python version for the method
//args: amp, Dx, Dy, lambda0, mu0, nu0, F0, (L,a,b) of the correction of
//F(lambda) and of F(nu), the slope, the second derivatives at Dy and Dx, and the
//values at Dy and Dx of that of F(mu), and the last point at which the gradient was computed, (R,z,phi), with
//that gradient, (dPhi/dx,dPhi/dy,dPhi/dz), and the same for the second derivatives,
//(xx,yy,zz,xy,xz,yz)
#define NREF 3
#define NCORR 7
#define NCORRMU 13
#define NCACHE 18
#define NCACHE2 24
// smallest coordinate for the second derivatives along the lines
#define MINX2 1e-3
// smallest separation of the coordinates, relative to Dx and to the distances between
// the foci, and that relative to Dx below which differences of F are integrals of dF
#define APART 2e-5
#define APARTFOCI 0.01
#define NEAR 1e-3
// nodes and weights of Gauss-Legendre integration on (0,1)
#define NGAUSS 5
static const double gaussx[NGAUSS]= {
  0.046910077030668004, 0.23076534494715845, 0.5, 0.7692346550528415,
  0.953089922969332};
static const double gaussw[NGAUSS]= {
  0.11846344252809454, 0.23931433524968324, 0.28444444444444444,
  0.23931433524968324, 0.11846344252809454};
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
    x[ii]= sqrt( fmax( slope[ii] * ( tau - e ) , 0. ) );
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
    F+= corr[0] * L * y * ( 1. - 2. * d ) * ( 1. + 3. * y )
      + corr[3] * ( 1. - d ) + corr[4] * d;
    if ( dF )
      *dF+= corr[0] * ( 1. - 30. * y * y ) + ( corr[4] - corr[3] ) / L;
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
// d^2F/dtau^2 from the wrapped potential for coordinate k, without the corrections
static double staeckel_triaxial_line2(int k,double tau,
				      struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  double foci[3]= { args[1], args[2], 0. };
  double other0= args[NREF+(k == 0 ? 1 : 0)];
  double other1= args[NREF+(k == 2 ? 1 : 2)];
  int n= potentialArgs->nwrapped;
  struct potentialArg * wrapped= potentialArgs->wrappedPotentialArg;
  double slope[3], x[3], div[3], first[3], grad[3], hess[3][3];
  double shift= 0., Phi= 0., dPhi= 0., d2Phi= 0.;
  double R, phi, c, s, pR, pp, pRR, pRp, pRz, ppz, tt, Rt, a, b;
  int i, j;
  for (i=0; i < 3; i++) {
    double e= foci[i], e1= foci[(i+1)%3], e2= foci[(i+2)%3];
    slope[i]= ( other0 - e ) * ( other1 - e ) / ( e1 - e ) / ( e2 - e );
    x[i]= slope[i] * ( tau - e );
    if ( slope[i] != 0. && x[i] < 0.5 * MINX2 * MINX2 )
      shift+= ( MINX2 * MINX2 - x[i] ) / slope[i];
    x[i]= sqrt( fmax( x[i] , 0. ) );
    div[i]= fmax( x[i] , 0.5 * MINX2 );
  }
  // linear extrapolation from where the divisions below are precise
  if ( shift != 0. )
    return 2. * staeckel_triaxial_line2(k,tau+shift,potentialArgs)
      - staeckel_triaxial_line2(k,tau+2.*shift,potentialArgs);
  R= sqrt( x[0] * x[0] + x[1] * x[1] );
  phi= atan2( x[1] , x[0] );
  c= x[0] / R;
  s= x[1] / R;
  for (i=0; i < n; i++)
    Phi+= (wrapped+i)->potentialEval(R,x[2],phi,0.,wrapped+i);
  pR= -calcRforce(R,x[2],phi,0.,n,wrapped);
  pp= -calcphitorque(R,x[2],phi,0.,n,wrapped) / R;
  pRR= calcR2deriv(R,x[2],phi,0.,n,wrapped);
  pRz= calcRzderiv(R,x[2],phi,0.,n,wrapped);
  ppz= calczphideriv(R,x[2],phi,0.,n,wrapped) / R;
  // in the local (R,phi) directions
  tt= calcphi2deriv(R,x[2],phi,0.,n,wrapped) / R / R + pR / R;
  Rt= ( calcRphideriv(R,x[2],phi,0.,n,wrapped) - pp ) / R;
  pRp= c * s * ( pRR - tt ) + ( c * c - s * s ) * Rt;
  grad[0]= c * pR - s * pp;
  grad[1]= s * pR + c * pp;
  grad[2]= -calczforce(R,x[2],phi,0.,n,wrapped);
  hess[0][0]= c * c * pRR + s * s * tt - 2. * c * s * Rt;
  hess[1][1]= s * s * pRR + c * c * tt + 2. * c * s * Rt;
  hess[2][2]= calcz2deriv(R,x[2],phi,0.,n,wrapped);
  hess[0][1]= hess[1][0]= pRp;
  hess[0][2]= hess[2][0]= c * pRz - s * ppz;
  hess[1][2]= hess[2][1]= s * pRz + c * ppz;
  // with respect to the squares of (x,y,z)
  for (i=0; i < 3; i++) {
    first[i]= 0.5 * grad[i] / div[i];
    dPhi+= slope[i] * first[i];
  }
  for (i=0; i < 3; i++)
    for (j=0; j < 3; j++)
      d2Phi+= slope[i] * slope[j] * ( hess[i][j] - ( i == j ? 2. * first[i] : 0. ) )
	/ ( 4. * div[i] * div[j] );
  a= tau - other0;
  b= tau - other1;
  return 2. * Phi + 2. * ( a + b ) * dPhi + a * b * d2Phi;
}
// The second derivative of x^2 (1-x)^3 / 2; 0 for x > 1
static double staeckel_triaxial_d2h(double x){
  return x < 1. ? ( 1. - x ) * ( 1. - 8. * x + 10. * x * x ) : 0.;
}
// d^2F/dtau^2 for coordinate k
static double staeckel_triaxial_d2F(int k,double tau,
				    struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  double out= staeckel_triaxial_line2(k,tau,potentialArgs);
  double * corr;
  double L, d, y, d1= args[1] - args[2];
  if ( k == 1 ) {
    corr= args + NCORRMU;
    L= fmin( d1 , args[2] );
    d= ( tau - args[2] ) / d1;
    return out + corr[1] * staeckel_triaxial_d2h(d*d1/L)
      + corr[2] * staeckel_triaxial_d2h((1.-d)*d1/L)
      - 60. * corr[0] / d1 * d * ( 1. - d ) * ( 1. - 2. * d );
  }
  corr= args + NCORR + ( k == 0 ? 0 : 3 );
  L= corr[0];
  d= k == 0 ? tau - args[1] : args[2] - tau;
  y= fmax( 1. - d / L , 0. );
  return out + ( 12. / L * ( corr[1] + corr[2] * d ) - 8. * corr[2] * y ) / L * y * y;
}
// The eigenvalues of diag(Dx,Dy,0) + x x^T, largest first, with Jacobi rotations
static void staeckel_triaxial_eigen(double * x,double Dx,double Dy,double * tau){
  double a[3][3], h, th, tn, c, s, tmp;
  int i, j, k, p, sweep;
  for (i=0; i < 3; i++)
    for (j=0; j < 3; j++) a[i][j]= x[i] * x[j];
  a[0][0]+= Dx;
  a[1][1]+= Dy;
  for (sweep=0; sweep < 20; sweep++) {
    if ( fabs(a[0][1]) + fabs(a[0][2]) + fabs(a[1][2]) < 1e-30 * a[0][0] ) break;
    for (p=0; p < 3; p++) {
      i= p == 2 ? 1 : 0;
      j= p == 0 ? 1 : 2;
      k= 3 - i - j;
      if ( a[i][j] == 0. ) continue;
      h= a[j][j] - a[i][i];
      th= 0.5 * h / a[i][j];
      tn= ( th < 0. ? -1. : 1. ) / ( fabs(th) + sqrt( th * th + 1. ) );
      c= 1. / sqrt( tn * tn + 1. );
      s= tn * c;
      a[i][i]-= tn * a[i][j];
      a[j][j]+= tn * a[i][j];
      a[i][j]= a[j][i]= 0.;
      tmp= a[i][k];
      a[i][k]= a[k][i]= c * tmp - s * a[j][k];
      a[j][k]= a[k][j]= s * tmp + c * a[j][k];
    }
  }
  for (i=0; i < 3; i++) tau[i]= a[i][i];
  for (i=0; i < 2; i++)
    for (j=0; j < 2 - i; j++)
      if ( tau[j] < tau[j+1] ) {
	tmp= tau[j];
	tau[j]= tau[j+1];
	tau[j+1]= tmp;
      }
}
static void staeckel_triaxial_coords(double * x,double Dx,double Dy,double * tau){
  double d1= Dx - Dy, mux, muy, dx, dy;
  double eps= fmin( APART * Dx , APARTFOCI * fmin( d1 , Dy ) );
  staeckel_triaxial_eigen(x,Dx,Dy,tau);
  // mu from its distance to the closest focus, see the Python version
  mux= Dx - tau[1];
  muy= tau[1] - Dy;
  if ( tau[0] - Dx > fmax( mux , 0. ) )
    mux= x[0] * x[0] * d1 * Dx / fmax( Dx - tau[2] , d1 ) / ( tau[0] - Dx );
  if ( Dy - tau[2] > fmax( muy , 0. ) )
    muy= x[1] * x[1] * d1 * Dy / fmax( tau[0] - Dy , d1 ) / ( Dy - tau[2] );
  tau[1]= muy > mux ? Dx - mux : Dy + muy;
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
// [F_k-F_{k+1}]/(tau_k-tau_{k+1}); for close coordinates the mean of dF/dtau between
// them, without the cancellation
static double staeckel_triaxial_slope(int k,double * tau,double * F,
				      struct potentialArg * potentialArgs){
  double focus= potentialArgs->args[1+k];
  double diff= tau[k] - tau[k+1];
  double out= 0., d, dF;
  int i, j;
  if ( diff >= NEAR * potentialArgs->args[1] ) return ( F[k] - F[k+1] ) / diff;
  for (i=k; i < k+2; i++) {
    d= tau[i] - focus;
    for (j=0; j < NGAUSS; j++) {
      staeckel_triaxial_F(i,focus+gaussx[j]*d,&dF,potentialArgs);
      out+= gaussw[j] * fabs(d) * dF;
    }
  }
  return out / diff;
}
double TriaxialStaeckelWrapperPotentialEval(double R,double z,double phi,
					    double t,
					    struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  double x[3]= { R * cos(phi), R * sin(phi), z };
  double tau[3], F[3];
  int k;
  staeckel_triaxial_coords(x,args[1],args[2],tau);
  for (k=0; k < 3; k++)
    F[k]= staeckel_triaxial_F(k,tau[k],NULL,potentialArgs);
  return args[0] * ( staeckel_triaxial_slope(0,tau,F,potentialArgs)
		     - staeckel_triaxial_slope(1,tau,F,potentialArgs) )
    / ( tau[0] - tau[2] );
}
// The gradient in (x,y,z), kept for the other components of the force
static double * staeckel_triaxial_gradient(double R,double z,double phi,
					   struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  double * cache= args + NCACHE;
  double foci[3]= { args[1], args[2], 0. };
  double x[3], tau[3], F[3], dF[3], den[3], dPhi[3];
  double s0, s1, d0, d1, d2, Phi;
  int i, k;
  if ( cache[0] == R && cache[1] == z && cache[2] == phi )
    return cache + 3;
  x[0]= R * cos(phi);
  x[1]= R * sin(phi);
  x[2]= z;
  staeckel_triaxial_coords(x,args[1],args[2],tau);
  for (k=0; k < 3; k++) F[k]= staeckel_triaxial_F(k,tau[k],dF+k,potentialArgs);
  // Phi = (s0-s1)/(lambda-nu) for the slopes s0 and s1 between the coordinates
  s0= staeckel_triaxial_slope(0,tau,F,potentialArgs);
  s1= staeckel_triaxial_slope(1,tau,F,potentialArgs);
  d0= tau[0] - tau[1];
  d1= tau[1] - tau[2];
  d2= tau[0] - tau[2];
  Phi= ( s0 - s1 ) / d2;
  dPhi[0]= ( ( dF[0] - s0 ) / d0 - Phi ) / d2;
  dPhi[1]= ( ( s0 - dF[1] ) / d0 - ( dF[1] - s1 ) / d1 ) / d2;
  dPhi[2]= ( Phi - ( s1 - dF[2] ) / d1 ) / d2;
  den[0]= d0 * d2;
  den[1]= -d0 * d1;
  den[2]= d1 * d2;
  for (i=0; i < 3; i++) {
    cache[3+i]= 0.;
    for (k=0; k < 3; k++)
      cache[3+i]+= dPhi[k] * 2. * x[i] * ( tau[k] - foci[(i+1)%3] )
	* ( tau[k] - foci[(i+2)%3] ) / den[k];
  }
  cache[0]= R;
  cache[1]= z;
  cache[2]= phi;
  return cache + 3;
}
// The divided differences F[tau_k,tau_k,tau_{k+1}] and F[tau_k,tau_{k+1},tau_{k+1}];
// for close coordinates weighted means of d^2F/dtau^2, without the cancellation
static void staeckel_triaxial_curvature(int k,double * tau,double * dF,double slope,
					double * out,
					struct potentialArg * potentialArgs){
  double focus= potentialArgs->args[1+k];
  double diff= tau[k] - tau[k+1];
  double d, at, d2F;
  int i, j;
  if ( diff >= NEAR * potentialArgs->args[1] ) {
    out[0]= ( dF[k] - slope ) / diff;
    out[1]= ( slope - dF[k+1] ) / diff;
    return;
  }
  out[0]= out[1]= 0.;
  for (i=k; i < k+2; i++) {
    d= tau[i] - focus;
    for (j=0; j < NGAUSS; j++) {
      at= focus + gaussx[j] * d;
      d2F= gaussw[j] * fabs(d) * staeckel_triaxial_d2F(i,at,potentialArgs);
      out[0]+= d2F * ( at - tau[k+1] ) / diff / diff;
      out[1]+= d2F * ( tau[k] - at ) / diff / diff;
    }
  }
}
// The second derivatives in (x,y,z), (xx,yy,zz,xy,xz,yz), kept for the others
static double * staeckel_triaxial_hessian(double R,double z,double phi,
					  struct potentialArg * potentialArgs){
  double * args= potentialArgs->args;
  double * cache= args + NCACHE2;
  double foci[3]= { args[1], args[2], 0. };
  static const int ind[6][2]= { {0,0}, {1,1}, {2,2}, {0,1}, {0,2}, {1,2} };
  double x[3], tau[3], F[3], dF[3], hF[3], den[3], dPhi[3], d2Phi[3][3];
  double prod[3][3], dtau[3][3], s[2], cl[2], cm[2];
  double d0, d1, d2, Phi, dlog;
  int i, j, k, l, n;
  if ( cache[0] == R && cache[1] == z && cache[2] == phi )
    return cache + 3;
  x[0]= R * cos(phi);
  x[1]= R * sin(phi);
  x[2]= z;
  staeckel_triaxial_coords(x,args[1],args[2],tau);
  for (k=0; k < 3; k++) {
    F[k]= staeckel_triaxial_F(k,tau[k],dF+k,potentialArgs);
    hF[k]= 0.5 * staeckel_triaxial_d2F(k,tau[k],potentialArgs);
  }
  // The potential is the divided difference F[lambda,mu,nu], and its derivatives are
  // those with repeated coordinates
  for (k=0; k < 2; k++) s[k]= staeckel_triaxial_slope(k,tau,F,potentialArgs);
  staeckel_triaxial_curvature(0,tau,dF,s[0],cl,potentialArgs);
  staeckel_triaxial_curvature(1,tau,dF,s[1],cm,potentialArgs);
  d0= tau[0] - tau[1];
  d1= tau[1] - tau[2];
  d2= tau[0] - tau[2];
  Phi= ( s[0] - s[1] ) / d2;
  dPhi[0]= ( cl[0] - Phi ) / d2;
  dPhi[1]= ( cl[1] - cm[0] ) / d2;
  dPhi[2]= ( Phi - cm[1] ) / d2;
  d2Phi[0][0]= 2. * ( ( hF[0] - cl[0] ) / d0 - dPhi[0] ) / d2;
  d2Phi[1][1]= 2. * ( ( cl[1] - hF[1] ) / d0 - ( hF[1] - cm[0] ) / d1 ) / d2;
  d2Phi[2][2]= 2. * ( dPhi[2] - ( cm[1] - hF[2] ) / d1 ) / d2;
  d2Phi[0][1]= d2Phi[1][0]= ( ( cl[0] - cl[1] ) / d0 - dPhi[1] ) / d2;
  d2Phi[1][2]= d2Phi[2][1]= ( dPhi[1] - ( cm[0] - cm[1] ) / d1 ) / d2;
  d2Phi[0][2]= d2Phi[2][0]= ( dPhi[0] - dPhi[2] ) / d2;
  // dtau_k/dx_i, from its product form
  den[0]= d0 * d2;
  den[1]= -d0 * d1;
  den[2]= d1 * d2;
  for (k=0; k < 3; k++)
    for (i=0; i < 3; i++) {
      prod[k][i]= ( tau[k] - foci[(i+1)%3] ) * ( tau[k] - foci[(i+2)%3] );
      dtau[k][i]= 2. * x[i] * prod[k][i] / den[k];
    }
  for (n=0; n < 6; n++) {
    i= ind[n][0];
    j= ind[n][1];
    cache[3+n]= 0.;
    for (k=0; k < 3; k++) {
      dlog= 0.;
      for (l=0; l < 3; l++) {
	cache[3+n]+= d2Phi[k][l] * dtau[k][i] * dtau[l][j];
	if ( l != k ) dlog-= ( dtau[k][j] - dtau[l][j] ) / ( tau[k] - tau[l] );
      }
      // and the derivatives of dtau_k/dx_i
      cache[3+n]+= dPhi[k]
	* ( ( i == j ? 2. * prod[k][i] / den[k] : 0. ) + dtau[k][i] * dlog
	    + 2. * x[i] * ( 2. * tau[k] - foci[(i+1)%3] - foci[(i+2)%3] )
	    * dtau[k][j] / den[k] );
    }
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
double TriaxialStaeckelWrapperPotentialR2deriv(double R,double z,double phi,
					       double t,
					       struct potentialArg * potentialArgs){
  double * h= staeckel_triaxial_hessian(R,z,phi,potentialArgs);
  double c= cos(phi), s= sin(phi);
  return potentialArgs->args[0] * ( c * c * h[0] + s * s * h[1] + 2. * c * s * h[3] );
}
double TriaxialStaeckelWrapperPotentialz2deriv(double R,double z,double phi,
					       double t,
					       struct potentialArg * potentialArgs){
  return potentialArgs->args[0]
    * staeckel_triaxial_hessian(R,z,phi,potentialArgs)[2];
}
double TriaxialStaeckelWrapperPotentialRzderiv(double R,double z,double phi,
					       double t,
					       struct potentialArg * potentialArgs){
  double * h= staeckel_triaxial_hessian(R,z,phi,potentialArgs);
  return potentialArgs->args[0] * ( cos(phi) * h[4] + sin(phi) * h[5] );
}
double TriaxialStaeckelWrapperPotentialphi2deriv(double R,double z,double phi,
						 double t,
						 struct potentialArg * potentialArgs){
  double * h= staeckel_triaxial_hessian(R,z,phi,potentialArgs);
  double * grad= staeckel_triaxial_gradient(R,z,phi,potentialArgs);
  double c= cos(phi), s= sin(phi);
  return potentialArgs->args[0] * R
    * ( R * ( s * s * h[0] + c * c * h[1] - 2. * c * s * h[3] )
	- c * grad[0] - s * grad[1] );
}
double TriaxialStaeckelWrapperPotentialRphideriv(double R,double z,double phi,
						 double t,
						 struct potentialArg * potentialArgs){
  double * h= staeckel_triaxial_hessian(R,z,phi,potentialArgs);
  double * grad= staeckel_triaxial_gradient(R,z,phi,potentialArgs);
  double c= cos(phi), s= sin(phi);
  return potentialArgs->args[0]
    * ( R * ( c * s * ( h[1] - h[0] ) + ( c * c - s * s ) * h[3] )
	- s * grad[0] + c * grad[1] );
}
double TriaxialStaeckelWrapperPotentialzphideriv(double R,double z,double phi,
						 double t,
						 struct potentialArg * potentialArgs){
  double * h= staeckel_triaxial_hessian(R,z,phi,potentialArgs);
  return potentialArgs->args[0] * R * ( cos(phi) * h[5] - sin(phi) * h[4] );
}
