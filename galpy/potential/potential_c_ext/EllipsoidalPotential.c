#include <stdbool.h>
#include <math.h>
#include <bovy_coords.h>
#include <galpy_potentials.h>
//General routines for EllipsoidalPotentials
// When the density is zero beyond m^2 = mcut2 (0: no cutoff), scale the position
// such that the integrals only cover the range that contributes; see
// EllipsoidalPotential._scale_to_cutoff in Python. Returns the scale factor
static inline double scale_to_cutoff(double mcut2,
				     double * x, double * y, double * z,
				     double * b2, double * c2){
  double r2= *x * *x + *y * *y + *z * *z;
  double q2= fmax(1.,fmax(*b2,*c2));
  if ( mcut2 == 0. || r2 <= q2 * mcut2 )
    return 1.;
  double f2= mcut2 / ( r2 - ( q2 - 1. ) * mcut2 );
  double f= sqrt ( f2 );
  *x*= f;
  *y*= f;
  *z*= f;
  *b2= 1. + ( *b2 - 1. ) * f2;
  *c2= 1. + ( *c2 - 1. ) * f2;
  return f;
}
// The integration weights include 1/sqrt([1+(b2-1)s^2][1+(c2-1)s^2]) for the
// unscaled axis ratios b2 and c2: factor that corrects this for the scaled ones
static inline double scaled_weight(double s,double b2,double c2,
				   double b2f,double c2f){
  double s2= s * s;
  return sqrt ( ( 1. + ( b2 - 1. ) * s2 ) * ( 1. + ( c2 - 1. ) * s2 )
		/ ( 1. + ( b2f - 1. ) * s2 ) / ( 1. + ( c2f - 1. ) * s2 ) );
}
// 1/(1+t), 1/(b2+t), and 1/(c2+t) with t = 1/s^2 - 1, with fewer divisions
static inline void inverse_axes(double s,double b2,double c2,
				double * it1,double * itb,double * itc){
  double s2= s * s;
  *it1= s2;
  *itb= s2 / ( 1. + ( b2 - 1. ) * s2 );
  *itc= s2 / ( 1. + ( c2 - 1. ) * s2 );
}
double EllipsoidalPotentialEval(double R,double z, double phi,
				double t,
				struct potentialArg * potentialArgs){
  int ii;
  double it1, itb, itc;
  //Get args
  double * args= potentialArgs->args;
  double amp= *args;
  double * ellipargs= args + 17 + (int) *(args+16); // *(args+16) = num. arguments psi
  double b2= *ellipargs++;
  double c2= *ellipargs++;
  bool aligned= (bool) *ellipargs++;
  double * rot= ellipargs;
  ellipargs+= 9;
  int glorder= (int) *ellipargs++;
  double * glx= ellipargs;
  double * glw= ellipargs + glorder;
  //Calculate potential
  double x, y;
  double out= 0.;
  cyl_to_rect(R,phi,&x,&y);
  if ( !aligned )
    rotate(&x,&y,&z,rot);
  double b2in= b2, c2in= c2;
  double f= scale_to_cutoff(*(glw+glorder),&x,&y,&z,&b2,&c2);
  double w= f;
  for (ii=0; ii < glorder; ii++) {
    inverse_axes(*(glx+ii),b2,c2,&it1,&itb,&itc);
    if ( f < 1. )
      w= f * scaled_weight(*(glx+ii),b2in,c2in,b2,c2);
    out+= w * *(glw+ii) * potentialArgs->psi ( sqrt ( x * x * it1 + y * y * itb
						      + z * z * itc ),
					       args+17);
  }
  return -0.5 * amp * out;
}
void EllipsoidalPotentialxyzforces_xyz(double (*dens)(double m,
						      double * args),
				       double x,double y, double z,
				       double * Fx, double * Fy,
				       double * Fz,double * args){
  int ii;
  double it1, itb, itc;
  double td;
  //Get args
  double * ellipargs= args + 17 + (int) *(args+16); // *(args+16) = num. arguments dens
  double b2= *ellipargs++;
  double c2= *ellipargs++;
  bool aligned= (bool) *ellipargs++;
  double * rot= ellipargs;
  ellipargs+= 9;
  int glorder= (int) *ellipargs++;
  double * glx= ellipargs;
  double * glw= ellipargs + glorder;
  //Setup caching
  *(args + 1)= x;
  *(args + 2)= y;
  *(args + 3)= z;
  if ( !aligned )
    rotate(&x,&y,&z,rot);
  *Fx= 0.;
  *Fy= 0.;
  *Fz= 0.;
  double b2in= b2, c2in= c2;
  double f= scale_to_cutoff(*(glw+glorder),&x,&y,&z,&b2,&c2);
  double w= f * f;
  for (ii=0; ii < glorder; ii++) {
    inverse_axes(*(glx+ii),b2,c2,&it1,&itb,&itc);
    if ( f < 1. )
      w= f * f * scaled_weight(*(glx+ii),b2in,c2in,b2,c2);
    td= w * *(glw+ii) * dens( sqrt ( x * x * it1 + y * y * itb + z * z * itc ),
			      args+17);
    *Fx+= td * x * it1;
    *Fy+= td * y * itb;
    *Fz+= td * z * itc;
  }
  if ( !aligned )
    rotate_force(Fx,Fy,Fz,rot);
  *(args + 4)= *Fx;
  *(args + 5)= *Fy;
  *(args + 6)= *Fz;
}
// Load the cached Cartesian forces (Fx,Fy,Fz) for (x,y,z), recomputing on a cache
// miss. Single accessor for the shared (args+1..6) force cache, used by the three
// cylindrical force methods below AND by the 3D Hessian phi2deriv/Rphideriv. The
// first force evaluation at each new point misses (and computes); subsequent ones
// at the same point hit -- so both branches are genuinely exercised (no LCOV_EXCL
// needed, and no duplicated inline cache-check). Defined below.
static inline void EllipsoidalPotential_get_forces(struct potentialArg *,
						   double, double, double,
						   double *, double *, double *);
double EllipsoidalPotentialRforce(double R,double z, double phi,
				  double t,
				  struct potentialArg * potentialArgs){
  double amp= *potentialArgs->args;
  double x, y, Fx, Fy, Fz;
  cyl_to_rect(R,phi,&x,&y);
  EllipsoidalPotential_get_forces(potentialArgs,x,y,z,&Fx,&Fy,&Fz);
  return amp * ( cos ( phi ) * Fx + sin( phi ) * Fy );
}
double EllipsoidalPotentialphitorque(double R,double z, double phi,
				    double t,
				    struct potentialArg * potentialArgs){
  double amp= *potentialArgs->args;
  double x, y, Fx, Fy, Fz;
  cyl_to_rect(R,phi,&x,&y);
  EllipsoidalPotential_get_forces(potentialArgs,x,y,z,&Fx,&Fy,&Fz);
  return amp * R * ( -sin ( phi ) * Fx + cos( phi ) * Fy );
}
double EllipsoidalPotentialzforce(double R,double z, double phi,
				  double t,
				  struct potentialArg * potentialArgs){
  double amp= *potentialArgs->args;
  double x, y, Fx, Fy, Fz;
  cyl_to_rect(R,phi,&x,&y);
  EllipsoidalPotential_get_forces(potentialArgs,x,y,z,&Fx,&Fy,&Fz);
  return amp * Fz;
}

double EllipsoidalPotentialPlanarRforce(double R,double phi,double t,
					struct potentialArg * potentialArgs){
  return EllipsoidalPotentialRforce(R,0.,phi,t,potentialArgs);
}
double EllipsoidalPotentialPlanarphitorque(double R,double phi,double t,
					  struct potentialArg * potentialArgs){
  return EllipsoidalPotentialphitorque(R,0.,phi,t,potentialArgs);
}
double EllipsoidalPotentialDens(double R,double z, double phi,
				double t,
				struct potentialArg * potentialArgs){
  //Get args
  double * args= potentialArgs->args;
  double amp= *args;
  double * ellipargs= args + 17 + (int) *(args+16); // *(args+16) = num. arguments psi
  double b2= *ellipargs++;
  double c2= *ellipargs++;
  bool aligned= (bool) *ellipargs++;
  double * rot= ellipargs;
  ellipargs+= 9;
  //Calculate density
  double x, y;
  cyl_to_rect(R,phi,&x,&y);
  if ( !aligned )
    rotate(&x,&y,&z,rot);
  return amp * potentialArgs->mdens ( sqrt (x * x + y * y / b2 + z * z / c2 ),
				     args+17);
}

// Helper function to compute all second derivatives in xyz coordinates and cache them
void EllipsoidalPotential_2ndderiv_xyz_all(double (*dens)(double m, double * args),
					   double (*densDeriv)(double m, double * args),
					   double x, double y, double z,
					   double b2, double c2,
					   int glorder, double * glx, double * glw,
					   double * args,
					   double * phixx, double * phixy, double * phixz,
					   double * phiyy, double * phiyz, double * phizz) {
  int ii;
  double s, m;
  double it1, itb, itc;
  double dens_val, densDeriv_over_m;
  double x_t1, y_t2, z_t3;

  // Initialize output variables directly
  *phixx = 0.;
  *phixy = 0.;
  *phixz = 0.;
  *phiyy = 0.;
  *phiyz = 0.;
  *phizz = 0.;

  // Cache the position for second derivatives
  *(args + 7) = x;
  *(args + 8) = y;
  *(args + 9) = z;

  double b2in= b2, c2in= c2;
  double f= scale_to_cutoff(*(glw+glorder),&x,&y,&z,&b2,&c2);
  double w= f * f * f;

  // Pre-compute x^2, y^2, z^2 outside the loop
  double x2 = x * x;
  double y2 = y * y;
  double z2 = z * z;

  for (ii = 0; ii < glorder; ii++) {
    s = *(glx + ii);
    inverse_axes(s, b2, c2, &it1, &itb, &itc);

    // Calculate m
    m = sqrt(x2 * it1 + y2 * itb + z2 * itc);

    // Compute dens and densDeriv once per iteration
    // Multiply with glw immediately
    if ( f < 1. )
      w= f * f * f * scaled_weight(s,b2in,c2in,b2,c2);
    dens_val = w * *(glw + ii) * dens(m, args+17);
    densDeriv_over_m = w * *(glw + ii) * densDeriv(m, args+17) / m;

    // Pre-compute x/(1+t), y/(b2+t), z/(c2+t) for reuse
    x_t1 = x * it1;
    y_t2 = y * itb;
    z_t3 = z * itc;

    // Calculate all 6 unique second derivatives
    // Note: glw already includes the -4*pi*b*c / sqrt(...) factor from Python glue code
    // The negative sign is for forces; for second derivatives we need positive, so we subtract
    // (which negates the negative sign in glw)

    // d^2phi/dx^2
    *phixx -= densDeriv_over_m * x_t1 * x_t1 + dens_val * it1;

    // d^2phi/dxdy
    *phixy -= densDeriv_over_m * x_t1 * y_t2;

    // d^2phi/dxdz
    *phixz -= densDeriv_over_m * x_t1 * z_t3;

    // d^2phi/dy^2
    *phiyy -= densDeriv_over_m * y_t2 * y_t2 + dens_val * itb;

    // d^2phi/dydz
    *phiyz -= densDeriv_over_m * y_t2 * z_t3;

    // d^2phi/dz^2
    *phizz -= densDeriv_over_m * z_t3 * z_t3 + dens_val * itc;
  }

  // Cache the results for second derivatives
  *(args + 10) = *phixx;
  *(args + 11) = *phixy;
  *(args + 12) = *phixz;
  *(args + 13) = *phiyy;
  *(args + 14) = *phiyz;
  *(args + 15) = *phizz;
}


double EllipsoidalPotentialPlanarR2deriv(double R, double phi, double t,
					 struct potentialArg * potentialArgs) {
  double * args = potentialArgs->args;
  double amp = *args;
  // Get caching args for second derivatives: x2,y2,z2 at indices 7,8,9
  double cached_x = *(args + 7);
  double cached_y = *(args + 8);
  double cached_z = *(args + 9);
  double * ellipargs = args + 17 + (int) *(args+16);
  double b2 = *ellipargs++;
  double c2 = *ellipargs++;
  bool aligned = (bool) *ellipargs++;
  double * rot = ellipargs;
  ellipargs += 9;
  int glorder = (int) *ellipargs++;
  double * glx = ellipargs;
  double * glw = ellipargs + glorder;

  // Convert to Cartesian (z=0 for planar)
  double x, y, z = 0.;
  cyl_to_rect(R, phi, &x, &y);

  // Get second derivatives in xyz coordinates (with caching)
  // Only extract the ones we need for R2deriv: phixx, phixy, phiyy
  double phixx, phixy, phiyy;
  if (x == cached_x && y == cached_y && z == cached_z) {
    phixx = *(args + 10);
    phixy = *(args + 11);
    phiyy = *(args + 13);
  } else {
    double phixz, phiyz, phizz;
    EllipsoidalPotential_2ndderiv_xyz_all(potentialArgs->mdens,
					  potentialArgs->mdensDeriv,
					  x, y, z, b2, c2,
					  glorder, glx, glw, args,
					  &phixx, &phixy, &phixz,
					  &phiyy, &phiyz, &phizz);
  }

  // Transform to cylindrical: d^2phi/dR^2
  double cosphi = cos(phi);
  double sinphi = sin(phi);

  return amp * (cosphi * cosphi * phixx + sinphi * sinphi * phiyy +
		2. * cosphi * sinphi * phixy);
}

double EllipsoidalPotentialPlanarphi2deriv(double R, double phi, double t,
					   struct potentialArg * potentialArgs) {
  double * args = potentialArgs->args;
  double amp = *args;
  // Get caching args for forces: x,y,z at indices 1,2,3
  double cached_x_force = *(args + 1);
  double cached_y_force = *(args + 2);
  double cached_z_force = *(args + 3);
  // Get caching args for second derivatives: x2,y2,z2 at indices 7,8,9
  double cached_x_deriv = *(args + 7);
  double cached_y_deriv = *(args + 8);
  double cached_z_deriv = *(args + 9);
  double * ellipargs = args + 17 + (int) *(args+16);
  double b2 = *ellipargs++;
  double c2 = *ellipargs++;
  bool aligned = (bool) *ellipargs++;
  double * rot = ellipargs;
  ellipargs += 9;
  int glorder = (int) *ellipargs++;
  double * glx = ellipargs;
  double * glw = ellipargs + glorder;

  // Convert to Cartesian (z=0 for planar)
  double x, y, z = 0.;
  cyl_to_rect(R, phi, &x, &y);

  // Get forces in xyz coordinates (with caching)
  // Only extract Fx and Fy (needed for this function)
  double Fx, Fy;
  if (x == cached_x_force && y == cached_y_force && z == cached_z_force) {
    Fx = *(args + 4);
    Fy = *(args + 5);
  } else {
    // LCOV_EXCL_START
    double Fz;
    EllipsoidalPotentialxyzforces_xyz(potentialArgs->mdens, x, y, z, &Fx, &Fy, &Fz, args);
    // LCOV_EXCL_STOP
  }

  // Get second derivatives in xyz coordinates (with caching)
  // Only extract the ones we need for phi2deriv: phixx, phixy, phiyy
  double phixx, phixy, phiyy;
  if (x == cached_x_deriv && y == cached_y_deriv && z == cached_z_deriv) {
    phixx = *(args + 10);
    phixy = *(args + 11);
    phiyy = *(args + 13);
  } else {
    // LCOV_EXCL_START
    double phixz, phiyz, phizz;
    EllipsoidalPotential_2ndderiv_xyz_all(potentialArgs->mdens,
					  potentialArgs->mdensDeriv,
					  x, y, z, b2, c2,
					  glorder, glx, glw, args,
					  &phixx, &phixy, &phixz,
					  &phiyy, &phiyz, &phizz);
    // LCOV_EXCL_STOP
  }

  // Transform to cylindrical: d^2phi/dphi^2
  double cosphi = cos(phi);
  double sinphi = sin(phi);

  return amp * (R * R * (sinphi * sinphi * phixx + cosphi * cosphi * phiyy -
			 2. * cosphi * sinphi * phixy) +
		R * (cosphi * Fx + sinphi * Fy));
}

double EllipsoidalPotentialPlanarRphideriv(double R, double phi, double t,
					   struct potentialArg * potentialArgs) {
  double * args = potentialArgs->args;
  double amp = *args;
  // Get caching args for forces: x,y,z at indices 1,2,3
  double cached_x_force = *(args + 1);
  double cached_y_force = *(args + 2);
  double cached_z_force = *(args + 3);
  // Get caching args for second derivatives: x2,y2,z2 at indices 7,8,9
  double cached_x_deriv = *(args + 7);
  double cached_y_deriv = *(args + 8);
  double cached_z_deriv = *(args + 9);
  double * ellipargs = args + 17 + (int) *(args+16);
  double b2 = *ellipargs++;
  double c2 = *ellipargs++;
  bool aligned = (bool) *ellipargs++;
  double * rot = ellipargs;
  ellipargs += 9;
  int glorder = (int) *ellipargs++;
  double * glx = ellipargs;
  double * glw = ellipargs + glorder;

  // Convert to Cartesian (z=0 for planar)
  double x, y, z = 0.;
  cyl_to_rect(R, phi, &x, &y);

  // Get forces in xyz coordinates (with caching)
  // Only extract Fx and Fy (needed for this function)
  double Fx, Fy;
  if (x == cached_x_force && y == cached_y_force && z == cached_z_force) {
    Fx = *(args + 4);
    Fy = *(args + 5);
  } else {
    // LCOV_EXCL_START
    double Fz;
    EllipsoidalPotentialxyzforces_xyz(potentialArgs->mdens, x, y, z, &Fx, &Fy, &Fz, args);
    // LCOV_EXCL_STOP
  }

  // Get second derivatives in xyz coordinates (with caching)
  // Only extract the ones we need for Rphideriv: phixx, phixy, phiyy
  double phixx, phixy, phiyy;
  if (x == cached_x_deriv && y == cached_y_deriv && z == cached_z_deriv) {
    phixx = *(args + 10);
    phixy = *(args + 11);
    phiyy = *(args + 13);
  } else {
    // LCOV_EXCL_START
    double phixz, phiyz, phizz;
    EllipsoidalPotential_2ndderiv_xyz_all(potentialArgs->mdens,
					  potentialArgs->mdensDeriv,
					  x, y, z, b2, c2,
					  glorder, glx, glw, args,
					  &phixx, &phixy, &phixz,
					  &phiyy, &phiyz, &phizz);
    // LCOV_EXCL_STOP
  }

  // Transform to cylindrical: d^2phi/dRdphi
  double cosphi = cos(phi);
  double sinphi = sin(phi);
  double cos2phi = cos(2. * phi);

  return amp * (R * (cosphi * sinphi * (phiyy - phixx) + cos2phi * phixy) +
		sinphi * Fx - cosphi * Fy);
}

// ---------------------------------------------------------------------------
// Full-3D cylindrical Hessian for the 3D variational equations
// (integrate_dxdv). These port the Python reference
// EllipsoidalPotential._R2deriv / _z2deriv / _Rzderiv / _phi2deriv /
// _Rphideriv / _phizderiv: the analytic Cartesian Hessian (phixx, phixy,
// phixz, phiyy, phiyz, phizz) from the Gauss-Legendre angle integral, rotated
// into cylindrical coordinates. As in the Python implementation, these assume
// the aligned frame (the Python code raises NotImplementedError otherwise).
// ---------------------------------------------------------------------------

// Internal helper: load all six cached Cartesian Hessian components (computing
// + caching them via EllipsoidalPotential_2ndderiv_xyz_all on a cache miss).
static inline void EllipsoidalPotential_get_2ndderiv(struct potentialArg * potentialArgs,
						     double x, double y, double z,
						     double * phixx, double * phixy,
						     double * phixz, double * phiyy,
						     double * phiyz, double * phizz) {
  double * args = potentialArgs->args;
  double cached_x = *(args + 7);
  double cached_y = *(args + 8);
  double cached_z = *(args + 9);
  if (x == cached_x && y == cached_y && z == cached_z) {
    *phixx = *(args + 10);
    *phixy = *(args + 11);
    *phixz = *(args + 12);
    *phiyy = *(args + 13);
    *phiyz = *(args + 14);
    *phizz = *(args + 15);
  } else {
    double * ellipargs = args + 17 + (int) *(args+16);
    double b2 = *ellipargs++;
    double c2 = *ellipargs++;
    ellipargs++; // aligned
    ellipargs += 9; // rot
    int glorder = (int) *ellipargs++;
    double * glx = ellipargs;
    double * glw = ellipargs + glorder;
    EllipsoidalPotential_2ndderiv_xyz_all(potentialArgs->mdens,
					  potentialArgs->mdensDeriv,
					  x, y, z, b2, c2,
					  glorder, glx, glw, args,
					  phixx, phixy, phixz,
					  phiyy, phiyz, phizz);
  }
}

// Internal helper: load the cached Cartesian forces (Fx,Fy,Fz), recomputing on
// a cache miss.
static inline void EllipsoidalPotential_get_forces(struct potentialArg * potentialArgs,
						   double x, double y, double z,
						   double * Fx, double * Fy,
						   double * Fz) {
  double * args = potentialArgs->args;
  double cached_x = *(args + 1);
  double cached_y = *(args + 2);
  double cached_z = *(args + 3);
  if (x == cached_x && y == cached_y && z == cached_z) {
    *Fx = *(args + 4);
    *Fy = *(args + 5);
    *Fz = *(args + 6);
  } else {
    EllipsoidalPotentialxyzforces_xyz(potentialArgs->mdens, x, y, z,
				      Fx, Fy, Fz, args);
  }
}

double EllipsoidalPotentialR2deriv(double R, double z, double phi, double t,
				   struct potentialArg * potentialArgs) {
  double amp = *potentialArgs->args;
  double x, y;
  cyl_to_rect(R, phi, &x, &y);
  double phixx, phixy, phixz, phiyy, phiyz, phizz;
  EllipsoidalPotential_get_2ndderiv(potentialArgs, x, y, z,
				    &phixx, &phixy, &phixz,
				    &phiyy, &phiyz, &phizz);
  double cosphi = cos(phi);
  double sinphi = sin(phi);
  return amp * (cosphi * cosphi * phixx + sinphi * sinphi * phiyy +
		2. * cosphi * sinphi * phixy);
}

double EllipsoidalPotentialz2deriv(double R, double z, double phi, double t,
				   struct potentialArg * potentialArgs) {
  double amp = *potentialArgs->args;
  double x, y;
  cyl_to_rect(R, phi, &x, &y);
  double phixx, phixy, phixz, phiyy, phiyz, phizz;
  EllipsoidalPotential_get_2ndderiv(potentialArgs, x, y, z,
				    &phixx, &phixy, &phixz,
				    &phiyy, &phiyz, &phizz);
  return amp * phizz;
}

double EllipsoidalPotentialRzderiv(double R, double z, double phi, double t,
				   struct potentialArg * potentialArgs) {
  double amp = *potentialArgs->args;
  double x, y;
  cyl_to_rect(R, phi, &x, &y);
  double phixx, phixy, phixz, phiyy, phiyz, phizz;
  EllipsoidalPotential_get_2ndderiv(potentialArgs, x, y, z,
				    &phixx, &phixy, &phixz,
				    &phiyy, &phiyz, &phizz);
  double cosphi = cos(phi);
  double sinphi = sin(phi);
  return amp * (cosphi * phixz + sinphi * phiyz);
}

double EllipsoidalPotentialphi2deriv(double R, double z, double phi, double t,
				     struct potentialArg * potentialArgs) {
  double amp = *potentialArgs->args;
  double x, y;
  cyl_to_rect(R, phi, &x, &y);
  double Fx, Fy, Fz;
  EllipsoidalPotential_get_forces(potentialArgs, x, y, z, &Fx, &Fy, &Fz);
  double phixx, phixy, phixz, phiyy, phiyz, phizz;
  EllipsoidalPotential_get_2ndderiv(potentialArgs, x, y, z,
				    &phixx, &phixy, &phixz,
				    &phiyy, &phiyz, &phizz);
  double cosphi = cos(phi);
  double sinphi = sin(phi);
  return amp * (R * R * (sinphi * sinphi * phixx + cosphi * cosphi * phiyy -
			 2. * cosphi * sinphi * phixy) +
		R * (cosphi * Fx + sinphi * Fy));
}

double EllipsoidalPotentialRphideriv(double R, double z, double phi, double t,
				     struct potentialArg * potentialArgs) {
  double amp = *potentialArgs->args;
  double x, y;
  cyl_to_rect(R, phi, &x, &y);
  double Fx, Fy, Fz;
  EllipsoidalPotential_get_forces(potentialArgs, x, y, z, &Fx, &Fy, &Fz);
  double phixx, phixy, phixz, phiyy, phiyz, phizz;
  EllipsoidalPotential_get_2ndderiv(potentialArgs, x, y, z,
				    &phixx, &phixy, &phixz,
				    &phiyy, &phiyz, &phizz);
  double cosphi = cos(phi);
  double sinphi = sin(phi);
  double cos2phi = cos(2. * phi);
  return amp * (R * (cosphi * sinphi * (phiyy - phixx) + cos2phi * phixy) +
		sinphi * Fx - cosphi * Fy);
}

double EllipsoidalPotentialzphideriv(double R, double z, double phi, double t,
				     struct potentialArg * potentialArgs) {
  double amp = *potentialArgs->args;
  double x, y;
  cyl_to_rect(R, phi, &x, &y);
  double phixx, phixy, phixz, phiyy, phiyz, phizz;
  EllipsoidalPotential_get_2ndderiv(potentialArgs, x, y, z,
				    &phixx, &phixy, &phixz,
				    &phiyy, &phiyz, &phizz);
  double cosphi = cos(phi);
  double sinphi = sin(phi);
  // d^2phi/dz/dphi = R * (cosphi * phiyz - sinphi * phixz)
  return amp * R * (cosphi * phiyz - sinphi * phixz);
}
