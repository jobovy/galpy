/* C implementations of galpy potentials */
/*
  Structure declarations
*/
#ifndef __GALPY_POTENTIALS_H__
#define __GALPY_POTENTIALS_H__
#ifdef __cplusplus
extern "C" {
#endif
#include <stdbool.h>
#include <math.h>
#include <gsl/gsl_sf_expint.h>
#include <gsl/gsl_sf_gamma.h>
#include <interp_2d.h>
#ifndef M_1_PI
#define M_1_PI 0.31830988618379069122
#endif
typedef double (**tfuncs_type_arr)(double t); // array of functions of time
// GSL special functions with the values GSL <= 2.8 gives where GSL >= 2.9
// reports an error (which aborts with GSL's default error handler): NaN for
// NaN (and for Ci, infinite) arguments, and 0 where the upper incomplete
// gamma function Gamma(a,x) underflows below ~1e-304 (Gamma(a,x) ~ x^(a-1)
// e^-x x/(x-a+1) there)
static inline double galpy_gamma_inc(double a, double x){
  if ( isnan(x) )
    return x;
  if ( x > a + 1. && ( a - 1. ) * log(x) - x + log(x / (x - a + 1.)) < -700. )
    return 0.;
  return gsl_sf_gamma_inc(a, x);
}
static inline double galpy_gamma_inc_P(double a, double x){
  return isnan(x) ? x : gsl_sf_gamma_inc_P(a, x);
}
static inline double galpy_Ci(double x){
  return isfinite(x) ? gsl_sf_Ci(x) : x - x;
}
struct potentialArg{
  double (*potentialEval)(double R, double Z, double phi, double t,
			  struct potentialArg *);
  double (*Rforce)(double R, double Z, double phi, double t,
		   struct potentialArg *);
  double (*zforce)(double R, double Z, double phi, double t,
		   struct potentialArg *);
  double (*phitorque)(double R, double Z, double phi, double t,
		     struct potentialArg *);
  double (*planarRforce)(double R,double phi, double t,
			 struct potentialArg *);
  double (*planarphitorque)(double R,double phi, double t,
			   struct potentialArg *);
  double (*R2deriv)(double R,double Z,double phi, double t,
		    struct potentialArg *);
  double (*phi2deriv)(double R,double Z,double phi, double t,
		      struct potentialArg *);
  double (*Rphideriv)(double R,double Z,double phi, double t,
		      struct potentialArg *);
  // Remaining full-3D second derivatives, for the 3D variational equations
  double (*z2deriv)(double R,double Z,double phi, double t,
		    struct potentialArg *);
  double (*Rzderiv)(double R,double Z,double phi, double t,
		    struct potentialArg *);
  double (*zphideriv)(double R,double Z,double phi, double t,
		      struct potentialArg *);
  double (*planarR2deriv)(double R,double phi, double t,
			  struct potentialArg *);
  double (*planarphi2deriv)(double R,double phi, double t,
			    struct potentialArg *);
  double (*planarRphideriv)(double R,double phi, double t,
			    struct potentialArg *);
  double (*linearForce)(double x, double t,
			 struct potentialArg *);
  // Linear (1D) potential second derivative d^2 Phi / dx^2, for the 1D
  // variational (dxdv) equations; the RHS applies the sign to get the force
  // gradient K = dF/dx = -d^2 Phi / dx^2.
  double (*linear2deriv)(double x, double t,
			 struct potentialArg *);
  double (*dens)(double R, double Z, double phi, double t,
		 struct potentialArg *);
  // For forces that require velocity input (e.g., dynam fric)
  bool requiresVelocity;
  double (*RforceVelocity)(double R, double Z, double phi, double t,
			    struct potentialArg *,double,double,double);
  double (*zforceVelocity)(double R, double Z, double phi, double t,
			   struct potentialArg *,double,double,double);
  double (*phitorqueVelocity)(double R, double Z, double phi, double t,
			     struct potentialArg *,double,double,double);
  double (*planarRforceVelocity)(double R,double phi, double t,
			 struct potentialArg *,double,double);
  double (*planarphitorqueVelocity)(double R,double phi, double t,
			   struct potentialArg *,double,double);
  // Rectangular Jacobian of a velocity-dependent (DissipativeForce) force,
  // for the 3D variational equations: fills the row-major 3x3 blocks
  // jac_x = d(Fx,Fy,Fz)/d(x,y,z) and jac_v = d(Fx,Fy,Fz)/d(vx,vy,vz) at
  // q=(x,y,z,vx,vy,vz). NULL for conservative potentials and for dissipative
  // forces without a wired C Jacobian (NULL-initialized in init_potentialArgs).
  void (*RectDissipativeForceJacobian)(double t, double *q, double *jac_x,
				       double *jac_v, struct potentialArg *);

  int nargs;
  double * args;
  // To allow 1D interpolation for an arbitrary number of splines
  int nspline1d;
  gsl_interp_accel ** acc1d;
  gsl_spline ** spline1d;
  // 2D interpolation
  interp_2d * i2d;
  gsl_interp_accel * accx;
  gsl_interp_accel * accy;
  interp_2d * i2drforce;
  gsl_interp_accel * accxrforce;
  gsl_interp_accel * accyrforce;
  interp_2d * i2dzforce;
  gsl_interp_accel * accxzforce;
  gsl_interp_accel * accyzforce;
  // 2D-interpolated 2nd derivatives (interpRZPotential's full 3D Hessian for
  // the 3D variational equations); precomputed exact-2nd-derivative grids
  // interpolated just like the forces
  interp_2d * i2dr2deriv;
  gsl_interp_accel * accxr2deriv;
  gsl_interp_accel * accyr2deriv;
  interp_2d * i2dz2deriv;
  gsl_interp_accel * accxz2deriv;
  gsl_interp_accel * accyz2deriv;
  interp_2d * i2drzderiv;
  gsl_interp_accel * accxrzderiv;
  gsl_interp_accel * accyrzderiv;
  // To allow an arbitrary number of functions of time
  int ntfuncs;
  tfuncs_type_arr tfuncs; // see typedef above
  // Wrappers
  int nwrapped;
  struct potentialArg * wrappedPotentialArg;
  // For EllipsoidalPotentials
  double (*psi)(double m,double * args);
  double (*mdens)(double m,double * args);
  double (*mdensDeriv)(double m,double * args);
  // For SphericalPotentials
  double (*revaluate)(double r,double t,struct potentialArg *);
  double (*rforce)(double r,double t,struct potentialArg *);
  double (*r2deriv)(double r,double t,struct potentialArg *);
  double (*rdens)(double r,double t,struct potentialArg *);
  // Potential-specific pre-computed data and workspace
  void *pot_data;
  void (*free_pot_data)(void *);
};
/*
  Function declarations
*/
//Dealing with potentialArg
void init_potentialArgs(int,struct potentialArg *);
void free_potentialArgs(int,struct potentialArg *);
//Potential and force evaluation
double evaluatePotentials(double,double,int, struct potentialArg *);
// Hack to allow optional velocity for dissipative forces
// https://stackoverflow.com/a/52610204/10195320
// Reason to use ##__VA_ARGS__ is that when no optional velocity is supplied,
// there is a comma left in the argument list and ## absorbs that for gcc/icc
// MSVC supposedly does this automatically for regular __VA_ARGS__, at least
// for now, but I can't get this to work locally or on AppVeyor
// https://docs.microsoft.com/en-us/cpp/preprocessor/preprocessor-experimental-overview?view=vs-2019#comma-elision-in-variadic-macros
// Therefore, I use an alternative where all arguments are variadic, such
// that there should always be many. Final subtlety is that we have to define
// the EXPAND macro to expand the __VA_ARGS__ into multiple arguments,
// otherwise it's treated as a single argument in the next function call
// (e.g., CALCRFORCE would get R = __VA_ARGS = R,Z,phi,...)
#ifdef _MSC_VER
#define EXPAND(x) x
#define calcRforce(...)   EXPAND(CALCRFORCE(__VA_ARGS__,1,0.,0.,0.))
#define calczforce(...)   EXPAND(CALCZFORCE(__VA_ARGS__,1,0.,0.,0.))
#define calcphitorque(...) EXPAND(CALCPHITORQUE(__VA_ARGS__,1,0.,0.,0.))
#else
#define calcRforce(R,Z,phi,t,nargs,potentialArgs,...) CALCRFORCE(R,Z,phi,t,nargs,potentialArgs,##__VA_ARGS__,1,0.,0.,0.)
#define calczforce(R,Z,phi,t,nargs,potentialArgs,...) CALCZFORCE(R,Z,phi,t,nargs,potentialArgs,##__VA_ARGS__,1,0.,0.,0.)
#define calcphitorque(R,Z,phi,t,nargs,potentialArgs,...) CALCPHITORQUE(R,Z,phi,t,nargs,potentialArgs,##__VA_ARGS__,1,0.,0.,0.)
#endif
#define CALCRFORCE(R,Z,phi,t,nargs,potentialArgs,incl,vR,vT,vZ,...) calcRforce(R,Z,phi,t,nargs,potentialArgs,incl,vR,vT,vZ)
#define CALCZFORCE(R,Z,phi,t,nargs,potentialArgs,incl,vR,vT,vZ,...) calczforce(R,Z,phi,t,nargs,potentialArgs,incl,vR,vT,vZ)
#define CALCPHITORQUE(R,Z,phi,t,nargs,potentialArgs,incl,vR,vT,vZ,...) calcphitorque(R,Z,phi,t,nargs,potentialArgs,incl,vR,vT,vZ)
// int before the velocities: include the velocity-dependent (dissipative)
// forces in the sum? (the macros default it to 1; the 3D variational
// equations pass 0)
double (calcRforce)(double,double,double,double,int,struct potentialArg *,
		    int,double,double,double);
double (calczforce)(double,double,double,double,int,struct potentialArg *,
		      int,double,double,double);
double (calcphitorque)(double, double,double, double,
		      int, struct potentialArg *,
		      int,double,double,double);
// end hack
double calcR2deriv(double, double, double,double,
			 int, struct potentialArg *);
double calcphi2deriv(double, double, double,double,
			   int, struct potentialArg *);
double calcRphideriv(double, double, double,double,
			   int, struct potentialArg *);
// Summed rectangular Jacobian (jac_x = dF/dx, jac_v = dF/dv; row-major 3x3
// each) of all velocity-dependent forces that provide
// RectDissipativeForceJacobian; NULL-safe: returns exact zeros when no
// component has the Jacobian (in particular for purely conservative
// potentials).
void calcRectDissipativeForceJacobian(double, double *, double *, double *,
				      int, struct potentialArg *);
double calcz2deriv(double, double, double,double,
				 int, struct potentialArg *);
double calcRzderiv(double, double, double,double,
				 int, struct potentialArg *);
double calczphideriv(double, double, double,double,
				 int, struct potentialArg *);
// Same hack as for Rforce etc. above to allow optional velocity for dissipative forces
#ifdef _MSC_VER
#define calcPlanarRforce(...)   EXPAND(CALCPLANARRFORCE(__VA_ARGS__,0.,0.))
#define calcPlanarphitorque(...)   EXPAND(CALCPLANARPHITORQUE(__VA_ARGS__,0.,0.))
#else
#define calcPlanarRforce(R,phi,t,nargs,potentialArgs,...) CALCPLANARRFORCE(R,phi,t,nargs,potentialArgs,##__VA_ARGS__,0.,0.)
#define calcPlanarphitorque(R,phi,t,nargs,potentialArgs,...) CALCPLANARPHITORQUE(R,phi,t,nargs,potentialArgs,##__VA_ARGS__,0.,0.)
#endif
#define CALCPLANARRFORCE(R,phi,t,nargs,potentialArgs,vR,vT,...) calcPlanarRforce(R,phi,t,nargs,potentialArgs,vR,vT)
#define CALCPLANARPHITORQUE(R,phi,t,nargs,potentialArgs,vR,vT,...) calcPlanarphitorque(R,phi,t,nargs,potentialArgs,vR,vT)
double (calcPlanarRforce)(double, double, double,
			int, struct potentialArg *,double,double);
double (calcPlanarphitorque)(double, double, double,
			int, struct potentialArg *,double,double);
// end hack
double calcPlanarR2deriv(double, double, double,
			 int, struct potentialArg *);
double calcPlanarphi2deriv(double, double, double,
			   int, struct potentialArg *);
double calcPlanarRphideriv(double, double, double,
			   int, struct potentialArg *);
double calcLinearForce(double, double, int, struct potentialArg *);
double calcLinear2deriv(double, double, int, struct potentialArg *);
double calcDensity(double, double, double,double, int, struct potentialArg *);
void rotate(double *, double *, double *, double *);
void rotate_force(double *, double *, double *,double *);
//PlanarFromFullPotential: a 3D force without a planar C implementation
//of its own, at z = 0 (and v_z = 0)
double PlanarFromFullPotentialPlanarRforce(double,double,double,
					   struct potentialArg *);
double PlanarFromFullPotentialPlanarphitorque(double,double,double,
					      struct potentialArg *);
double PlanarFromFullPotentialPlanarRforceVelocity(double,double,double,
						   struct potentialArg *,
						   double,double);
double PlanarFromFullPotentialPlanarphitorqueVelocity(double,double,double,
						      struct potentialArg *,
						      double,double);
double PlanarFromFullPotentialPlanarR2deriv(double,double,double,
					    struct potentialArg *);
double PlanarFromFullPotentialPlanarphi2deriv(double,double,double,
					      struct potentialArg *);
double PlanarFromFullPotentialPlanarRphideriv(double,double,double,
					      struct potentialArg *);
//ZeroForce
double ZeroPlanarForce(double,double,double,
		       struct potentialArg *);
double ZeroForce(double,double,double,double,
		 struct potentialArg *);
//verticalPotential
double verticalPotentialLinearForce(double,double,struct potentialArg *);
double verticalPotentialLinear2deriv(double,double,struct potentialArg *);
//LogarithmicHaloPotential
double LogarithmicHaloPotentialEval(double ,double , double, double,
				    struct potentialArg *);
double LogarithmicHaloPotentialRforce(double ,double , double, double,
				    struct potentialArg *);
double LogarithmicHaloPotentialPlanarRforce(double ,double, double,
				    struct potentialArg *);
double LogarithmicHaloPotentialzforce(double,double,double,double,
				    struct potentialArg *);
double LogarithmicHaloPotentialphitorque(double,double,double,double,
					struct potentialArg *);
double LogarithmicHaloPotentialPlanarphitorque(double,double,double,
					      struct potentialArg *);
double LogarithmicHaloPotentialPlanarR2deriv(double ,double, double,
				    struct potentialArg *);
double LogarithmicHaloPotentialPlanarphi2deriv(double ,double, double,
					       struct potentialArg *);
double LogarithmicHaloPotentialPlanarRphideriv(double ,double, double,
					       struct potentialArg *);
double LogarithmicHaloPotentialDens(double ,double , double, double,
				    struct potentialArg *);
double LogarithmicHaloPotentialR2deriv(double ,double , double, double,
				    struct potentialArg *);
double LogarithmicHaloPotentialz2deriv(double ,double , double, double,
				    struct potentialArg *);
double LogarithmicHaloPotentialRzderiv(double ,double , double, double,
				    struct potentialArg *);
double LogarithmicHaloPotentialphi2deriv(double ,double , double, double,
				    struct potentialArg *);
double LogarithmicHaloPotentialRphideriv(double ,double , double, double,
				    struct potentialArg *);
double LogarithmicHaloPotentialzphideriv(double ,double , double, double,
				    struct potentialArg *);
//DehnenBarPotential
double DehnenBarPotentialRforce(double,double,double,double,
				struct potentialArg *);
double DehnenBarPotentialphitorque(double,double,double,double,
				  struct potentialArg *);
double DehnenBarPotentialzforce(double,double,double,double,
				struct potentialArg *);
double DehnenBarPotentialPlanarRforce(double,double,double,
				      struct potentialArg *);
double DehnenBarPotentialPlanarphitorque(double,double,double,
					struct potentialArg *);
double DehnenBarPotentialPlanarR2deriv(double,double,double,
				       struct potentialArg *);
double DehnenBarPotentialPlanarphi2deriv(double,double,double,
					 struct potentialArg *);
double DehnenBarPotentialPlanarRphideriv(double,double,double,
					 struct potentialArg *);
double DehnenBarPotentialR2deriv(double,double,double,double,
				 struct potentialArg *);
double DehnenBarPotentialz2deriv(double,double,double,double,
				 struct potentialArg *);
double DehnenBarPotentialphi2deriv(double,double,double,double,
				   struct potentialArg *);
double DehnenBarPotentialRzderiv(double,double,double,double,
				 struct potentialArg *);
double DehnenBarPotentialRphideriv(double,double,double,double,
				   struct potentialArg *);
double DehnenBarPotentialzphideriv(double,double,double,double,
				   struct potentialArg *);
//TransientLogSpiralPotential
double TransientLogSpiralPotentialRforce(double,double,double,
		       struct potentialArg *);
double TransientLogSpiralPotentialphitorque(double,double,double,
		       struct potentialArg *);
double TransientLogSpiralPotentialR2deriv(double,double,double,
		       struct potentialArg *);
double TransientLogSpiralPotentialphi2deriv(double,double,double,
		       struct potentialArg *);
double TransientLogSpiralPotentialRphideriv(double,double,double,
		       struct potentialArg *);
//SteadyLogSpiralPotential
double SteadyLogSpiralPotentialRforce(double,double,double,
		       struct potentialArg *);
double SteadyLogSpiralPotentialphitorque(double,double,double,
		       struct potentialArg *);
double SteadyLogSpiralPotentialR2deriv(double,double,double,
		       struct potentialArg *);
double SteadyLogSpiralPotentialphi2deriv(double,double,double,
		       struct potentialArg *);
double SteadyLogSpiralPotentialRphideriv(double,double,double,
		       struct potentialArg *);
//EllipticalDiskPotential
double EllipticalDiskPotentialRforce(double,double,double,
		       struct potentialArg *);
double EllipticalDiskPotentialphitorque(double,double,double,
		       struct potentialArg *);
double EllipticalDiskPotentialR2deriv(double,double,double,
		       struct potentialArg *);
double EllipticalDiskPotentialphi2deriv(double,double,double,
		       struct potentialArg *);
double EllipticalDiskPotentialRphideriv(double,double,double,
		       struct potentialArg *);
//Miyamoto-Nagai Potential
double MiyamotoNagaiPotentialEval(double ,double , double, double,
				  struct potentialArg *);
double MiyamotoNagaiPotentialRforce(double ,double , double, double,
				    struct potentialArg *);
double MiyamotoNagaiPotentialPlanarRforce(double ,double, double,
					  struct potentialArg *);
double MiyamotoNagaiPotentialzforce(double,double,double,double,
				    struct potentialArg *);
double MiyamotoNagaiPotentialPlanarR2deriv(double ,double, double,
					   struct potentialArg *);
double MiyamotoNagaiPotentialR2deriv(double ,double , double, double,
				     struct potentialArg *);
double MiyamotoNagaiPotentialz2deriv(double ,double , double, double,
				     struct potentialArg *);
double MiyamotoNagaiPotentialRzderiv(double ,double , double, double,
				     struct potentialArg *);
double MiyamotoNagaiPotentialDens(double ,double , double, double,
				  struct potentialArg *);
//LopsidedDiskPotential
double LopsidedDiskPotentialRforce(double,double,double,
					   struct potentialArg *);
double LopsidedDiskPotentialphitorque(double,double,double,
					   struct potentialArg *);
double LopsidedDiskPotentialR2deriv(double,double,double,
					   struct potentialArg *);
double LopsidedDiskPotentialphi2deriv(double,double,double,
					   struct potentialArg *);
double LopsidedDiskPotentialRphideriv(double,double,double,
					   struct potentialArg *);
//PowerSphericalPotential
double PowerSphericalPotentialEval(double ,double , double, double,
				   struct potentialArg *);
double PowerSphericalPotentialRforce(double ,double , double, double,
					   struct potentialArg *);
double PowerSphericalPotentialPlanarRforce(double ,double, double,
					   struct potentialArg *);
double PowerSphericalPotentialzforce(double,double,double,double,
				     struct potentialArg *);
double PowerSphericalPotentialPlanarR2deriv(double ,double, double,
					    struct potentialArg *);
double PowerSphericalPotentialR2deriv(double ,double , double, double,
				      struct potentialArg *);
double PowerSphericalPotentialz2deriv(double ,double , double, double,
				      struct potentialArg *);
double PowerSphericalPotentialRzderiv(double ,double , double, double,
				      struct potentialArg *);
double PowerSphericalPotentialDens(double ,double , double, double,
				   struct potentialArg *);
//HernquistPotential
double HernquistPotentialEval(double ,double , double, double,
			      struct potentialArg *);
double HernquistPotentialRforce(double ,double , double, double,
				struct potentialArg *);
double HernquistPotentialPlanarRforce(double ,double, double,
				      struct potentialArg *);
double HernquistPotentialzforce(double,double,double,double,
				struct potentialArg *);
double HernquistPotentialPlanarR2deriv(double ,double, double,
				       struct potentialArg *);
double HernquistPotentialR2deriv(double ,double , double, double,
				 struct potentialArg *);
double HernquistPotentialz2deriv(double ,double , double, double,
				 struct potentialArg *);
double HernquistPotentialRzderiv(double ,double , double, double,
				 struct potentialArg *);
double HernquistPotentialDens(double ,double , double, double,
			      struct potentialArg *);
//NFWPotential
double NFWPotentialEval(double ,double , double, double,
			struct potentialArg *);
double NFWPotentialRforce(double ,double , double, double,
			  struct potentialArg *);
double NFWPotentialPlanarRforce(double ,double, double,
				struct potentialArg *);
double NFWPotentialzforce(double,double,double,double,
			  struct potentialArg *);
double NFWPotentialPlanarR2deriv(double ,double, double,
				 struct potentialArg *);
double NFWPotentialR2deriv(double ,double , double, double,
			   struct potentialArg *);
double NFWPotentialz2deriv(double ,double , double, double,
			   struct potentialArg *);
double NFWPotentialRzderiv(double ,double , double, double,
			   struct potentialArg *);
double NFWPotentialDens(double ,double , double, double,
			 struct potentialArg *);
//JaffePotential
double JaffePotentialEval(double ,double , double, double,
			  struct potentialArg *);
double JaffePotentialRforce(double ,double , double, double,
			    struct potentialArg *);
double JaffePotentialPlanarRforce(double ,double, double,
				  struct potentialArg *);
double JaffePotentialzforce(double,double,double,double,
			    struct potentialArg *);
double JaffePotentialPlanarR2deriv(double ,double, double,
				   struct potentialArg *);
double JaffePotentialR2deriv(double ,double , double, double,
			     struct potentialArg *);
double JaffePotentialz2deriv(double ,double , double, double,
			     struct potentialArg *);
double JaffePotentialRzderiv(double ,double , double, double,
			     struct potentialArg *);
double JaffePotentialDens(double ,double , double, double,
			  struct potentialArg *);
//DoubleExponentialDiskPotential
double DoubleExponentialDiskPotentialEval(double ,double , double, double,
					  struct potentialArg *);
double DoubleExponentialDiskPotentialRforce(double,double, double,double,
					    struct potentialArg *);
double DoubleExponentialDiskPotentialPlanarRforce(double,double,double,
						  struct potentialArg *);
double DoubleExponentialDiskPotentialzforce(double,double, double,double,
					    struct potentialArg *);
double DoubleExponentialDiskPotentialR2deriv(double,double,double,double,
					     struct potentialArg *);
double DoubleExponentialDiskPotentialPlanarR2deriv(double,double,double,
						   struct potentialArg *);
double DoubleExponentialDiskPotentialz2deriv(double,double,double,double,
					     struct potentialArg *);
double DoubleExponentialDiskPotentialRzderiv(double,double,double,double,
					     struct potentialArg *);
double DoubleExponentialDiskPotentialDens(double ,double , double, double,
					  struct potentialArg *);
//FlattenedPowerPotential
double FlattenedPowerPotentialEval(double,double,double,double,
				   struct potentialArg *);
double FlattenedPowerPotentialRforce(double,double,double,double,
				     struct potentialArg *);
double FlattenedPowerPotentialPlanarRforce(double,double,double,
					   struct potentialArg *);
double FlattenedPowerPotentialzforce(double,double,double,double,
				     struct potentialArg *);
double FlattenedPowerPotentialPlanarR2deriv(double,double,double,
					    struct potentialArg *);
double FlattenedPowerPotentialR2deriv(double,double,double,double,
				      struct potentialArg *);
double FlattenedPowerPotentialz2deriv(double,double,double,double,
				      struct potentialArg *);
double FlattenedPowerPotentialRzderiv(double,double,double,double,
				      struct potentialArg *);
double FlattenedPowerPotentialDens(double,double,double,double,
				   struct potentialArg *);
//interpRZPotential
double interpRZPotentialEval(double ,double , double, double,
			     struct potentialArg *);
double interpRZPotentialRforce(double ,double , double, double,
			       struct potentialArg *);
double interpRZPotentialzforce(double ,double , double, double,
			       struct potentialArg *);
double interpRZPotentialR2deriv(double ,double , double, double,
				struct potentialArg *);
double interpRZPotentialz2deriv(double ,double , double, double,
				struct potentialArg *);
double interpRZPotentialRzderiv(double ,double , double, double,
				struct potentialArg *);
//IsochronePotential
double IsochronePotentialEval(double ,double , double, double,
			      struct potentialArg *);
double IsochronePotentialRforce(double ,double , double, double,
				struct potentialArg *);
double IsochronePotentialPlanarRforce(double ,double, double,
				      struct potentialArg *);
double IsochronePotentialzforce(double,double,double,double,
				struct potentialArg *);
double IsochronePotentialPlanarR2deriv(double ,double, double,
				       struct potentialArg *);
double IsochronePotentialR2deriv(double ,double , double, double,
				 struct potentialArg *);
double IsochronePotentialz2deriv(double ,double , double, double,
				 struct potentialArg *);
double IsochronePotentialRzderiv(double ,double , double, double,
				 struct potentialArg *);
double IsochronePotentialDens(double ,double , double, double,
			      struct potentialArg *);
//PowerSphericalPotentialwCutoff
double PowerSphericalPotentialwCutoffEval(double ,double , double, double,
					  struct potentialArg *);
double PowerSphericalPotentialwCutoffRforce(double ,double , double, double,
					    struct potentialArg *);
double PowerSphericalPotentialwCutoffPlanarRforce(double ,double, double,
						  struct potentialArg *);
double PowerSphericalPotentialwCutoffzforce(double,double,double,double,
					    struct potentialArg *);
double PowerSphericalPotentialwCutoffPlanarR2deriv(double ,double, double,
						   struct potentialArg *);
double PowerSphericalPotentialwCutoffR2deriv(double ,double , double, double,
					     struct potentialArg *);
double PowerSphericalPotentialwCutoffz2deriv(double ,double , double, double,
					     struct potentialArg *);
double PowerSphericalPotentialwCutoffRzderiv(double ,double , double, double,
					     struct potentialArg *);
double PowerSphericalPotentialwCutoffDens(double ,double , double, double,
					  struct potentialArg *);
//KuzminKutuzovStaeckelPotential
double KuzminKutuzovStaeckelPotentialEval(double,double,double,double,
                        struct potentialArg *);
double KuzminKutuzovStaeckelPotentialRforce(double,double,double,double,
                        struct potentialArg *);
double KuzminKutuzovStaeckelPotentialPlanarRforce(double,double,double,
						struct potentialArg *);
double KuzminKutuzovStaeckelPotentialzforce(double,double,double,double,
				        struct potentialArg *);
double KuzminKutuzovStaeckelPotentialPlanarR2deriv(double,double,double,
					    struct potentialArg *);
double KuzminKutuzovStaeckelPotentialR2deriv(double,double,double,double,
					    struct potentialArg *);
double KuzminKutuzovStaeckelPotentialz2deriv(double,double,double,double,
					    struct potentialArg *);
double KuzminKutuzovStaeckelPotentialRzderiv(double,double,double,double,
					    struct potentialArg *);

//KuzminDiskPotential
double KuzminDiskPotentialEval(double,double,double,double,
                        struct potentialArg *);
double KuzminDiskPotentialRforce(double,double,double,double,
                        struct potentialArg *);
double KuzminDiskPotentialPlanarRforce(double,double,double,
						struct potentialArg *);
double KuzminDiskPotentialzforce(double,double,double,double,
				        struct potentialArg *);
double KuzminDiskPotentialPlanarR2deriv(double,double,double,
					    struct potentialArg *);
double KuzminDiskPotentialR2deriv(double,double,double,double,
					    struct potentialArg *);
double KuzminDiskPotentialz2deriv(double,double,double,double,
					    struct potentialArg *);
double KuzminDiskPotentialRzderiv(double,double,double,double,
					    struct potentialArg *);
//PlummerPotential
double PlummerPotentialEval(double,double,double,double,
                        struct potentialArg *);
double PlummerPotentialRforce(double,double,double,double,
                        struct potentialArg *);
double PlummerPotentialPlanarRforce(double,double,double,
						struct potentialArg *);
double PlummerPotentialzforce(double,double,double,double,
				        struct potentialArg *);
double PlummerPotentialPlanarR2deriv(double,double,double,
					    struct potentialArg *);
double PlummerPotentialR2deriv(double,double,double,double,
			       struct potentialArg *);
double PlummerPotentialz2deriv(double,double,double,double,
			       struct potentialArg *);
double PlummerPotentialRzderiv(double,double,double,double,
			       struct potentialArg *);
double PlummerPotentialDens(double,double,double,double,
			    struct potentialArg *);
//PseudoIsothermalPotential
double PseudoIsothermalPotentialEval(double,double,double,double,
				     struct potentialArg *);
double PseudoIsothermalPotentialRforce(double,double,double,double,
				       struct potentialArg *);
double PseudoIsothermalPotentialPlanarRforce(double,double,double,
					     struct potentialArg *);
double PseudoIsothermalPotentialzforce(double,double,double,double,
				       struct potentialArg *);
double PseudoIsothermalPotentialPlanarR2deriv(double,double,double,
					      struct potentialArg *);
double PseudoIsothermalPotentialR2deriv(double,double,double,double,
					struct potentialArg *);
double PseudoIsothermalPotentialz2deriv(double,double,double,double,
					struct potentialArg *);
double PseudoIsothermalPotentialRzderiv(double,double,double,double,
					struct potentialArg *);
double PseudoIsothermalPotentialDens(double,double,double,double,
				     struct potentialArg *);
//BurkertPotential
double BurkertPotentialEval(double,double,double,double,
				     struct potentialArg *);
double BurkertPotentialRforce(double,double,double,double,
				       struct potentialArg *);
double BurkertPotentialPlanarRforce(double,double,double,
					     struct potentialArg *);
double BurkertPotentialzforce(double,double,double,double,
				       struct potentialArg *);
double BurkertPotentialPlanarR2deriv(double,double,double,
					      struct potentialArg *);
double BurkertPotentialR2deriv(double,double,double,double,
			       struct potentialArg *);
double BurkertPotentialz2deriv(double,double,double,double,
			       struct potentialArg *);
double BurkertPotentialRzderiv(double,double,double,double,
			       struct potentialArg *);
double BurkertPotentialDens(double,double,double,double,
			    struct potentialArg *);
//EllipsoidalPotential
double EllipsoidalPotentialEval(double,double,double,double,
				     struct potentialArg *);
double EllipsoidalPotentialRforce(double,double,double,double,
				  struct potentialArg *);
double EllipsoidalPotentialPlanarRforce(double,double,double,
					struct potentialArg *);
double EllipsoidalPotentialphitorque(double,double,double,double,
				    struct potentialArg *);
double EllipsoidalPotentialPlanarphitorque(double,double,double,
					  struct potentialArg *);
double EllipsoidalPotentialzforce(double,double,double,double,
				  struct potentialArg *);
double EllipsoidalPotentialDens(double,double,double,double,
				struct potentialArg *);
double EllipsoidalPotentialPlanarR2deriv(double,double,double,
					 struct potentialArg *);
double EllipsoidalPotentialPlanarphi2deriv(double,double,double,
					   struct potentialArg *);
double EllipsoidalPotentialPlanarRphideriv(double,double,double,
					   struct potentialArg *);
// Full-3D cylindrical Hessian (for the 3D variational equations)
double EllipsoidalPotentialR2deriv(double,double,double,double,
				   struct potentialArg *);
double EllipsoidalPotentialz2deriv(double,double,double,double,
				   struct potentialArg *);
double EllipsoidalPotentialRzderiv(double,double,double,double,
				   struct potentialArg *);
double EllipsoidalPotentialphi2deriv(double,double,double,double,
				     struct potentialArg *);
double EllipsoidalPotentialRphideriv(double,double,double,double,
				     struct potentialArg *);
double EllipsoidalPotentialzphideriv(double,double,double,double,
				     struct potentialArg *);
//TriaxialHernquistPotential: uses EllipsoidalPotential, only need psi, dens, densDeriv
double TriaxialHernquistPotentialpsi(double,double *);
double TriaxialHernquistPotentialmdens(double,double *);
double TriaxialHernquistPotentialmdensDeriv(double,double *);
//TriaxialJaffePotential: uses EllipsoidalPotential, only need psi, dens, densDeriv
double TriaxialJaffePotentialpsi(double,double *);
double TriaxialJaffePotentialmdens(double,double *);
double TriaxialJaffePotentialmdensDeriv(double,double *);
//TriaxialNFWPotential: uses EllipsoidalPotential, only need psi, dens, densDeriv
double TriaxialNFWPotentialpsi(double,double *);
double TriaxialNFWPotentialmdens(double,double *);
double TriaxialNFWPotentialmdensDeriv(double,double *);
//TwoPowerTriaxialPotential: uses EllipsoidalPotential, only need psi, dens, densDeriv
double TwoPowerTriaxialPotentialpsi(double,double *);
double TwoPowerTriaxialPotentialmdens(double,double *);
double TwoPowerTriaxialPotentialmdensDeriv(double,double *);
// Shared spherical harmonic utilities (defined in SCFPotential.c)
void cyl_to_spher(double R, double Z, double *r, double *theta);
int legendre_index(int l, int m, int L);
void compute_legendre(double x, int L, int M, double *P);
void compute_legendre_deriv(double x, int L, int M, double *P, double *dP);
void legendre_theta_from_x(double theta, int L, int M, double *P, double *dPdx,
			   double *dPth, double *d2Pth);
//SCFPotential
void initSCFPotentialArgs(struct potentialArg *);
double SCFPotentialEval(double,double,double,double,
				     struct potentialArg *);
double SCFPotentialRforce(double,double,double,double,
                        struct potentialArg *);
double SCFPotentialzforce(double,double,double,double,
				        struct potentialArg *);
double SCFPotentialphitorque(double,double,double,double,
				        struct potentialArg *);

double SCFPotentialPlanarRforce(double,double,double,
                        struct potentialArg *);
double SCFPotentialPlanarphitorque(double,double,double,
				        struct potentialArg *);
double SCFPotentialPlanarR2deriv(double,double,double,
				        struct potentialArg *);
double SCFPotentialPlanarphi2deriv(double,double,double,
				        struct potentialArg *);
double SCFPotentialPlanarRphideriv(double,double,double,
				        struct potentialArg *);
double SCFPotentialR2deriv(double,double,double,double,
			struct potentialArg *);
double SCFPotentialz2deriv(double,double,double,double,
			struct potentialArg *);
double SCFPotentialRzderiv(double,double,double,double,
			struct potentialArg *);
double SCFPotentialphi2deriv(double,double,double,double,
			struct potentialArg *);
double SCFPotentialRphideriv(double,double,double,double,
			struct potentialArg *);
double SCFPotentialzphideriv(double,double,double,double,
			struct potentialArg *);
double SCFPotentialDens(double,double,double,double,
			struct potentialArg *);
//SoftenedNeedleBarPotential
double SoftenedNeedleBarPotentialEval(double,double,double,double,
				      struct potentialArg *);
double SoftenedNeedleBarPotentialRforce(double,double,double,double,
					struct potentialArg *);
double SoftenedNeedleBarPotentialzforce(double,double,double,double,
				        struct potentialArg *);
double SoftenedNeedleBarPotentialphitorque(double,double,double,double,
					  struct potentialArg *);
double SoftenedNeedleBarPotentialPlanarRforce(double,double,double,
					      struct potentialArg *);
double SoftenedNeedleBarPotentialPlanarphitorque(double,double,double,
					  struct potentialArg *);
double SoftenedNeedleBarPotentialR2deriv(double,double,double,double,
					 struct potentialArg *);
double SoftenedNeedleBarPotentialz2deriv(double,double,double,double,
					 struct potentialArg *);
double SoftenedNeedleBarPotentialphi2deriv(double,double,double,double,
					   struct potentialArg *);
double SoftenedNeedleBarPotentialRzderiv(double,double,double,double,
					 struct potentialArg *);
double SoftenedNeedleBarPotentialRphideriv(double,double,double,double,
					   struct potentialArg *);
double SoftenedNeedleBarPotentialzphideriv(double,double,double,double,
					   struct potentialArg *);
double SoftenedNeedleBarPotentialPlanarR2deriv(double,double,double,
					       struct potentialArg *);
double SoftenedNeedleBarPotentialPlanarphi2deriv(double,double,double,
						 struct potentialArg *);
double SoftenedNeedleBarPotentialPlanarRphideriv(double,double,double,
						 struct potentialArg *);
//DiskSCFPotential
double DiskSCFPotentialEval(double,double,double,double,
				      struct potentialArg *);
double DiskSCFPotentialRforce(double,double,double,double,
					struct potentialArg *);
double DiskSCFPotentialzforce(double,double,double,double,
				        struct potentialArg *);
double DiskSCFPotentialPlanarRforce(double,double,double,
					      struct potentialArg *);
double DiskSCFPotentialPlanarR2deriv(double,double,double,
					      struct potentialArg *);
double DiskSCFPotentialR2deriv(double,double,double,double,
			       struct potentialArg *);
double DiskSCFPotentialz2deriv(double,double,double,double,
			       struct potentialArg *);
double DiskSCFPotentialRzderiv(double,double,double,double,
			       struct potentialArg *);
double DiskSCFPotentialDens(double,double,double,double,
			    struct potentialArg *);

// SpiralArmsPotential
double SpiralArmsPotentialEval(double, double, double, double,
                            struct potentialArg*);
double SpiralArmsPotentialRforce(double, double, double, double,
                            struct potentialArg*);
double SpiralArmsPotentialzforce(double, double, double, double,
                            struct potentialArg*);
double SpiralArmsPotentialphitorque(double, double, double, double,
                            struct potentialArg*);
double SpiralArmsPotentialR2deriv(double R, double z, double phi, double t,
                            struct potentialArg* potentialArgs);
double SpiralArmsPotentialz2deriv(double R, double z, double phi, double t,
                            struct potentialArg* potentialArgs);
double SpiralArmsPotentialphi2deriv(double R, double z, double phi, double t,
                            struct potentialArg* potentialArgs);
double SpiralArmsPotentialRzderiv(double R, double z, double phi, double t,
                            struct potentialArg* potentialArgs);
double SpiralArmsPotentialRphideriv(double R, double z, double phi, double t,
                            struct potentialArg* potentialArgs);
double SpiralArmsPotentialzphideriv(double R, double z, double phi, double t,
                            struct potentialArg* potentialArgs);
double SpiralArmsPotentialPlanarRforce(double, double, double,
                            struct potentialArg*);
double SpiralArmsPotentialPlanarphitorque(double, double, double,
                            struct potentialArg*);
double SpiralArmsPotentialPlanarR2deriv(double, double, double,
                            struct potentialArg*);
double SpiralArmsPotentialPlanarphi2deriv(double, double, double,
                            struct potentialArg*);
double SpiralArmsPotentialPlanarRphideriv(double, double, double,
                            struct potentialArg*);
//CosmphiDiskPotential
double CosmphiDiskPotentialRforce(double,double,double,
					   struct potentialArg *);
double CosmphiDiskPotentialphitorque(double,double,double,
					   struct potentialArg *);
double CosmphiDiskPotentialR2deriv(double,double,double,
					   struct potentialArg *);
double CosmphiDiskPotentialphi2deriv(double,double,double,
					   struct potentialArg *);
double CosmphiDiskPotentialRphideriv(double,double,double,
					   struct potentialArg *);
//HenonHeilesPotential
double HenonHeilesPotentialRforce(double,double,double,
				  struct potentialArg *);
double HenonHeilesPotentialphitorque(double,double,double,
				    struct potentialArg *);
double HenonHeilesPotentialR2deriv(double,double,double,
				   struct potentialArg *);
double HenonHeilesPotentialphi2deriv(double,double,double,
				     struct potentialArg *);
double HenonHeilesPotentialRphideriv(double,double,double,
				     struct potentialArg *);
//PerfectEllipsoid: uses EllipsoidalPotential, only need psi, dens, densDeriv
double PerfectEllipsoidPotentialpsi(double,double *);
double PerfectEllipsoidPotentialmdens(double,double *);
double PerfectEllipsoidPotentialmdensDeriv(double,double *);

//KGPotential
double KGPotentialLinearForce(double,double,struct potentialArg *);
double KGPotentialLinear2deriv(double,double,struct potentialArg *);

//IsothermalDiskPotential
double IsothermalDiskPotentialLinearForce(double,double,struct potentialArg *);
double IsothermalDiskPotentialLinear2deriv(double,double,struct potentialArg *);

//DehnenSphericalPotential
double DehnenSphericalPotentialEval(double ,double , double, double,
			      struct potentialArg *);
double DehnenSphericalPotentialRforce(double ,double , double, double,
				struct potentialArg *);
double DehnenSphericalPotentialPlanarRforce(double ,double, double,
				      struct potentialArg *);
double DehnenSphericalPotentialzforce(double,double,double,double,
				struct potentialArg *);
double DehnenSphericalPotentialPlanarR2deriv(double ,double, double,
				       struct potentialArg *);
double DehnenSphericalPotentialR2deriv(double ,double , double, double,
				       struct potentialArg *);
double DehnenSphericalPotentialz2deriv(double ,double , double, double,
				       struct potentialArg *);
double DehnenSphericalPotentialRzderiv(double ,double , double, double,
				       struct potentialArg *);
double DehnenSphericalPotentialDens(double ,double , double, double,
			      struct potentialArg *);
//DehnenCoreSphericalPotential
double DehnenCoreSphericalPotentialEval(double ,double , double, double,
			      struct potentialArg *);
double DehnenCoreSphericalPotentialRforce(double ,double , double, double,
				struct potentialArg *);
double DehnenCoreSphericalPotentialPlanarRforce(double ,double, double,
				      struct potentialArg *);
double DehnenCoreSphericalPotentialzforce(double,double,double,double,
				struct potentialArg *);
double DehnenCoreSphericalPotentialPlanarR2deriv(double ,double, double,
				       struct potentialArg *);
double DehnenCoreSphericalPotentialR2deriv(double ,double , double, double,
					   struct potentialArg *);
double DehnenCoreSphericalPotentialz2deriv(double ,double , double, double,
					   struct potentialArg *);
double DehnenCoreSphericalPotentialRzderiv(double ,double , double, double,
					   struct potentialArg *);
double DehnenCoreSphericalPotentialDens(double ,double , double, double,
					struct potentialArg *);

//HomogeneousSpherePotential
double HomogeneousSpherePotentialEval(double ,double , double, double,
				      struct potentialArg *);
double HomogeneousSpherePotentialRforce(double ,double , double, double,
					struct potentialArg *);
double HomogeneousSpherePotentialPlanarRforce(double ,double, double,
					      struct potentialArg *);
double HomogeneousSpherePotentialzforce(double,double,double,double,
					struct potentialArg *);
double HomogeneousSpherePotentialPlanarR2deriv(double ,double, double,
					       struct potentialArg *);
double HomogeneousSpherePotentialR2deriv(double ,double , double, double,
					 struct potentialArg *);
double HomogeneousSpherePotentialz2deriv(double ,double , double, double,
					 struct potentialArg *);
double HomogeneousSpherePotentialRzderiv(double ,double , double, double,
					 struct potentialArg *);
double HomogeneousSpherePotentialDens(double ,double , double, double,
				      struct potentialArg *);
//SphericalPotential
double SphericalPotentialEval(double,double,double,double,
			      struct potentialArg *);
double SphericalPotentialRforce(double,double,double,double,
				struct potentialArg *);
double SphericalPotentialPlanarRforce(double,double,double,
				      struct potentialArg *);
double SphericalPotentialzforce(double,double,double,double,
				struct potentialArg *);
double SphericalPotentialPlanarR2deriv(double ,double, double,
				       struct potentialArg *);
double SphericalPotentialR2deriv(double,double,double,double,
				 struct potentialArg *);
double SphericalPotentialz2deriv(double,double,double,double,
				 struct potentialArg *);
double SphericalPotentialRzderiv(double,double,double,double,
				 struct potentialArg *);
double SphericalPotentialDens(double,double,double,double,
			      struct potentialArg *);
//interpSphericalPotential: uses SphericalPotential, only need revaluate, rforce, r2deriv
double interpSphericalPotentialrevaluate(double,double,struct potentialArg *);
double interpSphericalPotentialrforce(double,double,struct potentialArg *);
double interpSphericalPotentialr2deriv(double,double,struct potentialArg *);
double interpSphericalPotentialrdens(double,double,struct potentialArg *);
//EinastoPotential: uses SphericalPotential, only need revaluate, rforce, r2deriv
double EinastoPotentialrevaluate(double,double,struct potentialArg *);
double EinastoPotentialrforce(double,double,struct potentialArg *);
double EinastoPotentialr2deriv(double,double,struct potentialArg *);
double EinastoPotentialrdens(double,double,struct potentialArg *);
//ExpTruncNFWPotential: uses SphericalPotential, only need revaluate, rforce, r2deriv
double ExpTruncNFWPotentialrevaluate(double,double,struct potentialArg *);
double ExpTruncNFWPotentialrforce(double,double,struct potentialArg *);
double ExpTruncNFWPotentialr2deriv(double,double,struct potentialArg *);
double ExpTruncNFWPotentialrdens(double,double,struct potentialArg *);
//TruncatedTwoPowerSphericalPotential: uses SphericalPotential, only need revaluate, rforce, r2deriv
double TruncatedTwoPowerSphericalPotentialrevaluate(double,double,struct potentialArg *);
double TruncatedTwoPowerSphericalPotentialrforce(double,double,struct potentialArg *);
double TruncatedTwoPowerSphericalPotentialr2deriv(double,double,struct potentialArg *);
double TruncatedTwoPowerSphericalPotentialrdens(double,double,struct potentialArg *);
int TruncatedTwoPowerSphericalPotential_nargs(double *);

//TriaxialGaussian: uses EllipsoidalPotential, only need psi, dens, densDeriv
double TriaxialGaussianPotentialpsi(double,double *);
double TriaxialGaussianPotentialmdens(double,double *);
double TriaxialGaussianPotentialmdensDeriv(double,double *);
//PowerTriaxial: uses EllipsoidalPotential, only need psi, dens, densDeriv
double PowerTriaxialPotentialpsi(double,double *);
double PowerTriaxialPotentialmdens(double,double *);
double PowerTriaxialPotentialmdensDeriv(double,double *);
//NonInertialFrameForce, takes vR,vT,vZ
double NonInertialFrameForceRforce(double,double,double,double,
						 		   struct potentialArg *,
						 		   double,double,double);
double NonInertialFrameForcePlanarRforce(double,double,double,
						 		         struct potentialArg *,
						 		         double,double);
double NonInertialFrameForcephitorque(double,double,double,double,
						   			 struct potentialArg *,
						   			 double,double,double);
double NonInertialFrameForcePlanarphitorque(double,double,double,
						   			        struct potentialArg *,
						   			        double,double);
double NonInertialFrameForcezforce(double,double,double,double,
						 		   struct potentialArg *,
						 		   double,double,double);
// Rectangular dissipative-force Jacobian (dF/dx, dF/dv) for the 3D
// variational equations
void NonInertialFrameForceRectDissipativeForceJacobian(
    double,double *,double *,double *,struct potentialArg *);

//////////////////////////////// WRAPPERS /////////////////////////////////////
//DehnenSmoothWrapperPotential
double DehnenSmoothWrapperPotentialEval(double,double,double,double,
				      struct potentialArg *);
double DehnenSmoothWrapperPotentialRforce(double,double,double,double,
					struct potentialArg *);
double DehnenSmoothWrapperPotentialphitorque(double,double,double,double,
					    struct potentialArg *);
double DehnenSmoothWrapperPotentialzforce(double,double,double,double,
				        struct potentialArg *);
double DehnenSmoothWrapperPotentialPlanarRforce(double,double,double,
						struct potentialArg *);
double DehnenSmoothWrapperPotentialPlanarphitorque(double,double,double,
						  struct potentialArg *);
double DehnenSmoothWrapperPotentialPlanarR2deriv(double,double,double,
						 struct potentialArg *);
double DehnenSmoothWrapperPotentialPlanarphi2deriv(double,double,double,
						   struct potentialArg *);
double DehnenSmoothWrapperPotentialPlanarRphideriv(double,double,double,
						   struct potentialArg *);
// 3D Hessian (variational eqns)
double DehnenSmoothWrapperPotentialR2deriv(double,double,double,double,
		      struct potentialArg *);
double DehnenSmoothWrapperPotentialz2deriv(double,double,double,double,
		      struct potentialArg *);
double DehnenSmoothWrapperPotentialRzderiv(double,double,double,double,
		      struct potentialArg *);
double DehnenSmoothWrapperPotentialphi2deriv(double,double,double,double,
		      struct potentialArg *);
double DehnenSmoothWrapperPotentialRphideriv(double,double,double,double,
		      struct potentialArg *);
double DehnenSmoothWrapperPotentialzphideriv(double,double,double,double,
		      struct potentialArg *);

//SolidBodyRotationWrapperPotential
double SolidBodyRotationWrapperPotentialRforce(double,double,double,double,
					struct potentialArg *);
double SolidBodyRotationWrapperPotentialphitorque(double,double,double,double,
					    struct potentialArg *);
double SolidBodyRotationWrapperPotentialzforce(double,double,double,double,
				        struct potentialArg *);
double SolidBodyRotationWrapperPotentialPlanarRforce(double,double,double,
						struct potentialArg *);
double SolidBodyRotationWrapperPotentialPlanarphitorque(double,double,double,
						  struct potentialArg *);
double SolidBodyRotationWrapperPotentialPlanarR2deriv(double,double,double,
						 struct potentialArg *);
double SolidBodyRotationWrapperPotentialPlanarphi2deriv(double,double,double,
						   struct potentialArg *);
double SolidBodyRotationWrapperPotentialPlanarRphideriv(double,double,double,
						   struct potentialArg *);
// 3D Hessian (variational eqns)
double SolidBodyRotationWrapperPotentialR2deriv(double,double,double,double,
		      struct potentialArg *);
double SolidBodyRotationWrapperPotentialz2deriv(double,double,double,double,
		      struct potentialArg *);
double SolidBodyRotationWrapperPotentialRzderiv(double,double,double,double,
		      struct potentialArg *);
double SolidBodyRotationWrapperPotentialphi2deriv(double,double,double,double,
		      struct potentialArg *);
double SolidBodyRotationWrapperPotentialRphideriv(double,double,double,double,
		      struct potentialArg *);
double SolidBodyRotationWrapperPotentialzphideriv(double,double,double,double,
		      struct potentialArg *);
//OblateStaeckelWrapperPotential
double OblateStaeckelWrapperPotentialEval(double,double,double,double,
					  struct potentialArg *);
double OblateStaeckelWrapperPotentialRforce(double,double,double,double,
					    struct potentialArg *);
double OblateStaeckelWrapperPotentialzforce(double,double,double,double,
					    struct potentialArg *);
double OblateStaeckelWrapperPotentialPlanarRforce(double,double,double,
						  struct potentialArg *);
double OblateStaeckelWrapperPotentialR2deriv(double,double,double,double,
					     struct potentialArg *);
double OblateStaeckelWrapperPotentialz2deriv(double,double,double,double,
					     struct potentialArg *);
double OblateStaeckelWrapperPotentialRzderiv(double,double,double,double,
					     struct potentialArg *);
double OblateStaeckelWrapperPotentialPlanarR2deriv(double,double,double,
						   struct potentialArg *);
//CorotatingRotationWrapperPotential
double CorotatingRotationWrapperPotentialRforce(double,double,double,double,
					struct potentialArg *);
double CorotatingRotationWrapperPotentialphitorque(double,double,double,double,
					    struct potentialArg *);
double CorotatingRotationWrapperPotentialzforce(double,double,double,double,
				        struct potentialArg *);
double CorotatingRotationWrapperPotentialPlanarRforce(double,double,double,
						struct potentialArg *);
double CorotatingRotationWrapperPotentialPlanarphitorque(double,double,double,
						  struct potentialArg *);
double CorotatingRotationWrapperPotentialPlanarR2deriv(double,double,double,
						 struct potentialArg *);
double CorotatingRotationWrapperPotentialPlanarphi2deriv(double,double,double,
						   struct potentialArg *);
double CorotatingRotationWrapperPotentialPlanarRphideriv(double,double,double,
						   struct potentialArg *);
// 3D Hessian (variational eqns)
double CorotatingRotationWrapperPotentialR2deriv(double,double,double,double,
		      struct potentialArg *);
double CorotatingRotationWrapperPotentialz2deriv(double,double,double,double,
		      struct potentialArg *);
double CorotatingRotationWrapperPotentialRzderiv(double,double,double,double,
		      struct potentialArg *);
double CorotatingRotationWrapperPotentialphi2deriv(double,double,double,double,
		      struct potentialArg *);
double CorotatingRotationWrapperPotentialRphideriv(double,double,double,double,
		      struct potentialArg *);
double CorotatingRotationWrapperPotentialzphideriv(double,double,double,double,
		      struct potentialArg *);
//GaussianAmplitudeWrapperPotential
double GaussianAmplitudeWrapperPotentialEval(double,double,double,double,
				      struct potentialArg *);
double GaussianAmplitudeWrapperPotentialRforce(double,double,double,double,
					struct potentialArg *);
double GaussianAmplitudeWrapperPotentialphitorque(double,double,double,double,
					    struct potentialArg *);
double GaussianAmplitudeWrapperPotentialzforce(double,double,double,double,
				        struct potentialArg *);
double GaussianAmplitudeWrapperPotentialPlanarRforce(double,double,double,
						struct potentialArg *);
double GaussianAmplitudeWrapperPotentialPlanarphitorque(double,double,double,
						  struct potentialArg *);
double GaussianAmplitudeWrapperPotentialPlanarR2deriv(double,double,double,
						 struct potentialArg *);
double GaussianAmplitudeWrapperPotentialPlanarphi2deriv(double,double,double,
						   struct potentialArg *);
double GaussianAmplitudeWrapperPotentialPlanarRphideriv(double,double,double,
						   struct potentialArg *);
// 3D Hessian (variational eqns)
double GaussianAmplitudeWrapperPotentialR2deriv(double,double,double,double,
		      struct potentialArg *);
double GaussianAmplitudeWrapperPotentialz2deriv(double,double,double,double,
		      struct potentialArg *);
double GaussianAmplitudeWrapperPotentialRzderiv(double,double,double,double,
		      struct potentialArg *);
double GaussianAmplitudeWrapperPotentialphi2deriv(double,double,double,double,
		      struct potentialArg *);
double GaussianAmplitudeWrapperPotentialRphideriv(double,double,double,double,
		      struct potentialArg *);
double GaussianAmplitudeWrapperPotentialzphideriv(double,double,double,double,
		      struct potentialArg *);
//MovingObjectPotential
double MovingObjectPotentialRforce(double,double,double,double,
					struct potentialArg *);
double MovingObjectPotentialphitorque(double,double,double,double,
					    struct potentialArg *);
double MovingObjectPotentialzforce(double,double,double,double,
				        struct potentialArg *);
double MovingObjectPotentialPlanarRforce(double,double,double,
					struct potentialArg *);
double MovingObjectPotentialPlanarphitorque(double,double,double,
					    struct potentialArg *);
double MovingObjectPotentialR2deriv(double,double,double,double,
				    struct potentialArg *);
double MovingObjectPotentialz2deriv(double,double,double,double,
				    struct potentialArg *);
double MovingObjectPotentialRzderiv(double,double,double,double,
				    struct potentialArg *);
double MovingObjectPotentialphi2deriv(double,double,double,double,
				      struct potentialArg *);
double MovingObjectPotentialRphideriv(double,double,double,double,
				      struct potentialArg *);
double MovingObjectPotentialzphideriv(double,double,double,double,
				      struct potentialArg *);
double MovingObjectPotentialPlanarR2deriv(double,double,double,
					  struct potentialArg *);
double MovingObjectPotentialPlanarphi2deriv(double,double,double,
					    struct potentialArg *);
double MovingObjectPotentialPlanarRphideriv(double,double,double,
					    struct potentialArg *);
//RotateAndTiltWrapperPotential
double RotateAndTiltWrapperPotentialRforce(double,double,double,double,
					struct potentialArg *);
double RotateAndTiltWrapperPotentialphitorque(double,double,double,double,
					    struct potentialArg *);
double RotateAndTiltWrapperPotentialzforce(double,double,double,double,
				        struct potentialArg *);
// Full 3D Hessian for the 3D variational equations (integrate_dxdv): the
// wrapped potential's Hessian at the rotated/offset point, conjugated back
// with the rotation matrix
double RotateAndTiltWrapperPotentialR2deriv(double,double,double,double,
					struct potentialArg *);
double RotateAndTiltWrapperPotentialz2deriv(double,double,double,double,
					struct potentialArg *);
double RotateAndTiltWrapperPotentialRzderiv(double,double,double,double,
					struct potentialArg *);
double RotateAndTiltWrapperPotentialphi2deriv(double,double,double,double,
					struct potentialArg *);
double RotateAndTiltWrapperPotentialRphideriv(double,double,double,double,
					struct potentialArg *);
double RotateAndTiltWrapperPotentialzphideriv(double,double,double,double,
					struct potentialArg *);
//ChandrasekharDynamicalFrictionForce, takes vR,vT,vZ
double ChandrasekharDynamicalFrictionForceRforce(double,double,double,double,
						 struct potentialArg *,
						 double,double,double);
double ChandrasekharDynamicalFrictionForcephitorque(double,double,double,double,
						   struct potentialArg *,
						   double,double,double);
double ChandrasekharDynamicalFrictionForcezforce(double,double,double,double,
						 struct potentialArg *,
						 double,double,double);
double ChandrasekharDynamicalFrictionForceAmplitude(double,double,double,double,
						    double,struct potentialArg *,double,double,double);
// Rectangular dissipative-force Jacobian (dF/dx, dF/dv) for the 3D
// variational equations
void ChandrasekharDynamicalFrictionForceRectDissipativeForceJacobian(
    double,double *,double *,double *,struct potentialArg *);
//FDMDynamicalFrictionForce, takes vR,vT,vZ,
//needs ChandrasekharDynamicalFrictionForceAmplitude from above
double FDMDynamicalFrictionForceRforce(double,double,double,double,
						 struct potentialArg *,
						 double,double,double);
double FDMDynamicalFrictionForcephitorque(double,double,double,double,
						   struct potentialArg *,
						   double,double,double);
double FDMDynamicalFrictionForcezforce(double,double,double,double,
						 struct potentialArg *,
						 double,double,double);
// Rectangular dissipative-force Jacobian (dF/dx, dF/dv) for the 3D
// variational equations
void FDMDynamicalFrictionForceRectDissipativeForceJacobian(
    double,double *,double *,double *,struct potentialArg *);
//TimeDependentAmplitudeWrapperPotential
double TimeDependentAmplitudeWrapperPotentialEval(double,double,double,double,
				      struct potentialArg *);
double TimeDependentAmplitudeWrapperPotentialRforce(double,double,double,double,
					struct potentialArg *);
double TimeDependentAmplitudeWrapperPotentialphitorque(double,double,double,double,
					    struct potentialArg *);
double TimeDependentAmplitudeWrapperPotentialzforce(double,double,double,double,
				        struct potentialArg *);
double TimeDependentAmplitudeWrapperPotentialPlanarRforce(double,double,double,
						struct potentialArg *);
double TimeDependentAmplitudeWrapperPotentialPlanarphitorque(double,double,double,
						  struct potentialArg *);
double TimeDependentAmplitudeWrapperPotentialPlanarR2deriv(double,double,double,
						 struct potentialArg *);
double TimeDependentAmplitudeWrapperPotentialPlanarphi2deriv(double,double,double,
						   struct potentialArg *);
double TimeDependentAmplitudeWrapperPotentialPlanarRphideriv(double,double,double,
						   struct potentialArg *);
// 3D Hessian (variational eqns)
double TimeDependentAmplitudeWrapperPotentialR2deriv(double,double,double,double,
		      struct potentialArg *);
double TimeDependentAmplitudeWrapperPotentialz2deriv(double,double,double,double,
		      struct potentialArg *);
double TimeDependentAmplitudeWrapperPotentialRzderiv(double,double,double,double,
		      struct potentialArg *);
double TimeDependentAmplitudeWrapperPotentialphi2deriv(double,double,double,double,
		      struct potentialArg *);
double TimeDependentAmplitudeWrapperPotentialRphideriv(double,double,double,double,
		      struct potentialArg *);
double TimeDependentAmplitudeWrapperPotentialzphideriv(double,double,double,double,
		      struct potentialArg *);
//KuzminLikeWrapperPotential
double KuzminLikeWrapperPotentialEval(double,double,double,double,
				      struct potentialArg *);
double KuzminLikeWrapperPotentialRforce(double,double,double,double,
					struct potentialArg *);
double KuzminLikeWrapperPotentialzforce(double,double,double,double,
				        struct potentialArg *);
double KuzminLikeWrapperPotentialPlanarRforce(double,double,double,
						struct potentialArg *);
double KuzminLikeWrapperPotentialPlanarR2deriv(double,double,double,
						struct potentialArg *);
double KuzminLikeWrapperPotentialR2deriv(double,double,double,double,
					 struct potentialArg *);
double KuzminLikeWrapperPotentialz2deriv(double,double,double,double,
					 struct potentialArg *);
double KuzminLikeWrapperPotentialRzderiv(double,double,double,double,
					 struct potentialArg *);
//TwoPowerSphericalPotential
double TwoPowerSphericalPotentialEval(double,double,double,double,
				      struct potentialArg *);
double TwoPowerSphericalPotentialRforce(double,double,double,double,
					struct potentialArg *);
double TwoPowerSphericalPotentialzforce(double,double,double,double,
				        struct potentialArg *);
double TwoPowerSphericalPotentialPlanarRforce(double,double,double,
						struct potentialArg *);
double TwoPowerSphericalPotentialPlanarR2deriv(double,double,double,
						struct potentialArg *);
double TwoPowerSphericalPotentialR2deriv(double,double,double,double,
					 struct potentialArg *);
double TwoPowerSphericalPotentialz2deriv(double,double,double,double,
					 struct potentialArg *);
double TwoPowerSphericalPotentialRzderiv(double,double,double,double,
					 struct potentialArg *);
double TwoPowerSphericalPotentialDens(double,double,double,double,
				      struct potentialArg *);
//CylindricallySep
double CylindricallySeparablePotentialWrapperPotentialEval(double,double,double,double,
					  struct potentialArg *);
double CylindricallySeparablePotentialWrapperPotentialRforce(double,double,double,double,
					    struct potentialArg *);
double CylindricallySeparablePotentialWrapperPotentialzforce(double,double,double,double,
					    struct potentialArg *);
double CylindricallySeparablePotentialWrapperPotentialPlanarRforce(double,double,double,
						  struct potentialArg *);
double CylindricallySeparablePotentialWrapperPotentialR2deriv(double,double,double,double,
						  struct potentialArg *);
double CylindricallySeparablePotentialWrapperPotentialz2deriv(double,double,double,double,
						  struct potentialArg *);
double CylindricallySeparablePotentialWrapperPotentialPlanarR2deriv(double,double,double,
						  struct potentialArg *);
//CylSplinePotential
void initCylSplinePotentialArgs(struct potentialArg *,double **);
double CylSplinePotentialEval(double,double,double,double,
			struct potentialArg *);
double CylSplinePotentialRforce(double,double,double,double,
				struct potentialArg *);
double CylSplinePotentialzforce(double,double,double,double,
				struct potentialArg *);
double CylSplinePotentialphitorque(double,double,double,double,
				struct potentialArg *);
double CylSplinePotentialR2deriv(double,double,double,double,
				struct potentialArg *);
double CylSplinePotentialz2deriv(double,double,double,double,
				struct potentialArg *);
double CylSplinePotentialRzderiv(double,double,double,double,
				struct potentialArg *);
double CylSplinePotentialphi2deriv(double,double,double,double,
				struct potentialArg *);
double CylSplinePotentialRphideriv(double,double,double,double,
				struct potentialArg *);
double CylSplinePotentialzphideriv(double,double,double,double,
				struct potentialArg *);
double CylSplinePotentialDens(double,double,double,double,
			struct potentialArg *);
double CylSplinePotentialPlanarRforce(double,double,double,
				struct potentialArg *);
double CylSplinePotentialPlanarphitorque(double,double,double,
				struct potentialArg *);
double CylSplinePotentialPlanarR2deriv(double,double,double,
				struct potentialArg *);
double CylSplinePotentialPlanarphi2deriv(double,double,double,
				struct potentialArg *);
double CylSplinePotentialPlanarRphideriv(double,double,double,
				struct potentialArg *);
//MultipoleExpansionPotential
void initMultipoleExpansionPotentialArgs(struct potentialArg *,
					 double **);
double MultipoleExpansionPotentialEval(double,double,double,double,
				       struct potentialArg *);
double MultipoleExpansionPotentialRforce(double,double,double,double,
					 struct potentialArg *);
double MultipoleExpansionPotentialzforce(double,double,double,double,
					 struct potentialArg *);
double MultipoleExpansionPotentialphitorque(double,double,double,double,
					    struct potentialArg *);
double MultipoleExpansionPotentialPlanarRforce(double,double,double,
					       struct potentialArg *);
double MultipoleExpansionPotentialPlanarphitorque(double,double,double,
						  struct potentialArg *);
double MultipoleExpansionPotentialDens(double,double,double,double,
				       struct potentialArg *);
double MultipoleExpansionPotentialPlanarR2deriv(double,double,double,
						struct potentialArg *);
double MultipoleExpansionPotentialPlanarphi2deriv(double,double,double,
						  struct potentialArg *);
double MultipoleExpansionPotentialPlanarRphideriv(double,double,double,
						  struct potentialArg *);
double MultipoleExpansionPotentialR2deriv(double,double,double,double,
					  struct potentialArg *);
double MultipoleExpansionPotentialz2deriv(double,double,double,double,
					  struct potentialArg *);
double MultipoleExpansionPotentialRzderiv(double,double,double,double,
					  struct potentialArg *);
double MultipoleExpansionPotentialphi2deriv(double,double,double,double,
					    struct potentialArg *);
double MultipoleExpansionPotentialRphideriv(double,double,double,double,
					    struct potentialArg *);
double MultipoleExpansionPotentialzphideriv(double,double,double,double,
					    struct potentialArg *);

#ifdef __cplusplus
}
#endif
#endif /* galpy_potentials.h */
