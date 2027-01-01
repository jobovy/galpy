// Parts that the kernels that integrate 3D orbits share
#include <bovy_coords.h>
// Points to a flag that the CPU sets to stop early
__constant__ volatile const int * galpy_interrupted;
struct galpy_acceleration { double x, y, z; };
// Not inlined, because the integrators call it at many places
__device__ __noinline__ galpy_acceleration acceleration(double x,double y,double z,double t
#if GALPY_VELOCITY
    ,double vx,double vy,double vz
#endif
){
  double force[3], phi;
  double R= sqrt(x*x+y*y);
  if ( R == 0. ) x= R= 1e-12; // as in integrateFullOrbit.c
  double sinphi= y/R, cosphi= x/R;
  phi= acos(cosphi);
  if ( y < 0. ) phi= 2.*M_PI-phi;
#if GALPY_VELOCITY
  galpy_forces(R,z,phi,t,vx*cosphi+vy*sinphi,-vx*sinphi+vy*cosphi,vz,force);
#else
  galpy_forces(R,z,phi,t,force);
#endif
  galpy_acceleration out;
  out.x= cosphi*force[0]-1./R*sinphi*force[2];
  out.y= sinphi*force[0]+1./R*cosphi*force[2];
  out.z= force[1];
  return out;
}
static __forceinline__ void rect_force(double t,double * q,double * a,int nargs,
                                       struct potentialArg * potentialArgs){
  galpy_acceleration force= acceleration(q[0],q[1],q[2],t
#if GALPY_VELOCITY
                                         ,0.,0.,0. // only forces that don't use it get here
#endif
                                        );
  a[0]= force.x;
  a[1]= force.y;
  a[2]= force.z;
}
static __forceinline__ void rect_deriv(double t,double * q,double * a,int nargs,
                                       struct potentialArg * potentialArgs){
  galpy_acceleration force= acceleration(q[0],q[1],q[2],t
#if GALPY_VELOCITY
                                         ,q[3],q[4],q[5]
#endif
                                        );
  a[0]= q[3];
  a[1]= q[4];
  a[2]= q[5];
  a[3]= force.x;
  a[4]= force.y;
  a[5]= force.z;
}
