// Integrate orbits with one of galpy's C integrators with a fixed step, INTEGRATOR
#include "orbit.cuh"
extern "C" __global__ void fixed_step(int norbits,const double * vxvv,int nt,double * t,
                                      double dt,double rtol,double atol,int * next,
                                      double * out){
  double y[6];
  int err, ii;
  while ( (ii= atomicAdd(next,1)) < norbits && !*galpy_interrupted ) {
    double * result= out+(size_t)6*nt*ii;
    _Pragma("unroll")
    for (int jj=0; jj < 6; jj++) y[jj]= vxvv[6*ii+jj];
    cyl_to_rect_galpy(y);
    // Symplectic integrators use the force at a position, the others all derivatives
#if INTEGRATOR_DIM == 3
    INTEGRATOR(rect_force,3,y,nt,dt,t,0,NULL,rtol,atol,result,&err);
#else
    INTEGRATOR(rect_deriv,6,y,nt,dt,t,0,NULL,rtol,atol,result,&err);
#endif
    for (int jj=0; jj < nt; jj++) rect_to_cyl_galpy(result+6*jj);
  }
}
