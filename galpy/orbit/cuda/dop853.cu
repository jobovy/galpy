// Integrate orbits with dop853. Each thread takes the next orbit from the counter
// next when it is done with one, such that no thread waits for the longest orbit
#include "orbit.cuh"
#include "dop853_step.h"
// Points to a flag that the CPU sets to stop early
__constant__ volatile const int * galpy_interrupted;
extern "C" __global__ void dop853(int norbits,const double * vxvv,int nt,const double * t,
                                  double rtol,double atol,int * next,double * out){
  struct dop853_state state;
  double y[6], work[DOP853_NWORK*6];
  int ii= -1, nfailed= 0;
  unsigned int nsteps= 0;
  double * result= out;
  state.finished_user_t_ii= nt-1;
  while ( true ) {
    // Not at every step, because the flag is in the memory of the CPU
    if ( ++nsteps % 1024 == 0 && *galpy_interrupted ) return;
    if ( state.finished_user_t_ii >= nt-1 ) {
      // Store the previous orbit in galpy's coordinates and start the next one
      if ( ii >= 0 )
        for (int jj=0; jj < nt; jj++) rect_to_cyl_galpy(result+6*jj);
      ii= atomicAdd(next,1);
      if ( ii >= norbits ) return;
      _Pragma("unroll")
      for (int jj=0; jj < 6; jj++) y[jj]= vxvv[6*ii+jj];
      cyl_to_rect_galpy(y);
      result= out+(size_t)6*nt*ii;
      nfailed= 0;
      dop853_start(&state,rect_deriv,6,y,nt,t,0,NULL,rtol,atol,result,work);
      if ( nt == 1 ) continue;
    }
    dop853_step(&state,rect_deriv,6,y,nt,t,0,NULL,rtol,atol,work);
    // A step without a valid error is tried again with the smallest step; when that
    // doesn't work either, the rest of the orbit is NaN
    nfailed= isnan(state.h) ? nfailed+1 : 0;
    if ( nfailed == 2 ) {
      for (; state.result < result+(size_t)6*nt; state.result++) *state.result= NAN;
      state.finished_user_t_ii= nt-1;
    }
  }
}
