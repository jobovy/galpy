/*
  C code for calculating a potential and its forces on a grid
*/
#ifdef _WIN32
#include <Python.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#define CHUNKSIZE 1
//Potentials
#include <galpy_potentials.h>
#include <actionAngle.h>
#include <integrateFullOrbit.h>
#include <interp_2d.h>
#include <cubic_bspline_2d_coeffs.h>
//Macros to export functions in DLL on different OS
#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#elif defined(__GNUC__)
#define EXPORT __attribute__((visibility("default")))
#else
// Just do nothing?
#define EXPORT
#endif
// Potentials for each thread, because some keep their last force
static struct potentialArg * setup_thread_potentials(int nthreads,
						     int npot,
						     int * pot_type,
						     double * pot_args,
						     tfuncs_type_arr pot_tfuncs){
  int tid;
  struct potentialArg * potentialArgs= (struct potentialArg *) malloc ( nthreads * npot * sizeof (struct potentialArg) );
  for (tid=0; tid < nthreads; tid++) {
    int * thread_pot_type= pot_type;
    double * thread_pot_args= pot_args;
    tfuncs_type_arr thread_pot_tfuncs= pot_tfuncs;
    parse_leapFuncArgs_Full(npot,potentialArgs+tid*npot,&thread_pot_type,&thread_pot_args,&thread_pot_tfuncs);
  }
  return potentialArgs;
}
/*
  MAIN FUNCTIONS
*/
EXPORT void calc_potential(int nR,
			   double *R,
			   int nz,
			   double *z,
			   int npot,
			   int * pot_type,
			   double * pot_args,
         tfuncs_type_arr pot_tfuncs,
			   double *out,
			   int * err){
  int ii, jj, tid, nthreads;
#ifdef _OPENMP
  nthreads = omp_get_max_threads();
#else
  nthreads = 1;
#endif
  double * row= (double *) malloc ( nthreads * nz * ( sizeof ( double ) ) );
  //Set up the potentials
  struct potentialArg * potentialArgs= setup_thread_potentials(nthreads,npot,pot_type,pot_args,pot_tfuncs);
  //Run through the grid and calculate
  UNUSED int chunk= CHUNKSIZE;
#pragma omp parallel for schedule(static,chunk) private(ii,tid,jj)	\
  shared(row,npot,potentialArgs,R,z,nR,nz)
  for (ii=0; ii < nR; ii++){
#ifdef _OPENMP
    tid= omp_get_thread_num();
#else
    tid = 0;
#endif
    for (jj=0; jj < nz; jj++){
      *(row+jj+tid*nz)= evaluatePotentials(*(R+ii),*(z+jj),npot,potentialArgs+tid*npot);
    }
    put_row(out,ii,row+tid*nz,nz);
  }
  free_potentialArgs(nthreads*npot,potentialArgs);
  free(potentialArgs);
  free(row);
}
EXPORT void calc_rforce(int nR,
			double *R,
			int nz,
			double *z,
			int npot,
			int * pot_type,
			double * pot_args,
      tfuncs_type_arr pot_tfuncs,
			double *out,
			int * err){
  int ii, jj, tid, nthreads;
#ifdef _OPENMP
  nthreads = omp_get_max_threads();
#else
  nthreads = 1;
#endif
  double * row= (double *) malloc ( nthreads * nz * ( sizeof ( double ) ) );
  //Set up the potentials
  struct potentialArg * potentialArgs= setup_thread_potentials(nthreads,npot,pot_type,pot_args,pot_tfuncs);
  //Run through the grid and calculate
  UNUSED int chunk= CHUNKSIZE;
#pragma omp parallel for schedule(static,chunk) private(ii,tid,jj)	\
  shared(row,npot,potentialArgs,R,z,nR,nz)
  for (ii=0; ii < nR; ii++){
#ifdef _OPENMP
    tid= omp_get_thread_num();
#else
    tid = 0;
#endif
    for (jj=0; jj < nz; jj++){
      *(row+jj+tid*nz)= calcRforce(*(R+ii),*(z+jj),0.,0.,npot,potentialArgs+tid*npot);
    }
    put_row(out,ii,row+tid*nz,nz);
  }
  free_potentialArgs(nthreads*npot,potentialArgs);
  free(potentialArgs);
  free(row);
}
EXPORT void calc_zforce(int nR,
			double *R,
			int nz,
			double *z,
			int npot,
			int * pot_type,
			double * pot_args,
      tfuncs_type_arr pot_tfuncs,
			double *out,
			int * err){
  int ii, jj, tid, nthreads;
#ifdef _OPENMP
  nthreads = omp_get_max_threads();
#else
  nthreads = 1;
#endif
  double * row= (double *) malloc ( nthreads * nz * ( sizeof ( double ) ) );
  //Set up the potentials
  struct potentialArg * potentialArgs= setup_thread_potentials(nthreads,npot,pot_type,pot_args,pot_tfuncs);
  //Run through the grid and calculate
  UNUSED int chunk= CHUNKSIZE;
#pragma omp parallel for schedule(static,chunk) private(ii,tid,jj)	\
  shared(row,npot,potentialArgs,R,z,nR,nz)
  for (ii=0; ii < nR; ii++){
#ifdef _OPENMP
    tid= omp_get_thread_num();
#else
    tid = 0;
#endif
    for (jj=0; jj < nz; jj++){
      *(row+jj+tid*nz)= calczforce(*(R+ii),*(z+jj),0.,0.,npot,potentialArgs+tid*npot);
    }
    put_row(out,ii,row+tid*nz,nz);
  }
  free_potentialArgs(nthreads*npot,potentialArgs);
  free(potentialArgs);
  free(row);
}
EXPORT void eval_potential(int nR,
			   double *R,
			   double *z,
			   int npot,
			   int * pot_type,
			   double * pot_args,
         tfuncs_type_arr pot_tfuncs,
			   double *out,
			   int * err){
  int ii, tid, nthreads;
#ifdef _OPENMP
  nthreads = nR < omp_get_max_threads() ? nR : omp_get_max_threads();
  if ( nthreads < 1 ) nthreads= 1;
#else
  nthreads = 1;
#endif
  //Set up the potentials
  struct potentialArg * potentialArgs= setup_thread_potentials(nthreads,npot,pot_type,pot_args,pot_tfuncs);
  //Run through and evaluate
#pragma omp parallel for schedule(static) num_threads(nthreads) private(tid)
  for (ii=0; ii < nR; ii++){
#ifdef _OPENMP
    tid= omp_get_thread_num();
#else
    tid = 0;
#endif
    *(out+ii)= evaluatePotentials(*(R+ii),*(z+ii),npot,potentialArgs+tid*npot);
  }
  free_potentialArgs(nthreads*npot,potentialArgs);
  free(potentialArgs);
}
EXPORT void eval_rforce(int nR,
			double *R,
			double *z,
			int npot,
			int * pot_type,
			double * pot_args,
      tfuncs_type_arr pot_tfuncs,
			double *out,
			int * err){
  int ii;
  //Set up the potentials
  struct potentialArg * potentialArgs= (struct potentialArg *) malloc ( npot * sizeof (struct potentialArg) );
  parse_leapFuncArgs_Full(npot,potentialArgs,&pot_type,&pot_args,&pot_tfuncs);
  //Run through and evaluate
  for (ii=0; ii < nR; ii++){
    *(out+ii)= calcRforce(*(R+ii),*(z+ii),0.,0.,npot,potentialArgs);
  }
  free_potentialArgs(npot,potentialArgs);
  free(potentialArgs);
}
EXPORT void eval_zforce(int nR,
			double *R,
			double *z,
			int npot,
			int * pot_type,
			double * pot_args,
      tfuncs_type_arr pot_tfuncs,
			double *out,
			int * err){
  int ii;
  //Set up the potentials
  struct potentialArg * potentialArgs= (struct potentialArg *) malloc ( npot * sizeof (struct potentialArg) );
  parse_leapFuncArgs_Full(npot,potentialArgs,&pot_type,&pot_args,&pot_tfuncs);
  //Run through and evaluate
  for (ii=0; ii < nR; ii++){
    *(out+ii)= calczforce(*(R+ii),*(z+ii),0.,0.,npot,potentialArgs);
  }
  free_potentialArgs(npot,potentialArgs);
  free(potentialArgs);
}
// Evaluate the (interpolated) second derivatives of the potential
// (R2deriv/z2deriv/Rzderiv); used by interpRZPotential's C-spline path for
// its full 3D Hessian. NB: the calc* aggregators are NULL-safe (a potential
// without the C 2nd derivative contributes 0), so callers must check that
// every potential supports them (e.g. interpRZPotential.hasC_dxdv3d).
EXPORT void eval_r2deriv(int nR,
			 double *R,
			 double *z,
			 int npot,
			 int * pot_type,
			 double * pot_args,
       tfuncs_type_arr pot_tfuncs,
			 double *out,
			 int * err){
  int ii;
  //Set up the potentials
  struct potentialArg * potentialArgs= (struct potentialArg *) malloc ( npot * sizeof (struct potentialArg) );
  parse_leapFuncArgs_Full(npot,potentialArgs,&pot_type,&pot_args,&pot_tfuncs);
  //Run through and evaluate
  for (ii=0; ii < nR; ii++){
    *(out+ii)= calcR2deriv(*(R+ii),*(z+ii),0.,0.,npot,potentialArgs);
  }
  free_potentialArgs(npot,potentialArgs);
  free(potentialArgs);
}
EXPORT void eval_z2deriv(int nR,
			 double *R,
			 double *z,
			 int npot,
			 int * pot_type,
			 double * pot_args,
       tfuncs_type_arr pot_tfuncs,
			 double *out,
			 int * err){
  int ii;
  //Set up the potentials
  struct potentialArg * potentialArgs= (struct potentialArg *) malloc ( npot * sizeof (struct potentialArg) );
  parse_leapFuncArgs_Full(npot,potentialArgs,&pot_type,&pot_args,&pot_tfuncs);
  //Run through and evaluate
  for (ii=0; ii < nR; ii++){
    *(out+ii)= calcz2deriv(*(R+ii),*(z+ii),0.,0.,npot,potentialArgs);
  }
  free_potentialArgs(npot,potentialArgs);
  free(potentialArgs);
}
EXPORT void eval_rzderiv(int nR,
			 double *R,
			 double *z,
			 int npot,
			 int * pot_type,
			 double * pot_args,
       tfuncs_type_arr pot_tfuncs,
			 double *out,
			 int * err){
  int ii;
  //Set up the potentials
  struct potentialArg * potentialArgs= (struct potentialArg *) malloc ( npot * sizeof (struct potentialArg) );
  parse_leapFuncArgs_Full(npot,potentialArgs,&pot_type,&pot_args,&pot_tfuncs);
  //Run through and evaluate
  for (ii=0; ii < nR; ii++){
    *(out+ii)= calcRzderiv(*(R+ii),*(z+ii),0.,0.,npot,potentialArgs);
  }
  free_potentialArgs(npot,potentialArgs);
  free(potentialArgs);
}
