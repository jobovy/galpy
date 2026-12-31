/*
C implementations of Dormand-Prince 8(5,3)
 */
/*
Copyright (c) 2018, Henry Leung
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

   Redistributions of source code must retain the above copyright notice,
      this list of conditions and the following disclaimer.
   Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
   The name of the author may not be used to endorse or promote products
      derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY
WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
*/
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <signal.h>
#include "bovy_symplecticode.h"
#include "leung_dop853.h"
#include "dop853_step.h"

/*
Core of DOP8(5, 3) integration
Usage:
   Provide the acceleration function func with calling sequence
	   func (t,q,a,nargs,args)
   where
	   double t: time
	   double * q: current value (dimension: dim)
	   double * a: will be set to the derivative by func
	   int nargs: number of arguments the function takes
	   double *args: arguments
  Other arguments are:
	   int dim: dimension
	   double *x0: initial value, dimension: dim
	   int nt: number of times at which the output is wanted
	   double dt_one: (optional) stepsize to use, must be an integer divisor of time difference between output steps (NOT CHECKED EXPLICITLY)
	   double *t: times at which the output is wanted (EQUALLY SPACED)
	   int nargs: see above
	   double *args: see above
	   double rtol, double atol: relative and absolute tolerance levels desired
  Output:
	   double *result: result (nt blocks of size 2dim)
	   int * err: if non-zero, something bad happened (1: maximum step reduction happened; -10: interrupted by CTRL-C (SIGINT)
*/
void dop853(void(*func)(double t, double *q, double *a, int nargs, struct potentialArg * potentialArgs),
	int dim,
	double * y0,
	int nt,
	double dt,
	double *t,
	int nargs,
	struct potentialArg * potentialArgs,
	double rtol,
	double atol,
	double *result,
	int *err_)
{
	rtol = exp(rtol);
	atol = exp(atol);
	struct dop853_state state;
	double *work = (double *)malloc(DOP853_NWORK * dim * sizeof(double));

	#ifndef _WIN32
		struct sigaction action;
		memset(&action, 0, sizeof(struct sigaction));
		action.sa_handler = handle_sigint;
		sigaction(SIGINT, &action, NULL);
	#else
		SetConsoleCtrlHandler(CtrlHandler, TRUE);
	#endif

	dop853_start(&state, func, dim, y0, nt, t, nargs, potentialArgs, rtol, atol, result, work);

	// basic integration step
	while (state.finished_user_t_ii < nt - 1)  // check if the current computed time indices less than total inices needed
	{
		if (interrupted) {
			*err_ = -10;
			interrupted = 0; // need to reset, bc library and vars stay in memory
#ifdef USING_COVERAGE
			__gcov_dump();
// LCOV_EXCL_START
			__gcov_reset();
#endif
			break;
// LCOV_EXCL_STOP
		}
		dop853_step(&state, func, dim, y0, nt, t, nargs, potentialArgs, rtol, atol, work);
	}

	//Free allocated memory
	free(work);
	//We're done
}
