// Constant powers without pow: once inlined, only the matching line is left
#pragma once
static __forceinline__ double galpy_pow(double x,double y){
  if ( y == 2. ) return x*x;
  if ( y == 3. ) return x*x*x;
  if ( y == 4. ) return (x*x)*(x*x);
  if ( y == 5. ) return (x*x)*(x*x)*x;
  if ( y == 0.5 ) return sqrt(x);
  if ( y == 1.5 ) return x*sqrt(x);
  if ( y == 2.5 ) return x*x*sqrt(x);
  if ( y == -0.5 ) return 1./sqrt(x);
  if ( y == -1. ) return 1./x;
  if ( y == -2. ) return 1./(x*x);
  if ( y == -3. ) return 1./(x*x*x);
  if ( y == -1.5 ) return 1./(x*sqrt(x));
  if ( y == -2.5 ) return 1./(x*x*sqrt(x));
  return pow(x,y);
}
#define pow(x,y) galpy_pow(x,y)
