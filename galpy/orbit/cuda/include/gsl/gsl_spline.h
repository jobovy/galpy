// GSL's natural cubic splines; the coefficients are computed in source.py
#pragma once
typedef struct { int size; const double * x, * y, * c; } gsl_spline;
typedef struct gsl_interp_accel gsl_interp_accel;
struct galpy_cubic { double x, y, b, c, d; };
static galpy_cubic galpy_spline_interval(const gsl_spline * s,int ii){
  double dx= s->x[ii+1]-s->x[ii], c= s->c[ii], next= s->c[ii+1];
  galpy_cubic out;
  out.x= s->x[ii];
  out.y= s->y[ii];
  out.b= (s->y[ii+1]-s->y[ii])/dx-dx*(next+2.*c)/3.;
  out.c= c;
  out.d= (next-c)/(3.*dx);
  return out;
}
static int galpy_spline_find(const gsl_spline * s,double x){
  int low= 0, high= s->size-1;
  // Right away for equal steps, otherwise by bisection
  int ii= (int) ((x-s->x[0])/(s->x[high]-s->x[0])*high);
  if ( ii >= 0 && ii < high && s->x[ii] <= x && x < s->x[ii+1] ) return ii;
  while ( high-low > 1 ) {
    ii= (low+high)/2;
    if ( x >= s->x[ii] ) low= ii;
    else high= ii;
  }
  return low;
}
static double gsl_spline_eval(const gsl_spline * s,double x,gsl_interp_accel * acc){
  galpy_cubic p= galpy_spline_interval(s,galpy_spline_find(s,x));
  double dx= x-p.x;
  return p.y+dx*(p.b+dx*(p.c+dx*p.d));
}
static double gsl_spline_eval_deriv(const gsl_spline * s,double x,
                                    gsl_interp_accel * acc){
  galpy_cubic p= galpy_spline_interval(s,galpy_spline_find(s,x));
  double dx= x-p.x;
  return p.b+dx*(2.*p.c+dx*3.*p.d);
}
static double gsl_spline_eval_integ(const gsl_spline * s,double a,double b,
                                    gsl_interp_accel * acc){
  double out= 0.;
  int first= galpy_spline_find(s,a), last= galpy_spline_find(s,b);
  for (int ii=first; ii <= last; ii++) {
    galpy_cubic p= galpy_spline_interval(s,ii);
    double low= ( ii == first ? a : p.x )-p.x, high= ( ii == last ? b : s->x[ii+1] )-p.x;
    out+= high*(p.y+high*(p.b/2.+high*(p.c/3.+high*p.d/4.)))
      -low*(p.y+low*(p.b/2.+low*(p.c/3.+low*p.d/4.)));
  }
  return out;
}
