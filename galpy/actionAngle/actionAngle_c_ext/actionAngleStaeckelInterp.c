/*
  C code for the interpolated actionAngleStaeckel: finds the torus of a family of
  actionAngleStaeckelInverse through each phase-space point and its actions and
  angles. The functions named in the comments are those of
  actionAngleStaeckelInverse.py, which has the notation
*/
#ifdef _WIN32
#include <Python.h>
#endif
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#define CHUNKSIZE 10
#ifdef _MSC_VER
#define restrict __restrict
#endif
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
//Columns of the input: R,vR,vT,z,vz,phi, and the starting value of x; and of the
//output, see actionAngleStaeckelInterp_c.py
#define NCOLIN 7
#define NCOLOUT 14
//Number of tables of the maps that are used until the relative change in the actions
//is below NEAR
#ifndef NLOW
#define NLOW 5
#define NEAR 0.03
#endif
//Macros to export functions in DLL on different OS
#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#elif defined(__GNUC__)
#define EXPORT __attribute__((visibility("default")))
#else
// Just do nothing?
#define EXPORT
#endif
/*
  A HermiteFamily3D: its nodes and the 27 partials of its k tables at each node
*/
struct hermite3D{
  int n[3], k;
  const double * nodes[3], * tables;
};
struct family{
  struct hermite3D A, U, V; // (jr,jz,uc[,delta]), u map, v map
  const int * nharmu, * nharmv; // number of harmonics in each cell of U and V
  double GM, b, delta;
};
/*
  One libration at an anomaly tau: its momentum p and p over its half-width and
  sin(tau) (kappa), its contributions to the angles (R,z,phi), the derivatives of p
  and of the first two with respect to tau, and the auxiliary's angle or anomaly
*/
struct libration{
  double kappa, p, dp, angle[3], dangle[2], aux;
};
//Function declarations
EXPORT void actionAngleStaeckelInterp_eval(int,double *,int *,double *,double *,
					   double *,double *,int *,int *,double *,
					   int,double *);
//The cell of x and the weights of its nodes' (f,f',f'') for the value and derivative
static int cellWeights(const double * nodes,int n,double x,
		       double * restrict w,double * restrict dw){
  int lo= 0, hi= n-1, mid;
  double h, s, s2, s3, s4, s5;
  while ( hi - lo > 1 ) {
    mid= (lo + hi) / 2;
    if ( nodes[mid] <= x ) lo= mid;
    else hi= mid;
  }
  h= nodes[lo+1] - nodes[lo];
  s= (x - nodes[lo]) / h;
  s2= s * s, s3= s2 * s, s4= s3 * s, s5= s4 * s;
  w[0]= 1. - 10. * s3 + 15. * s4 - 6. * s5;
  w[1]= h * (s - 6. * s3 + 8. * s4 - 3. * s5);
  w[2]= h * h * 0.5 * (s2 - 3. * s3 + 3. * s4 - s5);
  w[3]= 10. * s3 - 15. * s4 + 6. * s5;
  w[4]= h * (-4. * s3 + 7. * s4 - 3. * s5);
  w[5]= h * h * 0.5 * (s3 - 2. * s4 + s5);
  dw[0]= (-30. * s2 + 60. * s3 - 30. * s4) / h;
  dw[1]= 1. - 18. * s2 + 32. * s3 - 15. * s4;
  dw[2]= h * 0.5 * (2. * s - 9. * s2 + 12. * s3 - 5. * s4);
  dw[3]= -dw[0];
  dw[4]= -12. * s2 + 28. * s3 - 15. * s4;
  dw[5]= h * 0.5 * (3. * s2 - 8. * s3 + 5. * s4);
  return lo;
}
//The first k tables and their partials in (x,y,z), as out[4][k]; work: 5 * k. With
//nharm, k is one more than the number of harmonics of the cell, up to kmax; returns k
static int hermite3DEval(const struct hermite3D * ip,const int * nharm,int kmax,
			 double x,double y,double z,
			 double * restrict out,double * restrict work){
  int i, j, l, a, b, c, m, k= ip->k, node[3];
  double w[3][6], dw[3][6];
  const double q[3]= {x,y,z};
  for (a=0; a < 3; a++)
    node[a]= cellWeights(ip->nodes[a],ip->n[a],q[a],w[a],dw[a]);
  if ( nharm )
    k= 1 + nharm[(node[0] * (ip->n[1]-1) + node[1]) * (ip->n[2]-1) + node[2]];
  if ( k > kmax ) k= kmax;
  memset(out,0,4 * k * sizeof(double));
  // contract z (value, derivative), then y, then x
  double * gz= work, * gzd= work + k, * gy= work + 2 * k, * gyd= work + 3 * k,
    * gyz= work + 4 * k;
  for (i=0; i < 2; i++)
    for (a=0; a < 3; a++) {
      double wx= w[0][3*i+a], dwx= dw[0][3*i+a];
      memset(gy,0,3 * k * sizeof(double));
      for (j=0; j < 2; j++)
	for (b=0; b < 3; b++) {
	  double wy= w[1][3*j+b], dwy= dw[1][3*j+b];
	  memset(gz,0,2 * k * sizeof(double));
	  for (l=0; l < 2; l++) {
	    const double * restrict block= ip->tables
	      + ((((size_t) (node[0]+i) * ip->n[1] + node[1]+j) * ip->n[2]
		  + node[2]+l) * 27 + a + 3 * b) * ip->k;
	    const double * restrict t0= block, * restrict t1= block + 9 * ip->k,
	      * restrict t2= block + 18 * ip->k;
	    const double w0= w[2][3*l], w1= w[2][3*l+1], w2= w[2][3*l+2];
	    const double d0= dw[2][3*l], d1= dw[2][3*l+1], d2= dw[2][3*l+2];
	    for (m=0; m < k; m++) {
	      gz[m]+= w0 * t0[m] + w1 * t1[m] + w2 * t2[m];
	      gzd[m]+= d0 * t0[m] + d1 * t1[m] + d2 * t2[m];
	    }
	  }
	  for (m=0; m < k; m++) {
	    gy[m]+= wy * gz[m];
	    gyd[m]+= dwy * gz[m];
	    gyz[m]+= wy * gzd[m];
	  }
	}
      for (c=0; c < k; c++) {
	out[c]+= wx * gy[c];
	out[k+c]+= dwx * gy[c];
	out[2*k+c]+= wx * gyd[c];
	out[3*k+c]+= wx * gyz[c];
      }
    }
  return k;
}
//The anomaly map tau + sum_m D_m sin(m tau) and its first two derivatives, and the
//same sums for the derivatives of D_m along three chains, for m = step, 2 step, ...
static void anomalyMap(double tau,int step,int n,const double * restrict D,
		       const double * restrict dD,
		       double * map,double * S,double * dS){
  int m, i;
  double s1= sin(step * tau), c1= cos(step * tau), s= s1, c= c1, tmp, f;
  map[0]= tau, map[1]= 1., map[2]= 0.;
  for (i=0; i < 3; i++) S[i]= 0., dS[i]= 0.;
  for (m=0; m < n; m++) {
    f= step * (m + 1);
    map[0]+= D[m] * s;
    map[1]+= f * D[m] * c;
    map[2]-= f * f * D[m] * s;
    for (i=0; i < 3; i++) {
      S[i]+= dD[3*m+i] * s;
      dS[i]+= f * dD[3*m+i] * c;
    }
    tmp= s * c1 + c * s1;
    c= c * c1 - s * s1;
    s= tmp;
  }
}
//sin(eta) / sin(tau), with its limit deta/dtau at the turning points
static inline double sineRatio(double se,double st,double deta){
  return fabs(st) > 1.e-12 ? se / st : deta;
}
//_kernel_u of actionAngleStaeckelInverse
static void kernel_u(double tau,double a,double e,double L,double ratio,double wu,int n,const double * D,const double * dD,
		     const double * da,const double * de,const double * duc,
		     const double * dwu,double GM,double b,struct libration * lib){
  int i;
  double map[3], S[3], dS[3];
  anomalyMap(tau,1,n,D,dD,map,S,dS);
  double eta= map[0], deta= map[1], d2eta= map[2];
  double se= sin(eta), ce= cos(eta), st= sin(tau), ct= cos(tau);
  double y= 1. - e * ce, beta= b / a, sq0= sqrt(y * (y + 2. * beta));
  double rA= a * sq0, P= sqrt(GM / (a + b)) * a * e / rA;
  double gA= a * e * (y + beta) / sq0, sA= b + a * y, dy= e * se, yb= y + beta;
  double kap= a * e / (a + b), sq= sqrt(L * L + 4. * GM * b);
  double c1= sqrt((1. + e) / (1. - e));
  double c2= sqrt((a * (1. + e) + 2. * b) / (a * (1. - e) + 2. * b));
  double s2= sin(0.5 * eta), cc2= cos(0.5 * eta), t2= s2 / cc2;
  double nwind= rint(eta / (2. * M_PI));
  double Lam= atan(c1 * t2) + L / sq * atan(c2 * t2) + M_PI * nwind * (1. + L / sq);
  double dLam= ( 0.5 * c1 / (cc2 * cc2 + c1 * c1 * s2 * s2)
	   + 0.5 * L / sq * c2 / (cc2 * cc2 + c2 * c2 * s2 * s2) ) * deta;
  double sr= sineRatio(se,st,deta), pA= P * se;
  double pu= pA * gA * sr * deta / wu;
  double drda= y * sA / rA, drde= -a * sA * ce / rA;
  double dlnP= -gA * se / rA;
  double dgA= gA * dy * (1. / yb - yb * a * a / rA / rA);
  double dXa= (dy * sA + y * a * dy) / rA - y * sA * gA * se / rA / rA;
  double dXe= -a * ((a * dy * ce - sA * se) / rA - sA * ce * gA * se / rA / rA);
  double dpu= P * sr / wu * ( ((dlnP * gA + dgA) * se + 2. * gA * ce) * deta * deta
			      - gA * sr * ct * deta + gA * se * d2eta );
  double dpA= P * (dlnP * se + ce) * deta;
  lib->p= pu;
  lib->dp= dpu;
  lib->kappa= P * gA * sr * sr * deta / wu / wu;
  for (i=0; i < 3; i++) {
    double X= drda * da[i] + drde * de[i] + gA * se * S[i];
    lib->angle[i]= pA * X - pu * (duc[i] - dwu[i] * ct);
    if ( i < 2 )
      lib->dangle[i]= dpA * X
	+ pA * ( (dXa * da[i] + dXe * de[i] + (dgA * se + gA * ce) * S[i]) * deta
		 + gA * se * dS[i] )
	- dpu * (duc[i] - dwu[i] * ct) - pu * dwu[i] * st;
  }
  // the angles of the auxiliary
  double thetaA= eta - kap * se, dthetaA= (1. - kap * ce) * deta;
  lib->angle[0]+= thetaA;
  lib->dangle[0]+= dthetaA;
  lib->aux= ratio * thetaA - Lam;
  lib->angle[1]+= lib->aux;
  lib->dangle[1]+= ratio * dthetaA - dLam;
}
//_kernel_v of actionAngleStaeckelInverse
static void kernel_v(double tau,double L,double c,double wv,int n,const double * D,
		     const double * dD,const double * dc,const double * dwv,
		     struct libration * lib){
  int i;
  double map[3], S[3], dS[3];
  anomalyMap(tau,2,n,D,dD,map,S,dS);
  double dzeta= map[1], d2zeta= map[2];
  double sz= sin(map[0]), cz= cos(map[0]), st= sin(tau), ct= cos(tau);
  double sinth2= 1. - c * cz * cz, flux= L * c * sz * sz / sinth2;
  double sr= sineRatio(sz,st,dzeta), pv= L * c * sz * sr * dzeta / (sinth2 * wv);
  double ds2= 2. * c * cz * sz * dzeta;
  double dpv= L * c * sr / wv
    * ( ((2. * cz * dzeta - sr * ct) * dzeta + sz * d2zeta) / sinth2
	- sz * dzeta * ds2 / sinth2 / sinth2 );
  double dA= ((cz * cz - sz * sz) * dzeta * sinth2 - sz * cz * ds2) / sinth2 / sinth2;
  double dflux= L * c * (2. * sz * cz * dzeta * sinth2 - sz * sz * ds2)
    / sinth2 / sinth2;
  lib->p= pv;
  lib->dp= dpv;
  lib->kappa= L * c * sr * sr * dzeta / (sinth2 * wv * wv);
  for (i=0; i < 3; i++) {
    lib->angle[i]= -0.5 * L * sz * cz / sinth2 * dc[i] + flux * S[i]
      + pv * dwv[i] * ct;
    if ( i < 2 )
      lib->dangle[i]= -0.5 * L * dA * dc[i] + dflux * S[i] + flux * dS[i]
	+ dpv * dwv[i] * ct - pv * dwv[i] * st;
  }
  lib->aux= map[0];
  lib->angle[1]+= lib->aux + 0.5 * M_PI;
  lib->dangle[1]+= dzeta;
}
//The anomaly in [0,pi] at which a coordinate is at (center - y) / half-width = x
static inline double anomaly(double x){
  return acos(x > 1. ? 1. : x < -1. ? -1. : x);
}
//Solve for the torus through one point; out is filled if it is found, with work of
//size 18 times the largest number of tables. See actionAngleStaeckelInterp_c.py for out
static void solvePoint(const struct family * f,const double * pt,int maxiter,
		       double * restrict work,double * out){
  int it, i, m, k, nu, nv;
  double A[4*4], N[3][3], duc[3], dlnD[3], dwu[3], dwv[3], da[3], de[3], dc[3];
  double R= pt[0], vR= pt[1], vT= pt[2], z= pt[3], vz= pt[4];
  double Lz= R * vT, ell= fabs(Lz), sgn= Lz < 0. ? -1. : 1.;
  double x= pt[6], y= 0.3, delta= f->delta;
  int kmax= f->U.k > f->V.k ? f->U.k : f->V.k;
  double * T= work, * dDu= work + 4 * kmax, * dDv= work + 7 * kmax,
    * Dv= work + 10 * kmax, * scratch= work + 11 * kmax;
  const double * const * nodes= f->A.nodes;
  struct libration lu, lv;
  bool converged= false, near= false;
  if ( !(ell >= nodes[2][0] && ell <= nodes[2][f->A.n[2]-1] && isfinite(x)) ) return;
  for (it=0; it < maxiter; it++) {
    // The actions and the derivatives of the torus's labels with respect to these
    k= hermite3DEval(&f->A,NULL,f->A.k,x,y,ell,A,scratch);
    double * Ax= A + k, * Ay= A + 2 * k, * AL= A + 3 * k;
    double jr= A[0], jz= A[1], uc= A[2];
    double det= Ax[0] * Ay[1] - Ay[0] * Ax[1];
    N[0][0]= Ay[1] / det, N[0][1]= -Ay[0] / det;
    N[1][0]= -Ax[1] / det, N[1][1]= Ax[0] / det;
    N[0][2]= -(N[0][0] * AL[0] + N[0][1] * AL[1]) * sgn;
    N[1][2]= -(N[1][0] * AL[0] + N[1][1] * AL[1]) * sgn;
    N[2][0]= 0., N[2][1]= 0., N[2][2]= sgn;
    if ( f->A.k > 3 ) delta= A[3];
    for (i=0; i < 3; i++) {
      duc[i]= Ax[2] * N[0][i] + Ay[2] * N[1][i] + AL[2] * N[2][i];
      dlnD[i]= f->A.k > 3 ? (Ax[3] * N[0][i] + Ay[3] * N[1][i] + AL[3] * N[2][i])
	/ delta : 0.;
    }
    // The half-widths and the maps of the two librations (_interp_tables_array)
    double wE= sqrt(x), su= sqrt(1. - y), sv= sqrt(y);
    k= hermite3DEval(&f->V,f->nharmv,near ? kmax : NLOW,wE,sv,ell,T,scratch);
    nv= k - 1;
    double cE= 0.5 / wE, cs= 0.5 / sv;
    double sech= 1. / cosh(T[0]), wv= asin(tanh(T[0]));
    for (i=0; i < 3; i++)
      dwv[i]= sech * (T[k] * N[0][i] * cE + T[2*k] * N[1][i] * cs + T[3*k] * N[2][i]);
    for (m=0; m < nv; m++) {
      Dv[m]= T[1+m];
      for (i=0; i < 3; i++)
	dDv[3*m+i]= T[k+1+m] * N[0][i] * cE + T[2*k+1+m] * N[1][i] * cs
	  + T[3*k+1+m] * N[2][i];
    }
    k= hermite3DEval(&f->U,f->nharmu,near ? kmax : NLOW,wE,su,ell,T,scratch);
    nu= k - 1;
    cs= -0.5 / su;
    double q= T[0] / uc, th= tanh(q), wu= uc * th;
    for (i=0; i < 3; i++)
      dwu[i]= th * duc[i] + (1. - th * th)
	* (T[k] * N[0][i] * cE + T[2*k] * N[1][i] * cs + T[3*k] * N[2][i]
	   - q * duc[i]);
    for (m=0; m < nu; m++)
      for (i=0; i < 3; i++)
	dDu[3*m+i]= T[k+1+m] * N[0][i] * cE + T[2*k+1+m] * N[1][i] * cs
	  + T[3*k+1+m] * N[2][i];
    // The torus of the auxiliary isochrone (_orbital_params2) and its partials
    double L= jz + ell, sq= sqrt(L * L + 4. * f->GM * f->b), CA= 0.5 * (L + sq);
    double a= (jr + CA) * (jr + CA) / f->GM - f->b;
    double e= sqrt(jr * (jr + sq) * (f->GM * a + L * (jr + CA))) / (f->GM * a);
    double c= jz * (jz + 2. * ell) / L / L, ratio= 0.5 * (1. + L / sq);
    double aJ= 2. * (jr + CA) / f->GM, aL= aJ * ratio;
    double F= (a + f->b) / (f->GM * a * a);
    double Fa= -(a + 2. * f->b) / (f->GM * a * a * a);
    double eJ= -0.5 * L * L * Fa * aJ / e;
    double eL= -(L * F + 0.5 * L * L * Fa * aL) / e;
    for (i=0; i < 3; i++) {
      double dL= i == 0 ? 0. : i == 1 ? 1. : sgn;
      da[i]= (i == 0 ? aJ : 0.) + aL * dL;
      de[i]= (i == 0 ? eJ : 0.) + eL * dL;
      dc[i]= 2. * Lz * Lz / L / L / L * dL - (i == 2 ? 2. * Lz / L / L : 0.);
    }
    // The point in the coordinates of this focal length
    double d2= delta * delta, B= R * R + z * z - d2;
    double root= sqrt(B * B + 4. * d2 * R * R);
    double sh2= B > 0. ? 0.5 * (B + root) / d2 : 2. * R * R / (root - B);
    double sn2= B > 0. ? 2. * R * R / (root + B) : 0.5 * (root - B) / d2;
    double sh= sqrt(sh2), ch= sqrt(1. + sh2), sn= sqrt(sn2), cv= z / delta / ch;
    double u= asinh(sh), v= atan2(sn,cv);
    double pu= delta * (vR * ch * sn + vz * sh * cv);
    double pv= delta * (vR * sh * cv - vz * ch * sn);
    double yu= uc - u, yv= 0.5 * M_PI - v;
    double tu= anomaly(yu / wu), tv= anomaly(yv / wv);
    if ( pu < 0. ) tu= 2. * M_PI - tu;
    if ( pv < 0. ) tv= 2. * M_PI - tv;
    kernel_u(tu,a,e,L,ratio,wu,nu,T+1,dDu,da,de,duc,dwu,f->GM,f->b,&lu);
    kernel_v(tv,L,c,wv,nv,Dv,dDv,dc,dwv,&lv);
    // -d(R p_R + z p_z) dln(delta)/dJ is the part of the angles for a focal length
    // that follows the tori (_dilate)
    double den= sh2 + sn2, shc= sh * ch, snc= sn * cv;
    double D= (shc * pu - snc * pv) / den;
    if ( converged ) {
      // the anomalies also from the momenta: precise close to the turning points
      tu= atan2(pu / lu.kappa / wu,yu / wu);
      tv= atan2(pv / lv.kappa / wv,yv / wv);
      if ( tu < 0. ) tu+= 2. * M_PI;
      if ( tv < 0. ) tv+= 2. * M_PI;
      kernel_u(tu,a,e,L,ratio,wu,nu,T+1,dDu,da,de,duc,dwu,f->GM,f->b,&lu);
      kernel_v(tv,L,c,wv,nv,Dv,dDv,dc,dwv,&lv);
      double ang[3];
      for (i=0; i < 3; i++) ang[i]= lu.angle[i] + lv.angle[i] - D * dlnD[i];
      // _point
      ang[2]+= pt[5] + sgn * (lv.aux + 0.5 * M_PI + lu.aux)
	- atan2(Lz / L * cos(lv.aux),-sin(lv.aux));
      out[0]= jr, out[1]= jz, out[2]= ang[0], out[3]= ang[2], out[4]= ang[1];
      out[5]= x, out[6]= y, out[7]= uc, out[8]= wu, out[9]= wv, out[10]= delta;
      for (i=0; i < 3; i++) out[11+i]= N[0][i];
      return;
    }
    double xu= ((1. + 2. * sh2) * lu.p * wu * sin(tu) + shc * lu.dp
		- 2. * D * shc * wu * sin(tu)) / den;
    double xv= -((1. - 2. * sn2) * lv.p * wv * sin(tv) + snc * lv.dp
		 + 2. * D * snc * wv * sin(tv)) / den;
    // Newton's method for the actions with as residuals half the differences in the
    // squared momenta: their derivatives are those of the angles with respect to the
    // anomalies times kappa, because both follow from the generating function
    double gu= 0.5 * (lu.kappa * lu.kappa * (wu - yu) * (wu + yu) - pu * pu);
    double gv= 0.5 * (lv.kappa * lv.kappa * (wv - yv) * (wv + yv) - pv * pv);
    double M00= lu.kappa * (lu.dangle[0] - xu * dlnD[0]);
    double M01= lu.kappa * (lu.dangle[1] - xu * dlnD[1]);
    double M10= lv.kappa * (lv.dangle[0] - xv * dlnD[0]);
    double M11= lv.kappa * (lv.dangle[1] - xv * dlnD[1]);
    det= M00 * M11 - M01 * M10;
    double dJr= -(M11 * gu - M01 * gv) / det, dJz= -(M00 * gv - M10 * gu) / det;
    if ( !isfinite(dJr) || !isfinite(dJz) ) return;
    // Newton's method converges quadratically: the next torus is the solution
    double err= fmax(fabs(dJr),fabs(dJz)) / (jr + jz);
    converged= near && err < 1.e-7;
    near= near || err < NEAR;
    // the step in x (1-y) and x y, in which the actions are close to linear
    double dx= N[0][0] * dJr + N[0][1] * dJz, dy= N[1][0] * dJr + N[1][1] * dJz;
    double X[2]= {x * (1. - y),x * y};
    double new[2]= {X[0] + dx * (1. - y) - x * dy,X[1] + dx * y + x * dy};
    for (i=0; i < 2; i++)
      new[i]= new[i] <= 0. ? 0.1 * X[i] : fmin(new[i],10. * X[i] + 0.05);
    x= new[0] + new[1], y= new[1] / x;
    // (tori outside of the grid are not solutions)
    double xmin= nodes[0][0], xmax= nodes[0][f->A.n[0]-1];
    double ymin= nodes[1][0], ymax= nodes[1][f->A.n[1]-1];
    if ( x > xmax || x < xmin || y > ymax || y < ymin ) converged= false;
    x= fmin(fmax(x,fmax(xmin,1.e-15)),xmax);
    y= fmin(fmax(y,fmax(ymin,1.e-12)),fmin(ymax,1.-1.e-12));
  }
}
static void setHermite3D(struct hermite3D * ip,const int * n,int k,
			 const double * nodes,const double * tables){
  int a;
  ip->k= k;
  ip->tables= tables;
  for (a=0; a < 3; a++) {
    ip->n[a]= n[a];
    ip->nodes[a]= nodes;
    nodes+= n[a];
  }
}
/*
  Find the tori through npt points (columns: see NCOLIN), of a family with, one after
  the other for the interpolants of the actions, the u map, and the v map, in
   - sizes: the numbers of nodes in the three variables and the number of tables
   - nodes: the nodes in the three variables
  params are GM and b of the auxiliary isochrone and the focal length, nharmu and
  nharmv the numbers of harmonics in each cell, and out has NCOLOUT columns
*/
void actionAngleStaeckelInterp_eval(int npt,double * points,int * sizes,
				    double * nodes,double * tablesA,double * tablesU,
				    double * tablesV,int * nharmu,int * nharmv,
				    double * params,int maxiter,double * out){
  int ii;
  struct family f;
  const double * tables[3]= {tablesA,tablesU,tablesV};
  struct hermite3D * ips[3]= {&f.A,&f.U,&f.V};
  for (ii=0; ii < 3; ii++) {
    setHermite3D(ips[ii],sizes + 4 * ii,sizes[4*ii+3],nodes,tables[ii]);
    nodes+= sizes[4*ii] + sizes[4*ii+1] + sizes[4*ii+2];
  }
  f.nharmu= nharmu, f.nharmv= nharmv;
  f.GM= params[0], f.b= params[1], f.delta= params[2];
  int kmax= f.U.k > f.V.k ? f.U.k : f.V.k;
#pragma omp parallel
  {
    double * work= (double *) malloc ( 18 * kmax * sizeof(double) );
#pragma omp for schedule(dynamic,CHUNKSIZE)
    for (ii=0; ii < npt; ii++) {
      int jj;
      for (jj=0; jj < NCOLOUT; jj++) out[NCOLOUT*ii+jj]= NAN;
      solvePoint(&f,points + NCOLIN * ii,maxiter,work,out + NCOLOUT * ii);
    }
    free(work);
  }
}
