// Kernel that evaluates the forces of the potential at n points: in has the
// arrays R, z, phi, and t one after the other, out Rforce, zforce, and phitorque
extern "C" __global__ void forces(int n,const double * in,double * out){
  int ii= blockIdx.x * blockDim.x + threadIdx.x;
  if ( ii >= n ) return;
  double force[3];
  galpy_forces(in[ii],in[n+ii],in[2*n+ii],in[3*n+ii],force);
  for (int jj=0; jj < 3; jj++) out[jj*n+ii]= force[jj];
}
