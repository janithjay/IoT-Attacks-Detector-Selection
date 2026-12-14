#include <stdint.h>
/* persistence counter: +1 flagged, -1 (floor 0) normal, skip nan(-1); reset at new segment; trigger at K then reset.
   rows are ordered by node then time; seg changes between nodes too. writes trigger row indices, returns count */
int64_t counter(const int8_t* f, const int64_t* seg, int64_t n, int K, int64_t* out){
  int64_t m=0; int c=0; int64_t prev=-1;
  for(int64_t i=0;i<n;i++){
    if(seg[i]!=prev){c=0;prev=seg[i];}
    if(f[i]<0) continue;
    if(f[i]) c++; else if(c>0) c--;
    if(c>=K){out[m++]=i;c=0;}
  }
  return m;
}
/* CUSUM on standardized readings z: S=max(0,S+z-k), trigger at S>=h then reset; reset at segment change */
int64_t cusum(const double* z, const int64_t* seg, int64_t n, double k, double h, int64_t* out){
  int64_t m=0; double S=0; int64_t prev=-1;
  for(int64_t i=0;i<n;i++){
    if(seg[i]!=prev){S=0;prev=seg[i];}
    if(z[i]!=z[i]) continue;
    S+= z[i]-k; if(S<0)S=0;
    if(S>=h){out[m++]=i;S=0;}
  }
  return m;
}
