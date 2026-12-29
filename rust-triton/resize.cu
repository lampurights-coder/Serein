// Serein fixed RGB preprocessing for the RTX 3090. One launch per YOLO frame,
// three for Pillow-compatible antialiased Swin-L. Only the caller owns storage.
#include <cuda_runtime.h>
#include <stdint.h>
using U8 = uint8_t;

// OpenCV-compatible 11-bit linear coefficients and staged integer rounding.
// Boundary handling differs at the left/right and the top/bottom of an image.
struct Pair { int low, high, left, right; };
__device__ inline Pair point(int d, double step, int n, bool horizontal) {
    float p = float((d + 0.5) * step - 0.5);
    int i = __float2int_rd(p);
    float frac = p - i;
    if (horizontal && (i < 0 || i >= n - 1)) frac = 0.f;
    return {max(0,min(i,n-1)),max(0,min(i+1,n-1)),
            __float2int_rn(2048.f*(1.f-frac)),__float2int_rn(2048.f*frac)};
}
__global__ void letterbox(const U8 *in, int w,int h,int nx,int ny,double sx,double sy,float *out) {
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;
    constexpr int n=640;
    if(x>=n || y>=n) return;
    int dx=x-(n-nx)/2, dy=y-(n-ny)/2;
    int at=x+n*y;
    if (dx<0 || dx>=nx || dy<0 || dy>=ny) {
        for (int c=0;c<3;++c) out[at+c*n*n]=__fmul_rn(114.f, 1.0f/255.0f);
        return;
    }
    Pair a=point(dx,sx,w,true), b=point(dy,sy,h,false);
    const U8 *r0=in+3*w*b.low, *r1=in+3*w*b.high;
    #pragma unroll
    for (int c=0;c<3;++c) {
        int lo=a.left*r0[3*a.low+c]+a.right*r0[3*a.high+c];
        int hi=a.left*r1[3*a.low+c]+a.right*r1[3*a.high+c];
        int top=((lo>>4)*b.left)>>16;
        int bottom=((hi>>4)*b.right)>>16;
        out[at+c*n*n]=__fmul_rn(float((top+bottom+2)/4), 1.0f/255.0f);
    }
}
extern "C" int yolo_rgb(const U8* src,int w,int h,int nx,int ny,float* dest,cudaStream_t stream) {
    if(!src||!dest||w<=0||h<=0||w>2048||h>2048||nx<1||nx>640||ny<1||ny>640) return -1;
    letterbox<<<dim3(20,80),dim3(32,8),0,stream>>>(src,w,h,nx,ny,1.0/(double(nx)/w),1.0/(double(ny)/h),dest);
    return int(cudaGetLastError());
}

// Antialiased tent filter. At most ten taps per axis at these canvas sizes.
constexpr int SHIFT=22;
struct Kernel { int start,count,weights[10]; };
__global__ void coefficients(Kernel* table,int w,int h,int nx,int ny) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=nx+ny) return;
    int dst=i<nx?i:i-nx, len=i<nx?w:h, out=i<nx?nx:ny;
    double step=double(len)/out;
    double mid=(dst+0.5)*step, radius=fmax(1.,step);
    int start=max(0,int(mid-radius+0.5)), last=min(len,int(mid+radius+0.5));
    double total=0, values[10];
    for (int j=start;j<last;++j) {
        double d=(double(j)-mid+0.5)*(1./radius);
        double value=fmax(0.,1.-fabs(d));
        values[j-start]=value; total+=value;
    }
    Kernel& k=table[i];
    k.start=start; k.count=last-start;
    for(int j=0;j<k.count;++j) k.weights[j]=int(0.5+(values[j]/total)*(1<<SHIFT));
}
__device__ inline int filter(const U8* data,int step,const Kernel& k) {
    int acc=1<<(SHIFT-1);
    for (int i=0;i<k.count;++i) acc+=data[step*(k.start+i)]*k.weights[i];
    return min(255,acc>>SHIFT);
}
__global__ void horizontal(const U8* src,int w,int h, int nx,const Kernel* table,U8* tmp) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=nx || y>=h) return;
    #pragma unroll
    for (int c=0;c<3;++c) tmp[3*(y*nx+x)+c]=filter(src+3*y*w+c,3,table[x]);
}
__global__ void normalize(const U8* tmp,int nx,int ny,int W,int H,const Kernel* table,float* dest) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=W || y>=H) return;
    const float mu[3]={123.675f,116.28f,103.53f},sigma[3]={58.395f,57.12f,57.375f};
    #pragma unroll
    for(int c=0;c<3;++c) {
        float v=0.f;
        if (x<nx && y<ny) {
            float rgb=float(filter(tmp+3*x+c,3*nx,table[nx+y]));
            v=__fdiv_rn(rgb-mu[c],sigma[c]);
        }
        dest[c*H*W+y*W+x]=v;
    }
}
extern "C" int swin_rgb(const U8* src,int w,int h,int nx,int ny,int W,int H,
                       Kernel* table,U8* tmp,float* dest,cudaStream_t stream) {
    if(!src||!table||!tmp||!dest||nx<=0||ny<=0||nx>W||ny>H||w<=0||h<=0||w>2048||h>2048||
       W>1344||H>1344||w>4*nx||h>4*ny) return -1;
    coefficients<<<(nx+ny+127)/128,128,0,stream>>>(table,w,h,nx,ny);
    if (auto e=cudaGetLastError()) return int(e);
    horizontal<<<dim3((nx+31)/32,(h+7)/8),dim3(32,8),0,stream>>>(src,w,h,nx,table,tmp);
    if (auto e=cudaGetLastError()) return int(e);
    normalize<<<dim3((W+31)/32,(H+7)/8),dim3(32,8),0,stream>>>(tmp,nx,ny,W,H,table,dest);
    return int(cudaGetLastError());
}
static_assert(sizeof(Kernel)==48,"Unexpected layout");
