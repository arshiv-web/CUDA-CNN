#include "new_forward.hh"

#define SCALE 1.01606f
#define CONSTANT_MEM_SIZE 3625
#define K 7
#define HI1 72
#define WI1 72
#define HO1 (HI1 - K + 1)
#define WO1 (WI1 - K + 1)
#define C1 1
#define M1 12
#define TILE_W1 32
#define SEM_W1 (TILE_W1 + 6)
#define SQ_T1 (TILE_W1 * TILE_W1)
#define SQ_S1 (SEM_W1 * SEM_W1)
#define GW1 ((WO1 + TILE_W1 - 1) / TILE_W1)

#define TILE_W 27
#define HI2 33
#define WI2 33
#define HO2 (HI2 - K + 1)
#define WO2 (WI2 - K + 1)
#define C2 12
#define M2 24
#define SEM_W2 (TILE_W + 6)
#define SQ_T2 (TILE_W * TILE_W)
#define SQ_S2 (SEM_W2 * SEM_W2)
#define GW2 ((WO2 + TILE_W - 1) / TILE_W)

struct alignas(8) Half4 {
    half2 w01;
    half2 w23;
};

__constant__ Half4 MASK[CONSTANT_MEM_SIZE];

namespace eecs471 {


__launch_bounds__(1024, 2)
__global__ void forward_kernel_A(float *__restrict__ y, float *__restrict__ x)
{
    __shared__ half2 t0[SEM_W1*SEM_W1];
    const int starty = (blockIdx.y) * TILE_W1;  
    const int startx = (blockIdx.x) * TILE_W1;
    const int tid = threadIdx.x + threadIdx.y*TILE_W1;
    
    const float* x_base = x + (blockIdx.z * HI1 * WI1);
    const int sbase = (threadIdx.y * SEM_W1) + threadIdx.x;
    int offset,r,c,gy,gx;
    float2 vec;
    half2 ans0, ans1, ans2, ans3, ans4, ans5, val2;
    Half4 w0,w1,w2;
    const int outx = startx + threadIdx.x;
    const int outy = starty + threadIdx.y;
    float* y_base = y + (outy * WO1 + outx) + (blockIdx.z * M1 * HO1 * WO1);


    ans0 = __float2half2_rn(0.0f);
    ans1 = __float2half2_rn(0.0f);
    ans2 = __float2half2_rn(0.0f);
    ans3 = __float2half2_rn(0.0f);
    ans4 = __float2half2_rn(0.0f);
    ans5 = __float2half2_rn(0.0f);


    #define CONVOLVE(i, j) \
    { \
        offset = (K*i) + (j);\
        val2 = t0[sbase + i*SEM_W1 + j];\
        w0 = MASK[offset]; \
        w1 = MASK[offset + K*K]; \
        w2 = MASK[offset + 2*K*K]; \
        ans0 = __hfma2(val2, w0.w01, ans0); \
        ans1 = __hfma2(val2, w0.w23, ans1); \
        ans2 = __hfma2(val2, w1.w01, ans2); \
        ans3 = __hfma2(val2, w1.w23, ans3); \
        ans4 = __hfma2(val2, w2.w01, ans4); \
        ans5 = __hfma2(val2, w2.w23, ans5); \
    }

    //OLD LOAD
    // const int tid_halo = tid + SQ_T1;
    // const bool has_halo = (tid_halo < SQ_S1);
    // r = tid / (SEM_W1);
    // c = tid % (SEM_W1);
    // gy = starty + r;
    // gx = startx + c;
    // t0[tid] = (gy < HI1 && gx < WI1) ? __float2half2_rn(__ldg(&x_base[gy * WI1 + gx])) : __float2half2_rn(0.0f);
    // if(has_halo) {
    //     r = tid_halo / (SEM_W1);
    //     c = tid_halo % (SEM_W1);
    //     gy = starty + r;
    //     gx = startx + c;
    //     t0[tid_halo] = (gy < HI1 && gx < WI1) ? __float2half2_rn(__ldg(&x_base[gy * WI1 + gx])) : __float2half2_rn(0.0f);
    // }

    //NEW LOAD (Slighty Better)
    if (tid < SQ_S1/2) {
        r = tid / (SEM_W1/2); 
        c = (tid % (SEM_W1/2)) * 2;
        gy = starty + r;
        gx = startx + c;
        int tid2 = 2*tid;
        if (gy < HI1 && gx < WI1 - 1) { 
            vec = reinterpret_cast<const float2*>(&x_base[gy * WI1 + gx])[0];
            t0[tid2]     = __float2half2_rn(vec.x);
            t0[tid2 + 1] = __float2half2_rn(vec.y);
        } 
    }

    __syncthreads();

    if(outx < WO1 && outy < HO1) {
        CONVOLVE(0, 0); CONVOLVE(0, 1); CONVOLVE(0, 2); CONVOLVE(0, 3); CONVOLVE(0, 4); CONVOLVE(0, 5); CONVOLVE(0, 6);
        CONVOLVE(1, 0); CONVOLVE(1, 1); CONVOLVE(1, 2); CONVOLVE(1, 3); CONVOLVE(1, 4); CONVOLVE(1, 5); CONVOLVE(1, 6);
        CONVOLVE(2, 0); CONVOLVE(2, 1); CONVOLVE(2, 2); CONVOLVE(2, 3); CONVOLVE(2, 4); CONVOLVE(2, 5); CONVOLVE(2, 6);
        CONVOLVE(3, 0); CONVOLVE(3, 1); CONVOLVE(3, 2); CONVOLVE(3, 3); CONVOLVE(3, 4); CONVOLVE(3, 5); CONVOLVE(3, 6);
        CONVOLVE(4, 0); CONVOLVE(4, 1); CONVOLVE(4, 2); CONVOLVE(4, 3); CONVOLVE(4, 4); CONVOLVE(4, 5); CONVOLVE(4, 6);
        CONVOLVE(5, 0); CONVOLVE(5, 1); CONVOLVE(5, 2); CONVOLVE(5, 3); CONVOLVE(5, 4); CONVOLVE(5, 5); CONVOLVE(5, 6);
        CONVOLVE(6, 0); CONVOLVE(6, 1); CONVOLVE(6, 2); CONVOLVE(6, 3); CONVOLVE(6, 4); CONVOLVE(6, 5); CONVOLVE(6, 6);
        y_base[0 * HO1 * WO1] = __low2float(ans0);
        y_base[1 * HO1 * WO1] = __high2float(ans0);
        y_base[2 * HO1 * WO1] = __low2float(ans1);
        y_base[3 * HO1 * WO1] = __high2float(ans1);
        y_base[4 * HO1 * WO1] = __low2float(ans2);
        y_base[5 * HO1 * WO1] = __high2float(ans2);
        y_base[6 * HO1 * WO1] = __low2float(ans3);
        y_base[7 * HO1 * WO1] = __high2float(ans3);
        y_base[8 * HO1 * WO1] = __low2float(ans4);
        y_base[9 * HO1 * WO1] = __high2float(ans4);
        y_base[10 * HO1 * WO1] = __low2float(ans5);
        y_base[11 * HO1 * WO1] = __high2float(ans5);\
    }

    #undef CONVOLVE
}

__launch_bounds__(729, 2)
__global__ void forward_kernel_B1(float *__restrict__ y, float *__restrict__ x)
{
    __shared__ half2 t0[2*SEM_W2*SEM_W2];
    const int tid = threadIdx.x + threadIdx.y*TILE_W;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid_halo = tid + SQ_T2;
    const bool has_halo = (tid_halo < SQ_S2);
    float* y_base = y + tid + (blockIdx.x * M2 * HO2 * WO2);
    const float* x_base_0 = x + (blockIdx.x * C2 * HI2 * WI2) + tid;
    const float* x_base_1 = x_base_0 + SQ_T2;
    half2* t1 = t0 + SEM_W2*SEM_W2;
    const int sbase = (ty * SEM_W2) + tx;

    int c_off, offset;
    half2 ans0, ans1, ans2, ans3, ans4, ans5, val2;
    Half4 w0, w1, w2;

    ans0 = __float2half2_rn(0.0f);
    ans1 = __float2half2_rn(0.0f);
    ans2 = __float2half2_rn(0.0f);
    ans3 = __float2half2_rn(0.0f);
    ans4 = __float2half2_rn(0.0f);
    ans5 = __float2half2_rn(0.0f);

    #define LOAD(k, buf) \
    { \
        buf[tid] = __float2half2_rn(__ldg(&x_base_0[(k) * SQ_S2])); \
        if(has_halo) {\
            buf[tid_halo] = __float2half2_rn(__ldg(&x_base_1[(k) * SQ_S2])); \
        } \
    }

    #define CONVOLVE(i, j, t_buf, c_off) \
    { \
        offset = (c_off) + (K*i) + (j);\
        val2 = t_buf[sbase + i*SEM_W2 + j];\
        w0 = MASK[offset]; \
        w1 = MASK[offset + C2*K*K]; \
        w2 = MASK[offset + 2*C2*K*K]; \
        ans0 = __hfma2(val2, w0.w01, ans0); \
        ans1 = __hfma2(val2, w0.w23, ans1); \
        ans2 = __hfma2(val2, w1.w01, ans2); \
        ans3 = __hfma2(val2, w1.w23, ans3); \
        ans4 = __hfma2(val2, w2.w01, ans4); \
        ans5 = __hfma2(val2, w2.w23, ans5); \
    }

    #define CIN(ch, t_buf) \
    {\
        c_off = (ch) * K*K;\
        CONVOLVE(0, 0, t_buf, c_off); CONVOLVE(0, 1, t_buf, c_off); CONVOLVE(0, 2, t_buf, c_off); CONVOLVE(0, 3, t_buf, c_off); CONVOLVE(0, 4, t_buf, c_off); CONVOLVE(0, 5, t_buf, c_off); CONVOLVE(0, 6, t_buf, c_off); \
        CONVOLVE(1, 0, t_buf, c_off); CONVOLVE(1, 1, t_buf, c_off); CONVOLVE(1, 2, t_buf, c_off); CONVOLVE(1, 3, t_buf, c_off); CONVOLVE(1, 4, t_buf, c_off); CONVOLVE(1, 5, t_buf, c_off); CONVOLVE(1, 6, t_buf, c_off); \
        CONVOLVE(2, 0, t_buf, c_off); CONVOLVE(2, 1, t_buf, c_off); CONVOLVE(2, 2, t_buf, c_off); CONVOLVE(2, 3, t_buf, c_off); CONVOLVE(2, 4, t_buf, c_off); CONVOLVE(2, 5, t_buf, c_off); CONVOLVE(2, 6, t_buf, c_off); \
        CONVOLVE(3, 0, t_buf, c_off); CONVOLVE(3, 1, t_buf, c_off); CONVOLVE(3, 2, t_buf, c_off); CONVOLVE(3, 3, t_buf, c_off); CONVOLVE(3, 4, t_buf, c_off); CONVOLVE(3, 5, t_buf, c_off); CONVOLVE(3, 6, t_buf, c_off); \
        CONVOLVE(4, 0, t_buf, c_off); CONVOLVE(4, 1, t_buf, c_off); CONVOLVE(4, 2, t_buf, c_off); CONVOLVE(4, 3, t_buf, c_off); CONVOLVE(4, 4, t_buf, c_off); CONVOLVE(4, 5, t_buf, c_off); CONVOLVE(4, 6, t_buf, c_off); \
        CONVOLVE(5, 0, t_buf, c_off); CONVOLVE(5, 1, t_buf, c_off); CONVOLVE(5, 2, t_buf, c_off); CONVOLVE(5, 3, t_buf, c_off); CONVOLVE(5, 4, t_buf, c_off); CONVOLVE(5, 5, t_buf, c_off); CONVOLVE(5, 6, t_buf, c_off); \
        CONVOLVE(6, 0, t_buf, c_off); CONVOLVE(6, 1, t_buf, c_off); CONVOLVE(6, 2, t_buf, c_off); CONVOLVE(6, 3, t_buf, c_off); CONVOLVE(6, 4, t_buf, c_off); CONVOLVE(6, 5, t_buf, c_off); CONVOLVE(6, 6, t_buf, c_off); \
    }

    LOAD(0, t0); __syncthreads();
    LOAD(1, t1); CIN(0, t0); __syncthreads();
    LOAD(2, t0); CIN(1, t1); __syncthreads();
    LOAD(3, t1); CIN(2, t0); __syncthreads();
    LOAD(4, t0); CIN(3, t1); __syncthreads();
    LOAD(5, t1); CIN(4, t0); __syncthreads();
    LOAD(6, t0); CIN(5, t1); __syncthreads();
    LOAD(7, t1); CIN(6, t0); __syncthreads();
    LOAD(8, t0); CIN(7, t1); __syncthreads();
    LOAD(9, t1); CIN(8, t0); __syncthreads();
    LOAD(10, t0); CIN(9, t1); __syncthreads();
    LOAD(11, t1); CIN(10, t0); __syncthreads();
    CIN(11, t1);

    y_base[0 * HO2 * WO2] = __low2float(ans0);
    y_base[1 * HO2 * WO2] = __high2float(ans0);
    y_base[2 * HO2 * WO2] = __low2float(ans1);
    y_base[3 * HO2 * WO2] = __high2float(ans1);
    y_base[4 * HO2 * WO2] = __low2float(ans2);
    y_base[5 * HO2 * WO2] = __high2float(ans2);
    y_base[6 * HO2 * WO2] = __low2float(ans3);
    y_base[7 * HO2 * WO2] = __high2float(ans3);
    y_base[8 * HO2 * WO2] = __low2float(ans4);
    y_base[9 * HO2 * WO2] = __high2float(ans4);
    y_base[10 * HO2 * WO2] = __low2float(ans5);
    y_base[11 * HO2 * WO2] = __high2float(ans5);

    #undef CIN
    #undef CONVOLVE
    #undef LOAD
}

__launch_bounds__(729, 2)
__global__ void forward_kernel_B2(float *__restrict__ y, float *__restrict__ x)
{
    __shared__ half2 t0[2*SEM_W2*SEM_W2];
    const int tid = threadIdx.x + threadIdx.y*TILE_W;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid_halo = tid + SQ_T2;
    const bool has_halo = (tid_halo < SQ_S2);
    float* y_base = y + tid + (blockIdx.x * M2 * HO2 * WO2);
    const float* x_base_0 = x + (blockIdx.x * C2 * HI2 * WI2) + tid;
    const float* x_base_1 = x_base_0 + SQ_T2;
    const Half4* MASK_base_0 = MASK + 3*(C2*K*K);
    half2* t1 = t0 + SEM_W2*SEM_W2;
    const int sbase = (ty * SEM_W2) + tx;

    int c_off, offset;
    half2 ans0, ans1, ans2, ans3, ans4, ans5, val2;
    Half4 w0, w1, w2;

    ans0 = __float2half2_rn(0.0f);
    ans1 = __float2half2_rn(0.0f);
    ans2 = __float2half2_rn(0.0f);
    ans3 = __float2half2_rn(0.0f);
    ans4 = __float2half2_rn(0.0f);
    ans5 = __float2half2_rn(0.0f);

    #define LOAD(k, buf) \
    { \
        buf[tid] = __float2half2_rn(__ldg(&x_base_0[(k) * SQ_S2])); \
        if(has_halo) {\
            buf[tid_halo] = __float2half2_rn(__ldg(&x_base_1[(k) * SQ_S2])); \
        } \
    }

    #define CONVOLVE(i, j, t_buf, c_off) \
    { \
        offset = (c_off) + (K*i) + (j);\
        val2 = t_buf[sbase + i*SEM_W2 + j];\
        w0 = MASK_base_0[offset]; \
        w1 = MASK_base_0[offset + C2*K*K]; \
        w2 = MASK_base_0[offset + 2*C2*K*K]; \
        ans0 = __hfma2(val2, w0.w01, ans0); \
        ans1 = __hfma2(val2, w0.w23, ans1); \
        ans2 = __hfma2(val2, w1.w01, ans2); \
        ans3 = __hfma2(val2, w1.w23, ans3); \
        ans4 = __hfma2(val2, w2.w01, ans4); \
        ans5 = __hfma2(val2, w2.w23, ans5); \
    }

    #define CIN(ch, t_buf) \
    {\
        c_off = (ch) * K*K;\
        CONVOLVE(0, 0, t_buf, c_off); CONVOLVE(0, 1, t_buf, c_off); CONVOLVE(0, 2, t_buf, c_off); CONVOLVE(0, 3, t_buf, c_off); CONVOLVE(0, 4, t_buf, c_off); CONVOLVE(0, 5, t_buf, c_off); CONVOLVE(0, 6, t_buf, c_off); \
        CONVOLVE(1, 0, t_buf, c_off); CONVOLVE(1, 1, t_buf, c_off); CONVOLVE(1, 2, t_buf, c_off); CONVOLVE(1, 3, t_buf, c_off); CONVOLVE(1, 4, t_buf, c_off); CONVOLVE(1, 5, t_buf, c_off); CONVOLVE(1, 6, t_buf, c_off); \
        CONVOLVE(2, 0, t_buf, c_off); CONVOLVE(2, 1, t_buf, c_off); CONVOLVE(2, 2, t_buf, c_off); CONVOLVE(2, 3, t_buf, c_off); CONVOLVE(2, 4, t_buf, c_off); CONVOLVE(2, 5, t_buf, c_off); CONVOLVE(2, 6, t_buf, c_off); \
        CONVOLVE(3, 0, t_buf, c_off); CONVOLVE(3, 1, t_buf, c_off); CONVOLVE(3, 2, t_buf, c_off); CONVOLVE(3, 3, t_buf, c_off); CONVOLVE(3, 4, t_buf, c_off); CONVOLVE(3, 5, t_buf, c_off); CONVOLVE(3, 6, t_buf, c_off); \
        CONVOLVE(4, 0, t_buf, c_off); CONVOLVE(4, 1, t_buf, c_off); CONVOLVE(4, 2, t_buf, c_off); CONVOLVE(4, 3, t_buf, c_off); CONVOLVE(4, 4, t_buf, c_off); CONVOLVE(4, 5, t_buf, c_off); CONVOLVE(4, 6, t_buf, c_off); \
        CONVOLVE(5, 0, t_buf, c_off); CONVOLVE(5, 1, t_buf, c_off); CONVOLVE(5, 2, t_buf, c_off); CONVOLVE(5, 3, t_buf, c_off); CONVOLVE(5, 4, t_buf, c_off); CONVOLVE(5, 5, t_buf, c_off); CONVOLVE(5, 6, t_buf, c_off); \
        CONVOLVE(6, 0, t_buf, c_off); CONVOLVE(6, 1, t_buf, c_off); CONVOLVE(6, 2, t_buf, c_off); CONVOLVE(6, 3, t_buf, c_off); CONVOLVE(6, 4, t_buf, c_off); CONVOLVE(6, 5, t_buf, c_off); CONVOLVE(6, 6, t_buf, c_off); \
    }

    LOAD(0, t0); __syncthreads();
    LOAD(1, t1); CIN(0, t0); __syncthreads();
    LOAD(2, t0); CIN(1, t1); __syncthreads();
    LOAD(3, t1); CIN(2, t0); __syncthreads();
    LOAD(4, t0); CIN(3, t1); __syncthreads();
    LOAD(5, t1); CIN(4, t0); __syncthreads();
    LOAD(6, t0); CIN(5, t1); __syncthreads();
    LOAD(7, t1); CIN(6, t0); __syncthreads();
    LOAD(8, t0); CIN(7, t1); __syncthreads();
    LOAD(9, t1); CIN(8, t0); __syncthreads();
    LOAD(10, t0); CIN(9, t1); __syncthreads();
    LOAD(11, t1); CIN(10, t0); __syncthreads();
    CIN(11, t1);

    y_base[12 * HO2 * WO2] = __low2float(ans0);
    y_base[13 * HO2 * WO2] = __high2float(ans0);
    y_base[14 * HO2 * WO2] = __low2float(ans1);
    y_base[15 * HO2 * WO2] = __high2float(ans1);
    y_base[16 * HO2 * WO2] = __low2float(ans2);
    y_base[17 * HO2 * WO2] = __high2float(ans2);
    y_base[18 * HO2 * WO2] = __low2float(ans3);
    y_base[19 * HO2 * WO2] = __high2float(ans3);
    y_base[20 * HO2 * WO2] = __low2float(ans4);
    y_base[21 * HO2 * WO2] = __high2float(ans4);
    y_base[22 * HO2 * WO2] = __low2float(ans5);
    y_base[23 * HO2 * WO2] = __high2float(ans5);

    #undef CIN
    #undef CONVOLVE
    #undef LOAD
}

__global__ void repack_weights_kernel_A(Half4* __restrict__ out, const float* __restrict__ in) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3 * C1 * K * K) return;

    int temp = idx;
    int w = temp % K; temp /= K;
    int h = temp % K; temp /= K;
    int m_block = temp; 

    int m_base = m_block * 4;
    int stride_m = C1 * K * K;
    int inner_offset = (h * K) + w;

    float v0 = in[(m_base + 0) * stride_m + inner_offset] * SCALE;
    float v1 = in[(m_base + 1) * stride_m + inner_offset] * SCALE;
    float v2 = in[(m_base + 2) * stride_m + inner_offset] * SCALE;
    float v3 = in[(m_base + 3) * stride_m + inner_offset] * SCALE;

    Half4 packed;
    packed.w01 = __float22half2_rn({v0, v1});
    packed.w23 = __float22half2_rn({v2, v3});
    out[idx] = packed;
}

__global__ void repack_weights_kernel_B(Half4* __restrict__ out, const float* __restrict__ in) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 6 * C2 * K * K) return;

    int temp = idx;
    int w = temp % K; temp /= K;
    int h = temp % K; temp /= K;
    int c = temp % C2; temp /= C2;
    int m_block = temp; 

    int m_base = m_block * 4;
    int stride_m = C2 * K * K;
    int inner_offset = (c * K * K) + (h * K) + w;

    float v0 = in[(m_base + 0) * stride_m + inner_offset] * SCALE;
    float v1 = in[(m_base + 1) * stride_m + inner_offset] * SCALE;
    float v2 = in[(m_base + 2) * stride_m + inner_offset] * SCALE;
    float v3 = in[(m_base + 3) * stride_m + inner_offset] * SCALE;

    Half4 packed;
    packed.w01 = __float22half2_rn({v0, v1});
    packed.w23 = __float22half2_rn({v2, v3});
    out[idx] = packed;
}

torch::Tensor get_packed_weights(const torch::Tensor &w, int C) {
    auto options = torch::TensorOptions().dtype(torch::kHalf).device(w.device());
    torch::Tensor output = torch::empty(w.sizes(), options); 
    if(C == C1) {
        repack_weights_kernel_A<<<(3 * C1 * K * K + 256 - 1) / 256, 256>>>(reinterpret_cast<Half4*>(output.data_ptr()), w.data_ptr<float>());
    } else {
        repack_weights_kernel_B<<<(6 * C2 * K * K + 256 - 1) / 256, 256>>>(reinterpret_cast<Half4*>(output.data_ptr()), w.data_ptr<float>());
    }
    return output;
}

torch::Tensor forward(const torch::Tensor &x, const torch::Tensor &w, int64_t M) {
    const int B = x.size(0);
    const int C = x.size(1);
    const int H = x.size(2);
    const int W = x.size(3);
    const int H_out = H - K + 1;
    const int W_out = W - K + 1;
    int gridX;
    torch::Tensor y;
    torch::Tensor W_in = get_packed_weights(w, C);
    if(C == 1) {
        cudaMemcpyToSymbolAsync(MASK, W_in.data_ptr(), W_in.numel() * sizeof(half), 0, cudaMemcpyDeviceToDevice);
        y = torch::empty({B, M, H_out, W_out}, x.options());
        dim3 gridDim(3, 3, B);
        dim3 blockDim(TILE_W1, TILE_W1, 1);
        forward_kernel_A<<<gridDim, blockDim>>>(y.data_ptr<float>(), x.data_ptr<float>());
    } else {
        cudaMemcpyToSymbolAsync(MASK, W_in.data_ptr(), W_in.numel() * sizeof(half), 0, cudaMemcpyDeviceToDevice);
        y = torch::empty({B, M, H_out, W_out}, x.options());
        dim3 blockDim(TILE_W, TILE_W, 1);
        forward_kernel_B1<<<B, blockDim>>>(y.data_ptr<float>(), x.data_ptr<float>());
        forward_kernel_B2<<<B, blockDim>>>(y.data_ptr<float>(), x.data_ptr<float>());
    }
    return y;
} 

};