// k_mxf8_sums.cu: one kind::mxf8f6f4 product (m16n8k32, UE8M0 scales, scale_vec::1X) for each pair
// of operand types, for the sums of 32 products of fp8_bits.c. The layout of s_mxf8_e4m3_1x in
// k_mma_scaled_forms.cu: in[thread*12 + r] = a0 a1 a2 a3 b0 b1 c0 c1 c2 c3 sa sb,
// out[thread*4 + r] = d0 d1 d2 d3.
//
// Build (on the host, no GPU needed):
//   toolkits/cuda-13.5.0/bin/nvcc -arch=sm_120a -O3 -ptx -o k_mxf8_sums.135.sm120a.ptx k_mxf8_sums.cu
#define GI (blockIdx.x * blockDim.x + threadIdx.x)

#define MXF8(name, types)                                                                            \
    extern "C" __global__ void name(const unsigned* in, unsigned* out) {                            \
        const unsigned* x = in + GI * 12;                                                           \
        unsigned d0 = x[6], d1 = x[7], d2 = x[8], d3 = x[9];                                        \
        asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.f32." types     \
                     ".f32.ue8m0 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "  \
                     "%10, {0, 0}, %11, {0, 0};"                                                    \
                     : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)                                       \
                     : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(x[4]), "r"(x[5]),           \
                       "r"(x[10]), "r"(x[11]));                                                     \
        out[GI * 4 + 0] = d0;                                                                       \
        out[GI * 4 + 1] = d1;                                                                       \
        out[GI * 4 + 2] = d2;                                                                       \
        out[GI * 4 + 3] = d3;                                                                       \
    }

MXF8(f8_sums_mxf8_e4m3_e4m3, "e4m3.e4m3")
MXF8(f8_sums_mxf8_e4m3_e5m2, "e4m3.e5m2")
MXF8(f8_sums_mxf8_e5m2_e4m3, "e5m2.e4m3")
MXF8(f8_sums_mxf8_e5m2_e5m2, "e5m2.e5m2")
