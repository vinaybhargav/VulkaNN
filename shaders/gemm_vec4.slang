// Vectorized 128x64x16 and 128x128x16 FP32 SGEMM using 128-bit (float4) global loads and stores.
// Requires strideA_k == 1, strideB_n == 1, and M, N, K, offsetA, offsetB, offsetC divisible by 4.

struct GemmParams {
    uint M;
    uint N;
    uint K;
    uint batch_count;
    uint strideA_b;
    uint strideA_m;
    uint strideA_k;
    uint strideB_b;
    uint strideB_k;
    uint strideB_n;
    uint strideC_b;
    uint strideC_m;
    uint strideC_n;
    uint has_bias;
    uint offsetA;
    uint offsetB;
    uint offsetC;
};

[[vk::push_constant]] GemmParams pc;

[[vk::binding(0, 0)]] ByteAddressBuffer A;
[[vk::binding(1, 0)]] ByteAddressBuffer B;
[[vk::binding(2, 0)]] RWByteAddressBuffer C;
[[vk::binding(3, 0)]] ByteAddressBuffer bias_buf;

static const uint TILE_M = 128u;
static const uint TILE_N = 64u;
static const uint BK = 16u;

// Combined into [2] or separate padded arrays:
// smemA: [BK][TILE_M + 1] = 16 * 129 * 4 = 8256 bytes
// smemB: [BK][TILE_N + 4] = 16 * 68 * 4 = 4352 bytes
// Total = 12,608 bytes
static groupshared float smemA[BK][TILE_M + 1u];
static groupshared float smemB[BK][TILE_N + 4u];

[shader("compute")] [numthreads(16, 16, 1)]
void gemm_vec4_t128x64_k16(uint3 lid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const uint batch = gid.z;
    if (batch >= pc.batch_count) return;

    const uint tx = lid.x; // 0..15 (each thread handles 4 consecutive N columns: tx*4 .. tx*4+3)
    const uint ty = lid.y; // 0..15 (each thread handles 8 M rows: ty + i*16)
    const uint tid = ty * 16u + tx;

    const uint bm = gid.y * TILE_M;
    const uint bn = gid.x * TILE_N;

    const uint baseA = pc.offsetA + batch * pc.strideA_b;
    const uint baseB = pc.offsetB + batch * pc.strideB_b;
    const uint baseC = pc.offsetC + batch * pc.strideC_b;

    float acc[8][4];
    [ForceUnroll] for (int i = 0; i < 8; ++i)
        [ForceUnroll] for (int j = 0; j < 4; ++j)
            acc[i][j] = 0.0;

    // A load mapping: 512 float4s across 256 threads -> 2 float4s per thread
    const uint a_row0 = tid >> 2u;
    const uint a_k4_0 = (tid & 3u) << 2u;
    const uint a_row1 = (tid + 256u) >> 2u;
    const uint a_k4_1 = ((tid + 256u) & 3u) << 2u;

    // B load mapping: 256 float4s across 256 threads -> 1 float4 per thread
    const uint b_row = tid >> 4u;
    const uint b_n4 = (tid & 15u) << 2u;

    const uint gm_a0 = bm + a_row0;
    const uint gm_a1 = bm + a_row1;
    const uint gn_b = bn + b_n4;

    const bool full_tile = (bm + TILE_M <= pc.M) && (bn + TILE_N <= pc.N);
    const uint num_tiles = (pc.K + BK - 1u) / BK;

    for (uint t = 0u; t < num_tiles; ++t) {
        const uint kb = t * BK;
        const bool full_k = (kb + BK <= pc.K);

        float4 va0 = float4(0.0);
        float4 va1 = float4(0.0);
        float4 vb0 = float4(0.0);

        if (full_tile && full_k) {
            va0 = A.Load<float4>((baseA + gm_a0 * pc.strideA_m + kb + a_k4_0) * 4u);
            va1 = A.Load<float4>((baseA + gm_a1 * pc.strideA_m + kb + a_k4_1) * 4u);
            vb0 = B.Load<float4>((baseB + (kb + b_row) * pc.strideB_k + gn_b) * 4u);
        } else {
            if (gm_a0 < pc.M && (kb + a_k4_0 + 4u) <= pc.K) {
                va0 = A.Load<float4>((baseA + gm_a0 * pc.strideA_m + kb + a_k4_0) * 4u);
            }
            if (gm_a1 < pc.M && (kb + a_k4_1 + 4u) <= pc.K) {
                va1 = A.Load<float4>((baseA + gm_a1 * pc.strideA_m + kb + a_k4_1) * 4u);
            }
            if ((kb + b_row) < pc.K && (gn_b + 4u) <= pc.N) {
                vb0 = B.Load<float4>((baseB + (kb + b_row) * pc.strideB_k + gn_b) * 4u);
            }
        }

        smemA[a_k4_0 + 0u][a_row0] = va0.x;
        smemA[a_k4_0 + 1u][a_row0] = va0.y;
        smemA[a_k4_0 + 2u][a_row0] = va0.z;
        smemA[a_k4_0 + 3u][a_row0] = va0.w;

        smemA[a_k4_1 + 0u][a_row1] = va1.x;
        smemA[a_k4_1 + 1u][a_row1] = va1.y;
        smemA[a_k4_1 + 2u][a_row1] = va1.z;
        smemA[a_k4_1 + 3u][a_row1] = va1.w;

        smemB[b_row][b_n4 + 0u] = vb0.x;
        smemB[b_row][b_n4 + 1u] = vb0.y;
        smemB[b_row][b_n4 + 2u] = vb0.z;
        smemB[b_row][b_n4 + 3u] = vb0.w;

        GroupMemoryBarrierWithGroupSync();

        [ForceUnroll] for (uint k = 0u; k < BK; ++k) {
            float a_reg[8];
            [ForceUnroll] for (int i = 0; i < 8; ++i) {
                a_reg[i] = smemA[k][ty + uint(i) * 16u];
            }
            float b0 = smemB[k][tx * 4u + 0u];
            float b1 = smemB[k][tx * 4u + 1u];
            float b2 = smemB[k][tx * 4u + 2u];
            float b3 = smemB[k][tx * 4u + 3u];

            [ForceUnroll] for (int i = 0; i < 8; ++i) {
                acc[i][0] = fma(a_reg[i], b0, acc[i][0]);
                acc[i][1] = fma(a_reg[i], b1, acc[i][1]);
                acc[i][2] = fma(a_reg[i], b2, acc[i][2]);
                acc[i][3] = fma(a_reg[i], b3, acc[i][3]);
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    const uint gn = bn + tx * 4u;
    if (gn + 4u <= pc.N) {
        float4 bias4 = float4(0.0);
        if (pc.has_bias != 0u) {
            bias4 = bias_buf.Load<float4>(gn * 4u);
        }
        [ForceUnroll] for (int i = 0; i < 8; ++i) {
            const uint gm = bm + ty + uint(i) * 16u;
            if (gm < pc.M) {
                float4 out4 = float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]) + bias4;
                C.Store<float4>((baseC + gm * pc.strideC_m + gn) * 4u, out4);
            }
        }
    }
}

// 128x128x16 vectorized SGEMM: 256 threads (16x16), each thread computes 8x8 (2 float4s wide x 8 rows)
// smem128A: [16][129] = 8,256 bytes, smem128B: [16][132] = 8,448 bytes -> 16,704 bytes total.
static groupshared float smem128A[16][129];
static groupshared float smem128B[16][132];

[shader("compute")] [numthreads(16, 16, 1)]
void gemm_vec4_t128x128_k16(uint3 lid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const uint batch = gid.z;
    if (batch >= pc.batch_count) return;

    const uint tx = lid.x; // 0..15: 2 float4s per row (tx*4 and tx*4 + 64)
    const uint ty = lid.y; // 0..15: 8 rows (ty + i*16)
    const uint tid = ty * 16u + tx;

    const uint bm = gid.y * 128u;
    const uint bn = gid.x * 128u;

    const uint baseA = pc.offsetA + batch * pc.strideA_b;
    const uint baseB = pc.offsetB + batch * pc.strideB_b;
    const uint baseC = pc.offsetC + batch * pc.strideC_b;

    float acc[8][8];
    [ForceUnroll] for (int i = 0; i < 8; ++i)
        [ForceUnroll] for (int j = 0; j < 8; ++j)
            acc[i][j] = 0.0;

    // A: 128x16 = 512 float4s -> 2 float4s/thread
    const uint a_row0 = tid >> 2u;
    const uint a_k4_0 = (tid & 3u) << 2u;
    const uint a_row1 = (tid + 256u) >> 2u;
    const uint a_k4_1 = ((tid + 256u) & 3u) << 2u;

    // B: 16x128 = 512 float4s -> 2 float4s/thread
    const uint b_row0 = tid >> 5u;
    const uint b_n4_0 = (tid & 31u) << 2u;
    const uint b_row1 = (tid + 256u) >> 5u;
    const uint b_n4_1 = ((tid + 256u) & 31u) << 2u;

    const uint gm_a0 = bm + a_row0;
    const uint gm_a1 = bm + a_row1;
    const uint gn_b0 = bn + b_n4_0;
    const uint gn_b1 = bn + b_n4_1;

    const bool full_tile = (bm + 128u <= pc.M) && (bn + 128u <= pc.N);
    const uint num_tiles = (pc.K + 15u) / 16u;

    for (uint t = 0u; t < num_tiles; ++t) {
        const uint kb = t * 16u;
        const bool full_k = (kb + 16u <= pc.K);

        float4 va0 = float4(0.0);
        float4 va1 = float4(0.0);
        float4 vb0 = float4(0.0);
        float4 vb1 = float4(0.0);

        if (full_tile && full_k) {
            va0 = A.Load<float4>((baseA + gm_a0 * pc.strideA_m + kb + a_k4_0) * 4u);
            va1 = A.Load<float4>((baseA + gm_a1 * pc.strideA_m + kb + a_k4_1) * 4u);
            vb0 = B.Load<float4>((baseB + (kb + b_row0) * pc.strideB_k + gn_b0) * 4u);
            vb1 = B.Load<float4>((baseB + (kb + b_row1) * pc.strideB_k + gn_b1) * 4u);
        } else {
            if (gm_a0 < pc.M && (kb + a_k4_0 + 4u) <= pc.K)
                va0 = A.Load<float4>((baseA + gm_a0 * pc.strideA_m + kb + a_k4_0) * 4u);
            if (gm_a1 < pc.M && (kb + a_k4_1 + 4u) <= pc.K)
                va1 = A.Load<float4>((baseA + gm_a1 * pc.strideA_m + kb + a_k4_1) * 4u);
            if ((kb + b_row0) < pc.K && (gn_b0 + 4u) <= pc.N)
                vb0 = B.Load<float4>((baseB + (kb + b_row0) * pc.strideB_k + gn_b0) * 4u);
            if ((kb + b_row1) < pc.K && (gn_b1 + 4u) <= pc.N)
                vb1 = B.Load<float4>((baseB + (kb + b_row1) * pc.strideB_k + gn_b1) * 4u);
        }

        smem128A[a_k4_0 + 0u][a_row0] = va0.x;
        smem128A[a_k4_0 + 1u][a_row0] = va0.y;
        smem128A[a_k4_0 + 2u][a_row0] = va0.z;
        smem128A[a_k4_0 + 3u][a_row0] = va0.w;
        smem128A[a_k4_1 + 0u][a_row1] = va1.x;
        smem128A[a_k4_1 + 1u][a_row1] = va1.y;
        smem128A[a_k4_1 + 2u][a_row1] = va1.z;
        smem128A[a_k4_1 + 3u][a_row1] = va1.w;

        smem128B[b_row0][b_n4_0 + 0u] = vb0.x;
        smem128B[b_row0][b_n4_0 + 1u] = vb0.y;
        smem128B[b_row0][b_n4_0 + 2u] = vb0.z;
        smem128B[b_row0][b_n4_0 + 3u] = vb0.w;
        smem128B[b_row1][b_n4_1 + 0u] = vb1.x;
        smem128B[b_row1][b_n4_1 + 1u] = vb1.y;
        smem128B[b_row1][b_n4_1 + 2u] = vb1.z;
        smem128B[b_row1][b_n4_1 + 3u] = vb1.w;

        GroupMemoryBarrierWithGroupSync();

        [ForceUnroll] for (uint k = 0u; k < 16u; ++k) {
            float a_reg[8];
            [ForceUnroll] for (int i = 0; i < 8; ++i)
                a_reg[i] = smem128A[k][ty + uint(i) * 16u];

            float b0 = smem128B[k][tx * 4u + 0u];
            float b1 = smem128B[k][tx * 4u + 1u];
            float b2 = smem128B[k][tx * 4u + 2u];
            float b3 = smem128B[k][tx * 4u + 3u];
            float b4 = smem128B[k][tx * 4u + 64u];
            float b5 = smem128B[k][tx * 4u + 65u];
            float b6 = smem128B[k][tx * 4u + 66u];
            float b7 = smem128B[k][tx * 4u + 67u];

            [ForceUnroll] for (int i = 0; i < 8; ++i) {
                acc[i][0] = fma(a_reg[i], b0, acc[i][0]);
                acc[i][1] = fma(a_reg[i], b1, acc[i][1]);
                acc[i][2] = fma(a_reg[i], b2, acc[i][2]);
                acc[i][3] = fma(a_reg[i], b3, acc[i][3]);
                acc[i][4] = fma(a_reg[i], b4, acc[i][4]);
                acc[i][5] = fma(a_reg[i], b5, acc[i][5]);
                acc[i][6] = fma(a_reg[i], b6, acc[i][6]);
                acc[i][7] = fma(a_reg[i], b7, acc[i][7]);
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    const uint gn0 = bn + tx * 4u;
    const uint gn1 = gn0 + 64u;
    float4 bias0 = float4(0.0);
    float4 bias1 = float4(0.0);
    if (pc.has_bias != 0u) {
        if (gn0 + 4u <= pc.N) bias0 = bias_buf.Load<float4>(gn0 * 4u);
        if (gn1 + 4u <= pc.N) bias1 = bias_buf.Load<float4>(gn1 * 4u);
    }

    [ForceUnroll] for (int i = 0; i < 8; ++i) {
        const uint gm = bm + ty + uint(i) * 16u;
        if (gm < pc.M) {
            if (gn0 + 4u <= pc.N) {
                float4 out0 = float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]) + bias0;
                C.Store<float4>((baseC + gm * pc.strideC_m + gn0) * 4u, out0);
            }
            if (gn1 + 4u <= pc.N) {
                float4 out1 = float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]) + bias1;
                C.Store<float4>((baseC + gm * pc.strideC_m + gn1) * 4u, out1);
            }
        }
    }
}
