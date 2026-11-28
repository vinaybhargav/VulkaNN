// Native float16 GEMM kernels for VulTorch:
//   - gemm_fp16: 64x64 tiled SIMT GEMM with fp16 storage and fp32 accumulation
//   - matmul_coopmat_fp16: 16x16x16 VK_KHR_cooperative_matrix fp16 GEMM (fp16 storage, fp16/fp32 accum)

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
[[vk::binding(3, 0)]] ByteAddressBuffer Bias;

static const uint TILE_M = 64u;
static const uint TILE_N = 64u;
static const uint TILE_K = 16u;

// Single 2x16x65 shared tile array prevents Slang -O3 from aliasing separate
// identically-shaped groupshared buffers into a single SPIR-V OpVariable.
static groupshared float smem[2][TILE_K][TILE_M + 1u];

[shader("compute")] [numthreads(16, 16, 1)]
void gemm_fp16(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    const uint batch = gid.z;
    if (batch >= pc.batch_count) return;

    const uint baseA = pc.offsetA + batch * pc.strideA_b;
    const uint baseB = pc.offsetB + batch * pc.strideB_b;
    const uint baseC = pc.offsetC + batch * pc.strideC_b;

    const uint wg_m = gid.y * TILE_M;
    const uint wg_n = gid.x * TILE_N;
    const uint ty = ltid.y;
    const uint tx = ltid.x;
    const uint local_idx = ty * 16u + tx;

    float acc[4][4];
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        [unroll]
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    for (uint k_base = 0u; k_base < pc.K; k_base += TILE_K) {
        [unroll]
        for (uint i = 0u; i < 4u; ++i) {
            uint idx = local_idx + i * 256u;
            uint r = idx >> 6u;
            uint c = idx & 63u;

            uint global_m = wg_m + c;
            uint global_k_a = k_base + r;
            float a_val = 0.0f;
            if (global_m < pc.M && global_k_a < pc.K) {
                a_val = float(A.Load<half>((baseA + global_m * pc.strideA_m + global_k_a * pc.strideA_k) * 2u));
            }
            smem[0][r][c] = a_val;

            uint global_k_b = k_base + r;
            uint global_n = wg_n + c;
            float b_val = 0.0f;
            if (global_k_b < pc.K && global_n < pc.N) {
                b_val = float(B.Load<half>((baseB + global_k_b * pc.strideB_k + global_n * pc.strideB_n) * 2u));
            }
            smem[1][r][c] = b_val;
        }

        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint k = 0u; k < TILE_K; ++k) {
            float regA[4];
            float regB[4];
            [unroll]
            for (uint i = 0u; i < 4u; ++i) {
                regA[i] = smem[0][k][ty * 4u + i];
            }
            [unroll]
            for (uint j = 0u; j < 4u; ++j) {
                regB[j] = smem[1][k][tx * 4u + j];
            }
            [unroll]
            for (uint i = 0u; i < 4u; ++i) {
                [unroll]
                for (uint j = 0u; j < 4u; ++j) {
                    acc[i][j] = fma(regA[i], regB[j], acc[i][j]);
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        uint out_m = wg_m + ty * 4u + i;
        if (out_m >= pc.M) continue;
        [unroll]
        for (uint j = 0u; j < 4u; ++j) {
            uint out_n = wg_n + tx * 4u + j;
            if (out_n >= pc.N) continue;
            float val = acc[i][j];
            if (pc.has_bias != 0u) {
                val += float(Bias.Load<half>(out_n * 2u));
            }
            C.Store<half>((baseC + out_m * pc.strideC_m + out_n * pc.strideC_n) * 2u, half(val));
        }
    }
}

static const uint CM_TILE_M = 128u;
static const uint CM_TILE_N = 64u;
static const uint CM_TILE_K = 32u;
static const uint CM_SA_STRIDE = 40u;  // 32 + 8 (16-byte aligned, bank-conflict free)
static const uint CM_SB_STRIDE = 72u;  // 64 + 8
static const uint CM_OUT_STRIDE = 68u; // 64 + 4

static groupshared half cm_sA[CM_TILE_M * CM_SA_STRIDE];
static groupshared half cm_sB[CM_TILE_K * CM_SB_STRIDE];
static groupshared float cm_sOut[64u * CM_OUT_STRIDE];

[shader("compute")] [numthreads(256, 1, 1)]
void matmul_coopmat_fp16(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    const uint batch = gid.z;
    if (batch >= pc.batch_count) return;

    const uint tid = ltid.x;
    const uint wave_size = WaveGetLaneCount();
    const uint num_subgroups = 256u / wave_size;
    const uint sg_id = tid / wave_size;

    const uint sg_cols = (num_subgroups >= 16u) ? 4u : 2u;
    const uint sg_rows = num_subgroups / sg_cols;
    const uint m_tiles = 8u / sg_rows; // 4 for wave64, 2 for wave32/wave16
    const uint n_tiles = 4u / sg_cols; // 2 for wave64/wave32, 1 for wave16
    const uint sg_row_base = (sg_id / sg_cols) * (m_tiles * 16u);
    const uint sg_col_base = (sg_id % sg_cols) * (n_tiles * 16u);

    const uint baseA = pc.offsetA + batch * pc.strideA_b;
    const uint baseB = pc.offsetB + batch * pc.strideB_b;
    const uint baseC = pc.offsetC + batch * pc.strideC_b;

    const uint wg_m = gid.y * CM_TILE_M;
    const uint wg_n = gid.x * CM_TILE_N;

    linalg.CoopMat<float, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixAccumulator> acc[4][2];
    [unroll]
    for (uint rt = 0u; rt < 4u; ++rt) {
        [unroll]
        for (uint ct = 0u; ct < 2u; ++ct) {
            acc[rt][ct].fill(0.0f);
        }
    }

    // Load mapping for cm_sA (128 x 32): 256 threads -> 2 threads per row, 16 elements each
    const uint a_row = tid >> 1u;
    const uint a_col_base = (tid & 1u) * 16u;
    const uint gm_a = wg_m + a_row;
    const bool a_row_valid = (gm_a < pc.M);

    // Load mapping for cm_sB (32 x 64): 256 threads -> 8 threads per row, 8 elements each
    const uint b_row = tid >> 3u;
    const uint b_col_base = (tid & 7u) * 8u;
    const uint gn_b_base = wg_n + b_col_base;

    for (uint k_base = 0u; k_base < pc.K; k_base += CM_TILE_K) {
        const uint gk_a_base = k_base + a_col_base;
        if (a_row_valid && gk_a_base + 16u <= pc.K && ((baseA + gm_a * pc.strideA_m + gk_a_base) & 3u) == 0u) {
            const uint byte_off = (baseA + gm_a * pc.strideA_m + gk_a_base) * 2u;
            const vector<half, 4> a0 = A.Load<vector<half, 4> >(byte_off);
            const vector<half, 4> a1 = A.Load<vector<half, 4> >(byte_off + 8u);
            const vector<half, 4> a2 = A.Load<vector<half, 4> >(byte_off + 16u);
            const vector<half, 4> a3 = A.Load<vector<half, 4> >(byte_off + 24u);
            const uint s_off = a_row * CM_SA_STRIDE + a_col_base;
            cm_sA[s_off + 0u] = a0.x; cm_sA[s_off + 1u] = a0.y; cm_sA[s_off + 2u] = a0.z; cm_sA[s_off + 3u] = a0.w;
            cm_sA[s_off + 4u] = a1.x; cm_sA[s_off + 5u] = a1.y; cm_sA[s_off + 6u] = a1.z; cm_sA[s_off + 7u] = a1.w;
            cm_sA[s_off + 8u] = a2.x; cm_sA[s_off + 9u] = a2.y; cm_sA[s_off + 10u] = a2.z; cm_sA[s_off + 11u] = a2.w;
            cm_sA[s_off + 12u] = a3.x; cm_sA[s_off + 13u] = a3.y; cm_sA[s_off + 14u] = a3.z; cm_sA[s_off + 15u] = a3.w;
        } else {
            [unroll]
            for (uint j = 0u; j < 16u; ++j) {
                const uint gk = gk_a_base + j;
                cm_sA[a_row * CM_SA_STRIDE + a_col_base + j] =
                    (a_row_valid && gk < pc.K) ? A.Load<half>((baseA + gm_a * pc.strideA_m + gk) * 2u) : half(0.0);
            }
        }

        const uint gk_b = k_base + b_row;
        if (gk_b < pc.K && gn_b_base + 8u <= pc.N && ((baseB + gk_b * pc.strideB_k + gn_b_base) & 3u) == 0u) {
            const uint byte_off = (baseB + gk_b * pc.strideB_k + gn_b_base) * 2u;
            const vector<half, 4> b0 = B.Load<vector<half, 4> >(byte_off);
            const vector<half, 4> b1 = B.Load<vector<half, 4> >(byte_off + 8u);
            const uint s_off = b_row * CM_SB_STRIDE + b_col_base;
            cm_sB[s_off + 0u] = b0.x; cm_sB[s_off + 1u] = b0.y; cm_sB[s_off + 2u] = b0.z; cm_sB[s_off + 3u] = b0.w;
            cm_sB[s_off + 4u] = b1.x; cm_sB[s_off + 5u] = b1.y; cm_sB[s_off + 6u] = b1.z; cm_sB[s_off + 7u] = b1.w;
        } else {
            [unroll]
            for (uint j = 0u; j < 8u; ++j) {
                const uint gn = gn_b_base + j;
                cm_sB[b_row * CM_SB_STRIDE + b_col_base + j] =
                    (gk_b < pc.K && gn < pc.N) ? B.Load<half>((baseB + gk_b * pc.strideB_k + gn) * 2u) : half(0.0);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint k_sub = 0u; k_sub < CM_TILE_K; k_sub += 16u) {
            linalg.CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixA> matA[4];
            [unroll]
            for (uint rt = 0u; rt < 4u; ++rt) {
                if (rt < m_tiles) {
                    matA[rt] = linalg.coopMatLoad<half, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixA, linalg.CoopMatMatrixLayout.RowMajor>(
                        cm_sA, (sg_row_base + rt * 16u) * CM_SA_STRIDE + k_sub, CM_SA_STRIDE);
                }
            }
            [unroll]
            for (uint ct = 0u; ct < 2u; ++ct) {
                if (ct < n_tiles) {
                    linalg.CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixB> matB =
                        linalg.coopMatLoad<half, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixB, linalg.CoopMatMatrixLayout.RowMajor>(
                            cm_sB, k_sub * CM_SB_STRIDE + sg_col_base + ct * 16u, CM_SB_STRIDE);
                    [unroll]
                    for (uint rt = 0u; rt < 4u; ++rt) {
                        if (rt < m_tiles) {
                            acc[rt][ct] = linalg.coopMatMulAdd<float, false>(matA[rt], matB, acc[rt][ct]);
                        }
                    }
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    // Flush 128 x 64 output in 2 halves of 64 x 64 to keep shared memory <= 32 KB
    for (uint strip = 0u; strip < 2u; ++strip) {
        const uint strip_row_start = strip * 64u;
        const uint strip_row_end = strip_row_start + 64u;
        [unroll]
        for (uint rt = 0u; rt < 4u; ++rt) {
            if (rt < m_tiles) {
                const uint r_abs = sg_row_base + rt * 16u;
                if (r_abs >= strip_row_start && r_abs < strip_row_end) {
                    [unroll]
                    for (uint ct = 0u; ct < 2u; ++ct) {
                        if (ct < n_tiles) {
                            acc[rt][ct].Store<linalg.CoopMatMatrixLayout.RowMajor>(
                                cm_sOut, (r_abs - strip_row_start) * CM_OUT_STRIDE + sg_col_base + ct * 16u, CM_OUT_STRIDE);
                        }
                    }
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();

        for (uint idx = tid; idx < 64u * CM_TILE_N; idx += 256u) {
            const uint lr = idx >> 6u;
            const uint lc = idx & 63u;
            const uint gm = wg_m + strip_row_start + lr;
            const uint gn = wg_n + lc;
            if (gm < pc.M && gn < pc.N) {
                float val = cm_sOut[lr * CM_OUT_STRIDE + lc];
                if (pc.has_bias != 0u) {
                    val += float(Bias.Load<half>(gn * 2u));
                }
                C.Store<half>((baseC + gm * pc.strideC_m + gn * pc.strideC_n) * 2u, half(val));
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }
}
