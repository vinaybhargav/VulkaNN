// Workgroup-scope Cooperative Matrix 2 FP16 GEMM (VK_NV_cooperative_matrix2)
// Lets the NVIDIA driver stage 64x64x32 tiles through shared memory and async
// pipelines automatically without manual shared-memory boilerplate.

using namespace linalg;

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

[[vk::binding(0, 0)]] StructuredBuffer<half> A;
[[vk::binding(1, 0)]] StructuredBuffer<half> B;
[[vk::binding(2, 0)]] RWStructuredBuffer<half> C;
[[vk::binding(3, 0)]] StructuredBuffer<half> Bias;

static const uint CM2_M = 128u;
static const uint CM2_N = 128u;
static const uint CM2_K = 32u;

[shader("compute")] [numthreads(256, 1, 1)]
void matmul_coopmat2_fp16(uint3 gid : SV_GroupID) {
    const uint batch = gid.z;
    if (batch >= pc.batch_count) return;

    const uint baseA = pc.offsetA + batch * pc.strideA_b;
    const uint baseB = pc.offsetB + batch * pc.strideB_b;
    const uint baseC = pc.offsetC + batch * pc.strideC_b;

    const uint row0 = gid.y * CM2_M;
    const uint col0 = gid.x * CM2_N;
    if (row0 >= pc.M || col0 >= pc.N) return;

    CoopMat<float, MemoryScope.Workgroup, CM2_M, CM2_N, CoopMatMatrixUse.MatrixAccumulator> acc;
    acc.fill(0.0f);

    for (uint k_base = 0u; k_base < pc.K; k_base += CM2_K) {
        CoopMat<half, MemoryScope.Workgroup, CM2_M, CM2_K, CoopMatMatrixUse.MatrixA> matA =
            coopMatLoad<half, MemoryScope.Workgroup, CM2_M, CM2_K, CoopMatMatrixUse.MatrixA, CoopMatMatrixLayout.RowMajor>(
                A, baseA + row0 * pc.strideA_m + k_base, pc.strideA_m);

        CoopMat<half, MemoryScope.Workgroup, CM2_K, CM2_N, CoopMatMatrixUse.MatrixB> matB =
            coopMatLoad<half, MemoryScope.Workgroup, CM2_K, CM2_N, CoopMatMatrixUse.MatrixB, CoopMatMatrixLayout.RowMajor>(
                B, baseB + k_base * pc.strideB_k + col0, pc.strideB_k);

        acc = coopMatMulAdd<float, false>(matA, matB, acc);
    }

    CoopMat<half, MemoryScope.Workgroup, CM2_M, CM2_N, CoopMatMatrixUse.MatrixAccumulator> outMat =
        CoopMat<half, MemoryScope.Workgroup, CM2_M, CM2_N, CoopMatMatrixUse.MatrixAccumulator>(acc);
    outMat.Store<CoopMatMatrixLayout.RowMajor>(C, baseC + row0 * pc.strideC_m + col0, pc.strideC_m);
}
