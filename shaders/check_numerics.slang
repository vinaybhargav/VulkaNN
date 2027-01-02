// Zero-stall GPU NaN/Inf sentinel kernel.
// Scans N elements and atomically records the first non-finite value into a
// 64-byte host-coherent sentinel buffer without any mid-step host sync.

struct CheckNumericsParams
{
    uint n;
    uint offset;
    uint op_id;
    uint kernel_id;
};

[[vk::push_constant]]
CheckNumericsParams pc;

[[vk::binding(0, 0)]]
StructuredBuffer<float> data;

[[vk::binding(1, 0)]]
RWStructuredBuffer<uint> sentinel;

[shader("compute")]
[numthreads(256, 1, 1)]
void check_numerics(uint3 dtid : SV_DispatchThreadID)
{
    uint tid = dtid.x;
    if (tid >= pc.n)
    {
        return;
    }

    float v = data[pc.offset + tid];
    if (isnan(v) || isinf(v))
    {
        uint prev = 0u;
        InterlockedCompareExchange(sentinel[0], 0u, 1u, prev);
        if (prev == 0u)
        {
            sentinel[1] = pc.op_id;
            sentinel[2] = pc.kernel_id;
            sentinel[3] = tid;
            sentinel[4] = asuint(v);
        }
    }
}
