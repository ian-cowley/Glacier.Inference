namespace Glacier.Inference.Gpu.D3D12;

/// <summary>
/// Direct3D 12 HLSL Compute Shaders (<c>cs_5_0</c>) for RFC #5 (TurboQuant KV-cache rotated decode attention)
/// and RFC #6 (SageAttention2 SmoothK INT8 <c>QK^T</c> + SmoothV FP32-accumulated <c>PV</c> prefill).
/// </summary>
public static partial class D3D12Shaders
{
    /// <summary>
    /// 64-thread workgroup TurboQuant block-64 attention decode shader:
    /// rotates <c>Q</c> once in <c>groupshared</c> via Walsh-Hadamard, evaluates 4-bit symmetric packed key dot products
    /// with online softmax <c>(m, l)</c>, accumulates weighted rotated values, and applies a single inverse Walsh-Hadamard transform.
    /// </summary>
    public const string TurboQuantAttentionDecode = @"
cbuffer Params : register(b0)
{
    uint num_q_heads;
    uint num_kv_heads;
    uint seq_len;
    uint max_seq_len;
    float attn_scale;
    uint rotate_enabled;
};

ByteAddressBuffer Q : register(t0);
ByteAddressBuffer KPacked : register(t1); // [num_kv_heads, max_seq_len, 32 bytes] (64 x 4-bit codes, bias 8)
StructuredBuffer<float> KScales : register(t2);
ByteAddressBuffer VPacked : register(t3);
StructuredBuffer<float> VScales : register(t4);
RWStructuredBuffer<float> Output : register(u0); // [num_q_heads, 64]

groupshared float s_q[64];
groupshared float s_acc[64];
groupshared float s_red[64];

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint hq = gid.x;
    uint tid = gtid.x;
    if (hq >= num_q_heads) return;

    uint group_size = num_q_heads / num_kv_heads;
    uint hkv = hq / group_size;

    s_q[tid] = asfloat(Q.Load((hq * 64u + tid) * 4u));
    s_acc[tid] = 0.0f;
    GroupMemoryBarrierWithGroupSync();

    // Optional forward 64-point orthonormal Walsh-Hadamard transform on Q (self-inverse, scale = 1/8).
    if (rotate_enabled != 0u)
    {
        [unroll]
        for (uint h = 1u; h < 64u; h <<= 1u)
        {
            uint pair = tid ^ h;
            float self_val = s_q[tid];
            float other_val = s_q[pair];
            float next_val = ((tid & h) == 0u) ? (self_val + other_val) : (other_val - self_val);
            GroupMemoryBarrierWithGroupSync();
            s_q[tid] = next_val;
            GroupMemoryBarrierWithGroupSync();
        }
        s_q[tid] *= 0.125f;
        GroupMemoryBarrierWithGroupSync();
    }

    float q_reg = s_q[tid];
    uint byte_idx = tid >> 1u;
    uint nibble_shift = (tid & 1u) * 4u;
    float m = -3.402823466e+38f;
    float l = 0.0f;

    for (uint t = 0u; t < seq_len; t++)
    {
        uint slot = hkv * max_seq_len + t;
        uint k_word = KPacked.Load(((slot * 32u + byte_idx) & ~3u));
        uint k_byte = (k_word >> (((slot * 32u + byte_idx) & 3u) * 8u)) & 0xFFu;
        int k_code = (int)((k_byte >> nibble_shift) & 0xFu) - 8;

        s_red[tid] = q_reg * (float)k_code;
        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint stride = 32u; stride > 0u; stride >>= 1u)
        {
            if (tid < stride) s_red[tid] += s_red[tid + stride];
            GroupMemoryBarrierWithGroupSync();
        }

        float s = s_red[0] * KScales[slot] * attn_scale;
        if (isfinite(s))
        {
            float m_new = max(m, s);
            float alpha = (l == 0.0f) ? 0.0f : exp(m - m_new);
            float w = exp(s - m_new);

            uint v_word = VPacked.Load(((slot * 32u + byte_idx) & ~3u));
            uint v_byte = (v_word >> (((slot * 32u + byte_idx) & 3u) * 8u)) & 0xFFu;
            int v_code = (int)((v_byte >> nibble_shift) & 0xFu) - 8;

            s_acc[tid] = s_acc[tid] * alpha + w * VScales[slot] * (float)v_code;
            l = l * alpha + w;
            m = m_new;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    s_acc[tid] *= inv_l;
    GroupMemoryBarrierWithGroupSync();

    if (rotate_enabled != 0u)
    {
        [unroll]
        for (uint h = 1u; h < 64u; h <<= 1u)
        {
            uint pair = tid ^ h;
            float self_val = s_acc[tid];
            float other_val = s_acc[pair];
            float next_val = ((tid & h) == 0u) ? (self_val + other_val) : (other_val - self_val);
            GroupMemoryBarrierWithGroupSync();
            s_acc[tid] = next_val;
            GroupMemoryBarrierWithGroupSync();
        }
        s_acc[tid] *= 0.125f;
    }

    Output[hq * 64u + tid] = s_acc[tid];
}
";

    /// <summary>
    /// SageAttention2 INT8 prefill shader (<c>cs_5_0</c>):
    /// computes online-softmax attention using packed signed INT8 <c>Q</c>/<c>K</c> dot products
    /// (<c>dp4a</c>-emulated in SM5.0) and FP32-accumulated SmoothV values with <c>mu_V</c> restoration.
    /// </summary>
    public const string SageAttention2PrefillInt8 = @"
cbuffer Params : register(b0)
{
    uint seq_q;
    uint seq_k;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim; // multiple of 4, <= 256
    uint causal;
    uint query_offset;
    float attn_scale;
};

ByteAddressBuffer QInt8 : register(t0);      // [seq_q, num_q_heads, head_dim] packed 4x sbyte
StructuredBuffer<float> QScales : register(t1);
ByteAddressBuffer KInt8 : register(t2);      // [seq_k, num_kv_heads, head_dim] packed 4x sbyte
StructuredBuffer<float> KScales : register(t3);
StructuredBuffer<float> VCentered : register(t4);
StructuredBuffer<float> MuV : register(t5);  // [num_kv_heads, head_dim]
RWStructuredBuffer<float> Output : register(u0);

int UnpackDp4a(uint a, uint b)
{
    int a0 = (int)(a << 24) >> 24;
    int a1 = (int)(a << 16) >> 24;
    int a2 = (int)(a << 8) >> 24;
    int a3 = (int)a >> 24;
    int b0 = (int)(b << 24) >> 24;
    int b1 = (int)(b << 16) >> 24;
    int b2 = (int)(b << 8) >> 24;
    int b3 = (int)b >> 24;
    return a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}

groupshared float s_red[64];
groupshared float s_acc[256];

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint qi = gid.x;
    uint hq = gid.y;
    uint tid = gtid.x;
    if (qi >= seq_q || hq >= num_q_heads || head_dim == 0u || head_dim > 256u || (head_dim & 3u) != 0u) return;

    uint group_size = num_q_heads / num_kv_heads;
    uint hkv = hq / group_size;
    uint words_per_vec = head_dim >> 2u;
    uint q_row_idx = qi * num_q_heads + hq;
    uint k_limit = (causal != 0u) ? min(seq_k, query_offset + qi + 1u) : seq_k;

    for (uint d = tid; d < head_dim; d += 64u)
        s_acc[d] = 0.0f;
    GroupMemoryBarrierWithGroupSync();

    if (k_limit == 0u)
    {
        for (uint d = tid; d < head_dim; d += 64u)
            Output[q_row_idx * head_dim + d] = 0.0f;
        return;
    }

    float q_scale = QScales[q_row_idx] * attn_scale;
    float m = -3.402823466e+38f;
    float l = 0.0f;

    for (uint ki = 0u; ki < k_limit; ki++)
    {
        uint k_row_idx = ki * num_kv_heads + hkv;
        int partial = 0;
        for (uint wi = tid; wi < words_per_vec; wi += 64u)
        {
            uint q_word = QInt8.Load((q_row_idx * words_per_vec + wi) * 4u);
            uint k_word = KInt8.Load((k_row_idx * words_per_vec + wi) * 4u);
            partial += UnpackDp4a(q_word, k_word);
        }

        s_red[tid] = (float)partial;
        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint stride = 32u; stride > 0u; stride >>= 1u)
        {
            if (tid < stride) s_red[tid] += s_red[tid + stride];
            GroupMemoryBarrierWithGroupSync();
        }

        float s = s_red[0] * (q_scale * KScales[k_row_idx]);
        float m_new = max(m, s);
        float alpha = (ki == 0u) ? 0.0f : exp(m - m_new);
        float w = exp(s - m_new);

        uint v_base = k_row_idx * head_dim;
        for (uint d = tid; d < head_dim; d += 64u)
        {
            s_acc[d] = s_acc[d] * alpha + w * VCentered[v_base + d];
        }
        l = l * alpha + w;
        m = m_new;
        GroupMemoryBarrierWithGroupSync();
    }

    if (l > 0.0f && isfinite(l))
    {
        float inv_l = 1.0f / l;
        uint mu_base = hkv * head_dim;
        for (uint d = tid; d < head_dim; d += 64u)
        {
            Output[q_row_idx * head_dim + d] = s_acc[d] * inv_l + MuV[mu_base + d];
        }
    }
    else
    {
        for (uint d = tid; d < head_dim; d += 64u)
        {
            Output[q_row_idx * head_dim + d] = 0.0f;
        }
    }
}
";
}
