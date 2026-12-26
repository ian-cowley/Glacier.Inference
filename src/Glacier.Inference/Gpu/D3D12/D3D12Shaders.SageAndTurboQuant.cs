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
    if (hq >= num_q_heads || num_kv_heads == 0u) return;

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

    /// <summary>
    /// Phase B2-CrossBackend: True 3-bit TurboQuant KV-cache store shader (<c>cs_5_0</c>, <c>head_dim = 64</c>):
    /// applies orthonormal Rademacher + 64-point Walsh-Hadamard transform, packs 2-bit Beta Lloyd-Max MSE +
    /// 1-bit QJL unbiased residual sign bits for <c>K</c> (<c>28 B/slot</c>), and 3-bit Beta Lloyd-Max bit-planes for <c>V</c>.
    /// </summary>
    public const string TurboQuant3KvStore = @"
cbuffer Params : register(b0)
{
    uint num_kv_heads;
    uint pos;
    uint max_seq_len;
    uint seed;
};

StructuredBuffer<float> KIn : register(t0);      // [num_kv_heads, 64]
StructuredBuffer<float> VIn : register(t1);      // [num_kv_heads, 64]
RWByteAddressBuffer KOut : register(u0);         // [num_kv_heads, max_seq_len, 28 bytes] = [q2(16B), qjl(8B), scale_lo/hi(4B)]
RWByteAddressBuffer VOut : register(u1);         // [num_kv_heads, max_seq_len, 28 bytes] = [q3(24B), scale(4B)]

groupshared float s_k[64];
groupshared float s_v[64];
groupshared float s_red[64];
groupshared uint s_q2_bits[64];
groupshared uint s_qjl_bits[64];
groupshared uint s_v3_bits[64];

float RademacherSign(uint h, uint d, uint s)
{
    uint x = (s ^ (h * 1315423911u) ^ (d * 2654435761u));
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return ((x & 1u) == 0u) ? 1.0f : -1.0f;
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint hkv = gid.x;
    uint tid = gtid.x;
    if (hkv >= num_kv_heads || pos >= max_seq_len) return;

    float sgn = RademacherSign(hkv, tid, seed);
    s_k[tid] = KIn[hkv * 64u + tid] * sgn;
    s_v[tid] = VIn[hkv * 64u + tid] * sgn;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint h = 1u; h < 64u; h <<= 1u)
    {
        uint pair = tid ^ h;
        float ks = s_k[tid]; float ko = s_k[pair];
        float vs = s_v[tid]; float vo = s_v[pair];
        float kn = ((tid & h) == 0u) ? (ks + ko) : (ko - ks);
        float vn = ((tid & h) == 0u) ? (vs + vo) : (vo - vs);
        GroupMemoryBarrierWithGroupSync();
        s_k[tid] = kn;
        s_v[tid] = vn;
        GroupMemoryBarrierWithGroupSync();
    }

    float kr = s_k[tid] * 0.125f;
    float vr = s_v[tid] * 0.125f;

    s_red[tid] = kr * kr;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint st = 32u; st > 0u; st >>= 1u) { if (tid < st) s_red[tid] += s_red[tid + st]; GroupMemoryBarrierWithGroupSync(); }
    float k_rms = sqrt(s_red[0] / 64.0f);
    float k_inv = (k_rms > 1e-12f) ? (1.0f / k_rms) : 0.0f;
    float knorm = kr * k_inv;
    uint q2 = (knorm < 0.0f) ? ((knorm < -0.9815988f) ? 0u : 1u) : ((knorm >= 0.9815988f) ? 3u : 2u);
    float c2 = ((q2 == 1u || q2 == 2u) ? 0.4527800f : 1.5104176f) * ((q2 >= 2u) ? 1.0f : -1.0f);
    float resid = kr - c2 * k_rms;
    uint qjl = (resid >= 0.0f) ? 1u : 0u;

    GroupMemoryBarrierWithGroupSync();
    s_red[tid] = resid * resid;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint st2 = 32u; st2 > 0u; st2 >>= 1u) { if (tid < st2) s_red[tid] += s_red[tid + st2]; GroupMemoryBarrierWithGroupSync(); }
    float r_norm = sqrt(s_red[0] / 64.0f);

    GroupMemoryBarrierWithGroupSync();
    s_red[tid] = vr * vr;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint st3 = 32u; st3 > 0u; st3 >>= 1u) { if (tid < st3) s_red[tid] += s_red[tid + st3]; GroupMemoryBarrierWithGroupSync(); }
    float v_rms = sqrt(s_red[0] / 64.0f);
    float v_inv = (v_rms > 1e-12f) ? (1.0f / v_rms) : 0.0f;
    float vnorm = clamp(vr * v_inv, -2.15f, 2.15f);
    uint q3 = (uint)clamp((int)floor((vnorm + 2.15f) * (7.0f / 4.30f) + 0.5f), 0, 7);

    s_q2_bits[tid] = q2;
    s_qjl_bits[tid] = qjl;
    s_v3_bits[tid] = q3;
    GroupMemoryBarrierWithGroupSync();

    uint slot = hkv * max_seq_len + pos;
    uint k_base = slot * 28u;
    uint v_base = slot * 28u;
    if (tid < 4u)
    {
        uint w2 = 0u;
        [unroll]
        for (uint i = 0u; i < 16u; i++) w2 |= (s_q2_bits[tid * 16u + i] & 3u) << (i * 2u);
        KOut.Store(k_base + tid * 4u, w2);
    }
    if (tid < 2u)
    {
        uint wq = 0u;
        [unroll]
        for (uint i = 0u; i < 32u; i++) wq |= (s_qjl_bits[tid * 32u + i] & 1u) << i;
        KOut.Store(k_base + 16u + tid * 4u, wq);
    }
    if (tid == 0u)
    {
        uint sc_pack = (f32tof16(k_rms) & 0xFFFFu) | ((f32tof16(r_norm) & 0xFFFFu) << 16u);
        KOut.Store(k_base + 24u, sc_pack);
        VOut.Store(v_base + 24u, asuint(v_rms));
    }
    if (tid < 6u)
    {
        uint plane = tid >> 1u;
        uint half_idx = tid & 1u;
        uint wp = 0u;
        [unroll]
        for (uint i = 0u; i < 32u; i++) wp |= ((s_v3_bits[half_idx * 32u + i] >> plane) & 1u) << i;
        VOut.Store(v_base + tid * 4u, wp);
    }
}
";

    /// <summary>
    /// Phase B2-CrossBackend: True 3-bit TurboQuant + LeanAttention Stream-K split-sequence partial decode shader
    /// (<c>cs_5_0</c>, <c>head_dim = 64</c>). Each threadgroup evaluates a contiguous KV tile <c>[t_start, t_end)</c>
    /// and writes <c>(partial_m, partial_l, partial_o[64])</c> for associative merge in <see cref="LeanAttentionStreamKMerge"/>.
    /// </summary>
    public const string TurboQuant3LeanAttentionStreamK = @"
cbuffer Params : register(b0)
{
    uint num_q_heads;
    uint num_kv_heads;
    uint seq_len;
    uint max_seq_len;
    uint num_splits;
    uint seed;
    float attn_scale;
    uint pad0;
};

StructuredBuffer<float> Q : register(t0);         // [num_q_heads, 64]
ByteAddressBuffer KPool : register(t1);           // [num_kv_heads, max_seq_len, 28 bytes]
ByteAddressBuffer VPool : register(t2);           // [num_kv_heads, max_seq_len, 28 bytes]
RWStructuredBuffer<float> PartialM : register(u0);// [num_q_heads * num_splits]
RWStructuredBuffer<float> PartialL : register(u1);// [num_q_heads * num_splits]
RWStructuredBuffer<float> PartialO : register(u2);// [num_q_heads * num_splits, 64]

groupshared float s_q[64];
groupshared float s_red[64];
groupshared float s_acc[64];

float RademacherSign(uint h, uint d, uint s)
{
    uint x = (s ^ (h * 1315423911u) ^ (d * 2654435761u));
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return ((x & 1u) == 0u) ? 1.0f : -1.0f;
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint hq = gid.x;
    uint split_id = gid.y;
    uint tid = gtid.x;
    if (hq >= num_q_heads || split_id >= num_splits || num_kv_heads == 0u) return;

    uint hkv = hq / max(1u, num_q_heads / num_kv_heads);
    uint tile_sz = (seq_len + num_splits - 1u) / num_splits;
    uint t_start = split_id * tile_sz;
    uint t_end = min(seq_len, t_start + tile_sz);
    uint out_slot = hq * num_splits + split_id;

    if (t_start >= t_end)
    {
        if (tid == 0u) { PartialM[out_slot] = -3.402823466e+38f; PartialL[out_slot] = 0.0f; }
        PartialO[out_slot * 64u + tid] = 0.0f;
        return;
    }

    s_q[tid] = Q[hq * 64u + tid] * RademacherSign(hkv, tid, seed);
    s_acc[tid] = 0.0f;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint h = 1u; h < 64u; h <<= 1u)
    {
        uint pair = tid ^ h;
        float sv = s_q[tid]; float ov = s_q[pair];
        float nv = ((tid & h) == 0u) ? (sv + ov) : (ov - sv);
        GroupMemoryBarrierWithGroupSync();
        s_q[tid] = nv;
        GroupMemoryBarrierWithGroupSync();
    }
    float q_reg = s_q[tid] * 0.125f;

    float m = -3.402823466e+38f;
    float l = 0.0f;
    uint w_idx = tid >> 4u;
    uint w_shift = (tid & 15u) * 2u;
    uint half_idx = tid >> 5u;
    uint bit_idx = tid & 31u;

    for (uint t = t_start; t < t_end; t++)
    {
        uint slot = hkv * max_seq_len + t;
        uint kb = slot * 28u;
        uint q2_word = KPool.Load(kb + w_idx * 4u);
        uint q2 = (q2_word >> w_shift) & 3u;
        float c2 = ((q2 == 1u || q2 == 2u) ? 0.4527800f : 1.5104176f) * ((q2 >= 2u) ? 1.0f : -1.0f);
        uint qjl_word = KPool.Load(kb + 16u + half_idx * 4u);
        float qjl_s = (((qjl_word >> bit_idx) & 1u) != 0u) ? 1.0f : -1.0f;
        uint sc_pack = KPool.Load(kb + 24u);
        float k_rms = f16tof32(sc_pack & 0xFFFFu);
        float r_norm = f16tof32(sc_pack >> 16u);
        float k_hat = c2 * k_rms + qjl_s * (r_norm * 0.79788456f);

        s_red[tid] = q_reg * k_hat;
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint st = 32u; st > 0u; st >>= 1u) { if (tid < st) s_red[tid] += s_red[tid + st]; GroupMemoryBarrierWithGroupSync(); }

        float score = s_red[0] * attn_scale;
        float m_new = max(m, score);
        float alpha = (l == 0.0f) ? 0.0f : exp(m - m_new);
        float w = exp(score - m_new);

        uint vb = slot * 28u;
        uint b0 = (VPool.Load(vb + half_idx * 4u) >> bit_idx) & 1u;
        uint b1 = (VPool.Load(vb + (2u + half_idx) * 4u) >> bit_idx) & 1u;
        uint b2 = (VPool.Load(vb + (4u + half_idx) * 4u) >> bit_idx) & 1u;
        uint q3 = b0 | (b1 << 1u) | (b2 << 2u);
        float v_rms = asfloat(VPool.Load(vb + 24u));
        float v_val = ((float)q3 * (4.30f / 7.0f) - 2.15f) * v_rms;

        s_acc[tid] = s_acc[tid] * alpha + w * v_val;
        l = l * alpha + w;
        m = m_new;
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0u) { PartialM[out_slot] = m; PartialL[out_slot] = l; }
    PartialO[out_slot * 64u + tid] = s_acc[tid];
}
";

    /// <summary>
    /// Phase B2-CrossBackend: Associative LeanAttention Stream-K online-softmax merge + single inverse FWHT +
    /// Rademacher unflip shader (<c>cs_5_0</c>, <c>head_dim = 64</c>).
    /// </summary>
    public const string LeanAttentionStreamKMerge = @"
cbuffer Params : register(b0)
{
    uint num_q_heads;
    uint num_kv_heads;
    uint num_splits;
    uint seed;
    uint apply_inverse_fwht;
    uint pad0;
    uint pad1;
    uint pad2;
};

StructuredBuffer<float> PartialM : register(t0);
StructuredBuffer<float> PartialL : register(t1);
StructuredBuffer<float> PartialO : register(t2);
RWStructuredBuffer<float> Output : register(u0);

groupshared float s_out[64];

float RademacherSign(uint h, uint d, uint s)
{
    uint x = (s ^ (h * 1315423911u) ^ (d * 2654435761u));
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return ((x & 1u) == 0u) ? 1.0f : -1.0f;
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint hq = gid.x;
    uint tid = gtid.x;
    if (hq >= num_q_heads || num_kv_heads == 0u) return;

    float g_m = -3.402823466e+38f;
    for (uint s = 0u; s < num_splits; s++)
    {
        uint slot = hq * num_splits + s;
        if (PartialL[slot] > 0.0f) g_m = max(g_m, PartialM[slot]);
    }

    float g_l = 0.0f;
    float acc = 0.0f;
    for (uint s = 0u; s < num_splits; s++)
    {
        uint slot = hq * num_splits + s;
        float l_s = PartialL[slot];
        if (l_s > 0.0f)
        {
            float w = exp(PartialM[slot] - g_m);
            g_l += l_s * w;
            acc += PartialO[slot * 64u + tid] * w;
        }
    }

    s_out[tid] = (g_l > 0.0f) ? (acc / g_l) : 0.0f;
    GroupMemoryBarrierWithGroupSync();

    if (apply_inverse_fwht != 0u)
    {
        [unroll]
        for (uint h = 1u; h < 64u; h <<= 1u)
        {
            uint pair = tid ^ h;
            float sv = s_out[tid]; float ov = s_out[pair];
            float nv = ((tid & h) == 0u) ? (sv + ov) : (ov - sv);
            GroupMemoryBarrierWithGroupSync();
            s_out[tid] = nv;
            GroupMemoryBarrierWithGroupSync();
        }
        uint hkv = hq / max(1u, num_q_heads / num_kv_heads);
        s_out[tid] = (s_out[tid] * 0.125f) * RademacherSign(hkv, tid, seed);
    }

    Output[hq * 64u + tid] = s_out[tid];
}
";
}
