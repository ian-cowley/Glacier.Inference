namespace Glacier.Inference.Gpu.D3D12;

public static partial class D3D12Shaders
{
    public const string Qwen4HcBroadcastInit = @"
cbuffer Params : register(b0)
{
    uint batch_size;
    uint hc_count;
    uint dim;
};

RWStructuredBuffer<float> x : register(u0);
RWStructuredBuffer<float> r : register(u1);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint hc_dim = hc_count * dim;
    uint total = batch_size * hc_dim;
    if (id.x >= total) return;

    uint t = id.x / hc_dim;
    uint rem = id.x % hc_dim;
    uint d = rem % dim;
    r[id.x] = x[t * dim + d];
}
";

    public const string Qwen4HcStreamRmsNorm = @"
cbuffer Params : register(b0)
{
    uint dim;
    uint hc_count;
    float eps;
    uint has_weight;
};

StructuredBuffer<float> weight : register(t0);
RWStructuredBuffer<float> r : register(u0);
RWStructuredBuffer<float> xn : register(u1);

groupshared float s_sum[256];

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint stream_idx = gid.x;
    uint c = stream_idx % hc_count;
    uint tid = gtid.x;
    uint base_off = stream_idx * dim;

    float local_sum = 0.0f;
    for (uint i = tid; i < dim; i += 256u)
    {
        float v = r[base_off + i];
        local_sum += v * v;
    }
    s_sum[tid] = local_sum;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = 128u; s > 0u; s >>= 1)
    {
        if (tid < s)
        {
            s_sum[tid] += s_sum[tid + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float rrms = rsqrt(s_sum[0] / (float)dim + eps);
    uint w_base = c * dim;
    for (uint j = tid; j < dim; j += 256u)
    {
        float w = has_weight != 0u ? weight[w_base + j] : 1.0f;
        xn[base_off + j] = r[base_off + j] * rrms * w;
    }
}
";

    public const string Qwen4HcScaleSilu = @"
cbuffer Params : register(b0)
{
    uint total_len;
    float inv_hc;
};

RWStructuredBuffer<float> lo : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= total_len) return;
    float z = lo[id.x] * inv_hc;
    lo[id.x] = z / (1.0f + exp(-z));
}
";

    public const string Qwen4HcGateMean = @"
cbuffer Params : register(b0)
{
    uint batch_size;
    uint hc_count;
    uint dim;
    float inv_hc;
};

RWStructuredBuffer<float> xn : register(u0);
RWStructuredBuffer<float> up : register(u1);
RWStructuredBuffer<float> mixed_out : register(u2);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint total = batch_size * dim;
    if (id.x >= total) return;

    uint t = id.x / dim;
    uint d = id.x % dim;
    float acc = 0.0f;

    for (uint c = 0u; c < hc_count; c++)
    {
        uint off = (t * hc_count + c) * dim + d;
        float g = 1.0f / (1.0f + exp(-up[off]));
        acc += xn[off] * g;
    }

    mixed_out[id.x] = acc * inv_hc;
}
";

    public const string Qwen4HcWrite = @"
cbuffer Params : register(b0)
{
    uint batch_size;
    uint hc_count;
    uint dim;
    float inv_hc;
};

RWStructuredBuffer<float> r : register(u0);
RWStructuredBuffer<float> sub_out : register(u1);
RWStructuredBuffer<float> inject : register(u2);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint total = batch_size * dim;
    if (id.x >= total) return;

    uint t = id.x / dim;
    uint d = id.x % dim;
    float sv = sub_out[id.x];

    for (uint c = 0u; c < hc_count; c++)
    {
        float inj = inject[t * hc_count + c];
        float w = 2.0f / (1.0f + exp(-(inj * inv_hc)));
        r[(t * hc_count + c) * dim + d] += w * sv;
    }
}
";

    public const string Qwen3SparseAttention = @"
cbuffer Params : register(b0)
{
    uint n_heads_q;
    uint n_heads_kv;
    uint head_dim;
    uint max_seq_len;
    uint selected_count;
    float attn_scale;
};

StructuredBuffer<uint> selected_ids : register(t0);
RWStructuredBuffer<float> q : register(u0);
RWStructuredBuffer<float> k_cache : register(u1);
RWStructuredBuffer<float> v_cache : register(u2);
RWStructuredBuffer<float> attn_out : register(u3);

groupshared float s_red[256];

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint h = gid.x;
    if (h >= n_heads_q) return;

    uint tid = gtid.x;
    uint group_size = n_heads_q / n_heads_kv;
    uint h_kv = h / group_size;

    float q_d = (tid < head_dim) ? q[h * head_dim + tid] : 0.0f;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint s_i = 0u; s_i < selected_count; s_i++)
    {
        uint t = selected_ids[s_i];
        uint kv_offset = (h_kv * max_seq_len + t) * head_dim + tid;
        float k_d = (tid < head_dim) ? k_cache[kv_offset] : 0.0f;
        float v_d = (tid < head_dim) ? v_cache[kv_offset] : 0.0f;

        s_red[tid] = q_d * k_d;
        GroupMemoryBarrierWithGroupSync();

        if (tid < 128u) s_red[tid] += s_red[tid + 128u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 64u) s_red[tid] += s_red[tid + 64u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 32u) s_red[tid] += s_red[tid + 32u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 16u) s_red[tid] += s_red[tid + 16u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 8u)  s_red[tid] += s_red[tid + 8u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 4u)  s_red[tid] += s_red[tid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 2u)  s_red[tid] += s_red[tid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 1u)  s_red[tid] += s_red[tid + 1u];
        GroupMemoryBarrierWithGroupSync();

        float s_t = s_red[0] * attn_scale;

        float m_new = max(m, s_t);
        float alpha = exp(m - m_new);
        float w_t = exp(s_t - m_new);

        acc = acc * alpha + w_t * v_d;
        l = l * alpha + w_t;
        m = m_new;

        GroupMemoryBarrierWithGroupSync();
    }

    if (tid < head_dim)
    {
        attn_out[h * head_dim + tid] = (l > 0.0f) ? (acc / l) : 0.0f;
    }
}
";

    public const string Qwen3SparseAttentionF16 = @"
cbuffer Params : register(b0)
{
    uint n_heads_q;
    uint n_heads_kv;
    uint head_dim;
    uint max_seq_len;
    uint selected_count;
    float attn_scale;
};

StructuredBuffer<uint> selected_ids : register(t0);
RWStructuredBuffer<float> q : register(u0);
RWStructuredBuffer<uint> k_cache : register(u1);
RWStructuredBuffer<uint> v_cache : register(u2);
RWStructuredBuffer<float> attn_out : register(u3);

groupshared float s_red[256];

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint h = gid.x;
    if (h >= n_heads_q) return;

    uint tid = gtid.x;
    uint group_size = n_heads_q / n_heads_kv;
    uint h_kv = h / group_size;
    uint half_dim = (head_dim + 1u) / 2u;

    float q_d = (tid < head_dim) ? q[h * head_dim + tid] : 0.0f;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint s_i = 0u; s_i < selected_count; s_i++)
    {
        uint t = selected_ids[s_i];
        uint kv_base = (h_kv * max_seq_len + t) * half_dim;
        float k_d = 0.0f;
        float v_d = 0.0f;
        if (tid < head_dim)
        {
            uint pair_idx = tid >> 1;
            uint kp = k_cache[kv_base + pair_idx];
            uint vp = v_cache[kv_base + pair_idx];
            k_d = ((tid & 1u) == 0u) ? f16tof32(kp & 0xFFFFu) : f16tof32(kp >> 16);
            v_d = ((tid & 1u) == 0u) ? f16tof32(vp & 0xFFFFu) : f16tof32(vp >> 16);
        }

        s_red[tid] = q_d * k_d;
        GroupMemoryBarrierWithGroupSync();

        if (tid < 128u) s_red[tid] += s_red[tid + 128u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 64u) s_red[tid] += s_red[tid + 64u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 32u) s_red[tid] += s_red[tid + 32u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 16u) s_red[tid] += s_red[tid + 16u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 8u)  s_red[tid] += s_red[tid + 8u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 4u)  s_red[tid] += s_red[tid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 2u)  s_red[tid] += s_red[tid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 1u)  s_red[tid] += s_red[tid + 1u];
        GroupMemoryBarrierWithGroupSync();

        float s_t = s_red[0] * attn_scale;

        float m_new = max(m, s_t);
        float alpha = exp(m - m_new);
        float w_t = exp(s_t - m_new);

        acc = acc * alpha + w_t * v_d;
        l = l * alpha + w_t;
        m = m_new;

        GroupMemoryBarrierWithGroupSync();
    }

    if (tid < head_dim)
    {
        attn_out[h * head_dim + tid] = (l > 0.0f) ? (acc / l) : 0.0f;
    }
}
";

    public const string Qwen3SparseAttentionQ4_0 = @"
cbuffer Params : register(b0)
{
    uint n_heads_q;
    uint n_heads_kv;
    uint head_dim;
    uint max_seq_len;
    uint selected_count;
    float attn_scale;
};

StructuredBuffer<uint> selected_ids : register(t0);
RWStructuredBuffer<float> q : register(u0);
RWStructuredBuffer<uint> k_cache : register(u1);
RWStructuredBuffer<uint> v_cache : register(u2);
RWStructuredBuffer<float> attn_out : register(u3);

groupshared float s_red[256];

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint h = gid.x;
    if (h >= n_heads_q) return;

    uint tid = gtid.x;
    uint group_size = n_heads_q / n_heads_kv;
    uint h_kv = h / group_size;
    uint nb = (head_dim + 31u) >> 5;
    uint row_uints = nb * 4u + ((nb + 1u) >> 1);

    float q_d = (tid < head_dim) ? q[h * head_dim + tid] : 0.0f;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint s_i = 0u; s_i < selected_count; s_i++)
    {
        uint t = selected_ids[s_i];
        uint row_base = (h_kv * max_seq_len + t) * row_uints;
        float k_d = 0.0f;
        float v_d = 0.0f;
        if (tid < head_dim)
        {
            uint blk = tid >> 5;
            uint elem = tid & 31u;
            uint l_idx = elem & 15u;
            uint shift = ((l_idx & 3u) * 8u) + ((elem >= 16u) ? 4u : 0u);

            uint kw = k_cache[row_base + blk * 4u + (l_idx >> 2)];
            uint ksw = k_cache[row_base + nb * 4u + (blk >> 1)];
            float ks = ((blk & 1u) == 0u) ? f16tof32(ksw & 0xFFFFu) : f16tof32(ksw >> 16);
            k_d = ks * (float)((int)((kw >> shift) & 0xFu) - 8);

            uint vw = v_cache[row_base + blk * 4u + (l_idx >> 2)];
            uint vsw = v_cache[row_base + nb * 4u + (blk >> 1)];
            float vs = ((blk & 1u) == 0u) ? f16tof32(vsw & 0xFFFFu) : f16tof32(vsw >> 16);
            v_d = vs * (float)((int)((vw >> shift) & 0xFu) - 8);
        }

        s_red[tid] = q_d * k_d;
        GroupMemoryBarrierWithGroupSync();

        if (tid < 128u) s_red[tid] += s_red[tid + 128u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 64u) s_red[tid] += s_red[tid + 64u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 32u) s_red[tid] += s_red[tid + 32u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 16u) s_red[tid] += s_red[tid + 16u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 8u)  s_red[tid] += s_red[tid + 8u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 4u)  s_red[tid] += s_red[tid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 2u)  s_red[tid] += s_red[tid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 1u)  s_red[tid] += s_red[tid + 1u];
        GroupMemoryBarrierWithGroupSync();

        float s_t = s_red[0] * attn_scale;

        float m_new = max(m, s_t);
        float alpha = exp(m - m_new);
        float w_t = exp(s_t - m_new);

        acc = acc * alpha + w_t * v_d;
        l = l * alpha + w_t;
        m = m_new;

        GroupMemoryBarrierWithGroupSync();
    }

    if (tid < head_dim)
    {
        attn_out[h * head_dim + tid] = (l > 0.0f) ? (acc / l) : 0.0f;
    }
}
";

    /// <summary>
    /// Symmetric 8-bit (Q8_0) KV Cache Store kernel using race-free per-(h, pos)-row split layout:
    /// <c>nb = (head_dim + 31) / 32</c>, <c>num_pairs = (nb + 1) / 2</c>, <c>row_uints = nb * 8 + num_pairs</c>.
    /// First <c>nb * 8</c> uints store signed int8 quants (4 per uint); last <c>num_pairs</c> uints store packed FP16 scale pairs.
    /// Dispatches <c>(n_heads_kv * num_pairs, 1, 1)</c> threadgroups of 64 threads.
    /// </summary>
    public const string KvCacheStoreQ8_0 = @"
cbuffer Params : register(b0)
{
    uint n_heads_kv;
    uint head_dim;
    uint max_seq_len;
    uint pos;
};

RWStructuredBuffer<float> k : register(u0);
RWStructuredBuffer<float> v : register(u1);
RWStructuredBuffer<uint> k_cache : register(u2);
RWStructuredBuffer<uint> v_cache : register(u3);

groupshared float s_kmax[64];
groupshared float s_vmax[64];
groupshared uint s_kq[64];
groupshared uint s_vq[64];
groupshared uint s_sk[2];
groupshared uint s_sv[2];

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    if (pos >= max_seq_len) return;

    uint nb = (head_dim + 31u) >> 5;
    uint num_pairs = (nb + 1u) >> 1;
    uint h = gid.x / num_pairs;
    uint pair_idx = gid.x % num_pairs;
    if (h >= n_heads_kv) return;

    uint tid = gtid.x;
    uint sub = tid >> 5;
    uint lane = tid & 31u;
    uint blk = pair_idx * 2u + sub;
    bool valid_blk = (blk < nb);
    uint d = blk * 32u + lane;

    float kv = (valid_blk && d < head_dim) ? k[h * head_dim + d] : 0.0f;
    float vv = (valid_blk && d < head_dim) ? v[h * head_dim + d] : 0.0f;

    s_kmax[tid] = isfinite(kv) ? abs(kv) : (isinf(kv) ? 8319008.0f : 0.0f);
    s_vmax[tid] = isfinite(vv) ? abs(vv) : (isinf(vv) ? 8319008.0f : 0.0f);
    GroupMemoryBarrierWithGroupSync();

    if (lane < 16u) { s_kmax[tid] = max(s_kmax[tid], s_kmax[tid + 16u]); s_vmax[tid] = max(s_vmax[tid], s_vmax[tid + 16u]); }
    GroupMemoryBarrierWithGroupSync();
    if (lane < 8u)  { s_kmax[tid] = max(s_kmax[tid], s_kmax[tid + 8u]);  s_vmax[tid] = max(s_vmax[tid], s_vmax[tid + 8u]); }
    GroupMemoryBarrierWithGroupSync();
    if (lane < 4u)  { s_kmax[tid] = max(s_kmax[tid], s_kmax[tid + 4u]);  s_vmax[tid] = max(s_vmax[tid], s_vmax[tid + 4u]); }
    GroupMemoryBarrierWithGroupSync();
    if (lane < 2u)  { s_kmax[tid] = max(s_kmax[tid], s_kmax[tid + 2u]);  s_vmax[tid] = max(s_vmax[tid], s_vmax[tid + 2u]); }
    GroupMemoryBarrierWithGroupSync();
    if (lane < 1u)  { s_kmax[tid] = max(s_kmax[tid], s_kmax[tid + 1u]);  s_vmax[tid] = max(s_vmax[tid], s_vmax[tid + 1u]); }
    GroupMemoryBarrierWithGroupSync();

    float amax_k = min(s_kmax[sub * 32u], 8319008.0f);
    float amax_v = min(s_vmax[sub * 32u], 8319008.0f);

    float dk_raw = clamp(amax_k / 127.0f, 0.0f, 65504.0f);
    float dv_raw = clamp(amax_v / 127.0f, 0.0f, 65504.0f);
    if (!isfinite(dk_raw)) dk_raw = 65504.0f;
    if (!isfinite(dv_raw)) dv_raw = 65504.0f;
    uint hk = f32tof16(dk_raw);
    uint hv = f32tof16(dv_raw);
    float dk = f16tof32(hk);
    float dv = f16tof32(hv);

    float inv_dk = (dk > 0.0f) ? (1.0f / dk) : 0.0f;
    float inv_dv = (dv > 0.0f) ? (1.0f / dv) : 0.0f;

    int qk = isnan(kv) ? 0 : (isinf(kv) ? (kv > 0.0f ? 127 : -127) : ((dk > 0.0f) ? clamp((int)round(kv * inv_dk), -127, 127) : 0));
    int qv = isnan(vv) ? 0 : (isinf(vv) ? (vv > 0.0f ? 127 : -127) : ((dv > 0.0f) ? clamp((int)round(vv * inv_dv), -127, 127) : 0));

    s_kq[tid] = (uint)(qk & 0xFF);
    s_vq[tid] = (uint)(qv & 0xFF);
    if (lane == 0u)
    {
        s_sk[sub] = valid_blk ? (hk & 0xFFFFu) : 0u;
        s_sv[sub] = valid_blk ? (hv & 0xFFFFu) : 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint row_uints = nb * 8u + num_pairs;
    uint row_base = (h * max_seq_len + pos) * row_uints;

    if (valid_blk && lane < 8u)
    {
        uint b_base = sub * 32u + lane * 4u;
        k_cache[row_base + blk * 8u + lane] =
            s_kq[b_base + 0u] |
            (s_kq[b_base + 1u] << 8) |
            (s_kq[b_base + 2u] << 16) |
            (s_kq[b_base + 3u] << 24);

        v_cache[row_base + blk * 8u + lane] =
            s_vq[b_base + 0u] |
            (s_vq[b_base + 1u] << 8) |
            (s_vq[b_base + 2u] << 16) |
            (s_vq[b_base + 3u] << 24);
    }

    if (tid == 0u)
    {
        k_cache[row_base + nb * 8u + pair_idx] = (s_sk[0] & 0xFFFFu) | ((s_sk[1] & 0xFFFFu) << 16);
        v_cache[row_base + nb * 8u + pair_idx] = (s_sv[0] & 0xFFFFu) | ((s_sv[1] & 0xFFFFu) << 16);
    }
}
";

    public const string Qwen3AttentionQ8_0 = @"
cbuffer Params : register(b0)
{
    uint n_heads_q;
    uint n_heads_kv;
    uint head_dim;
    uint max_seq_len;
    uint pos;
    float attn_scale;
};

RWStructuredBuffer<float> q : register(u0);
RWStructuredBuffer<uint> k_cache : register(u1);
RWStructuredBuffer<uint> v_cache : register(u2);
RWStructuredBuffer<float> attn_out : register(u3);

groupshared float s_red[256];

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint h = gid.x;
    if (h >= n_heads_q) return;

    uint tid = gtid.x;
    uint group_size = n_heads_q / n_heads_kv;
    uint h_kv = h / group_size;
    uint nb = (head_dim + 31u) >> 5;
    uint row_uints = nb * 8u + ((nb + 1u) >> 1);

    float q_d = (tid < head_dim) ? q[h * head_dim + tid] : 0.0f;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint t = 0u; t <= pos; t++)
    {
        uint row_base = (h_kv * max_seq_len + t) * row_uints;
        float k_d = 0.0f;
        float v_d = 0.0f;
        if (tid < head_dim)
        {
            uint blk = tid >> 5;
            uint elem = tid & 31u;
            uint w_off = row_base + blk * 8u + (elem >> 2);
            uint s_off = row_base + nb * 8u + (blk >> 1);
            uint shift = 24u - (elem & 3u) * 8u;

            uint kw = k_cache[w_off];
            uint ksw = k_cache[s_off];
            float ks = ((blk & 1u) == 0u) ? f16tof32(ksw & 0xFFFFu) : f16tof32(ksw >> 16);
            int kq = ((int)(kw << shift)) >> 24;
            k_d = ks * (float)kq;

            uint vw = v_cache[w_off];
            uint vsw = v_cache[s_off];
            float vs = ((blk & 1u) == 0u) ? f16tof32(vsw & 0xFFFFu) : f16tof32(vsw >> 16);
            int vq = ((int)(vw << shift)) >> 24;
            v_d = vs * (float)vq;
        }

        s_red[tid] = q_d * k_d;
        GroupMemoryBarrierWithGroupSync();

        if (tid < 128u) s_red[tid] += s_red[tid + 128u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 64u) s_red[tid] += s_red[tid + 64u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 32u) s_red[tid] += s_red[tid + 32u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 16u) s_red[tid] += s_red[tid + 16u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 8u)  s_red[tid] += s_red[tid + 8u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 4u)  s_red[tid] += s_red[tid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 2u)  s_red[tid] += s_red[tid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 1u)  s_red[tid] += s_red[tid + 1u];
        GroupMemoryBarrierWithGroupSync();

        float s_t = s_red[0] * attn_scale;

        float m_new = max(m, s_t);
        float alpha = exp(m - m_new);
        float w_t = exp(s_t - m_new);

        acc = acc * alpha + w_t * v_d;
        l = l * alpha + w_t;
        m = m_new;

        GroupMemoryBarrierWithGroupSync();
    }

    if (tid < head_dim)
    {
        attn_out[h * head_dim + tid] = (l > 0.0f) ? (acc / l) : 0.0f;
    }
}
";

    public const string Qwen3SparseAttentionQ8_0 = @"
cbuffer Params : register(b0)
{
    uint n_heads_q;
    uint n_heads_kv;
    uint head_dim;
    uint max_seq_len;
    uint selected_count;
    float attn_scale;
};

StructuredBuffer<uint> selected_ids : register(t0);
RWStructuredBuffer<float> q : register(u0);
RWStructuredBuffer<uint> k_cache : register(u1);
RWStructuredBuffer<uint> v_cache : register(u2);
RWStructuredBuffer<float> attn_out : register(u3);

groupshared float s_red[256];

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint h = gid.x;
    if (h >= n_heads_q) return;

    uint tid = gtid.x;
    uint group_size = n_heads_q / n_heads_kv;
    uint h_kv = h / group_size;
    uint nb = (head_dim + 31u) >> 5;
    uint row_uints = nb * 8u + ((nb + 1u) >> 1);

    float q_d = (tid < head_dim) ? q[h * head_dim + tid] : 0.0f;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint s_i = 0u; s_i < selected_count; s_i++)
    {
        uint t = selected_ids[s_i];
        uint row_base = (h_kv * max_seq_len + t) * row_uints;
        float k_d = 0.0f;
        float v_d = 0.0f;
        if (tid < head_dim)
        {
            uint blk = tid >> 5;
            uint elem = tid & 31u;
            uint w_off = row_base + blk * 8u + (elem >> 2);
            uint s_off = row_base + nb * 8u + (blk >> 1);
            uint shift = 24u - (elem & 3u) * 8u;

            uint kw = k_cache[w_off];
            uint ksw = k_cache[s_off];
            float ks = ((blk & 1u) == 0u) ? f16tof32(ksw & 0xFFFFu) : f16tof32(ksw >> 16);
            int kq = ((int)(kw << shift)) >> 24;
            k_d = ks * (float)kq;

            uint vw = v_cache[w_off];
            uint vsw = v_cache[s_off];
            float vs = ((blk & 1u) == 0u) ? f16tof32(vsw & 0xFFFFu) : f16tof32(vsw >> 16);
            int vq = ((int)(vw << shift)) >> 24;
            v_d = vs * (float)vq;
        }

        s_red[tid] = q_d * k_d;
        GroupMemoryBarrierWithGroupSync();

        if (tid < 128u) s_red[tid] += s_red[tid + 128u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 64u) s_red[tid] += s_red[tid + 64u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 32u) s_red[tid] += s_red[tid + 32u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 16u) s_red[tid] += s_red[tid + 16u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 8u)  s_red[tid] += s_red[tid + 8u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 4u)  s_red[tid] += s_red[tid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 2u)  s_red[tid] += s_red[tid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 1u)  s_red[tid] += s_red[tid + 1u];
        GroupMemoryBarrierWithGroupSync();

        float s_t = s_red[0] * attn_scale;

        float m_new = max(m, s_t);
        float alpha = exp(m - m_new);
        float w_t = exp(s_t - m_new);

        acc = acc * alpha + w_t * v_d;
        l = l * alpha + w_t;
        m = m_new;

        GroupMemoryBarrierWithGroupSync();
    }

    if (tid < head_dim)
    {
        attn_out[h * head_dim + tid] = (l > 0.0f) ? (acc / l) : 0.0f;
    }
}
";

    public const string Qwen3SparseAttentionTieredFp32 = @"
cbuffer Params : register(b0)
{
    uint n_heads_q;
    uint n_heads_kv;
    uint head_dim;
    uint resident_cap;
    uint stage_cap;
    uint selected_count;
    float attn_scale;
};

StructuredBuffer<uint> selected_ids : register(t0);
StructuredBuffer<float> k_stage : register(t1);
StructuredBuffer<float> v_stage : register(t2);
RWStructuredBuffer<float> q : register(u0);
RWStructuredBuffer<float> k_cache : register(u1);
RWStructuredBuffer<float> v_cache : register(u2);
RWStructuredBuffer<float> attn_out : register(u3);

groupshared float s_red[256];

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint h = gid.x;
    if (h >= n_heads_q) return;

    uint tid = gtid.x;
    uint group_size = n_heads_q / n_heads_kv;
    uint h_kv = h / group_size;

    float q_d = (tid < head_dim) ? q[h * head_dim + tid] : 0.0f;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint s_i = 0u; s_i < selected_count; s_i++)
    {
        uint entry = selected_ids[s_i];
        bool is_staged = (entry & 0x80000000u) != 0u;
        uint slot = entry & 0x7FFFFFFFu;
        uint cap = is_staged ? stage_cap : resident_cap;
        uint kv_offset = (h_kv * cap + slot) * head_dim + tid;
        float k_d = 0.0f;
        float v_d = 0.0f;
        if (tid < head_dim)
        {
            [branch]
            if (is_staged)
            {
                k_d = k_stage[kv_offset];
                v_d = v_stage[kv_offset];
            }
            else
            {
                k_d = k_cache[kv_offset];
                v_d = v_cache[kv_offset];
            }
        }

        s_red[tid] = q_d * k_d;
        GroupMemoryBarrierWithGroupSync();

        if (tid < 128u) s_red[tid] += s_red[tid + 128u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 64u) s_red[tid] += s_red[tid + 64u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 32u) s_red[tid] += s_red[tid + 32u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 16u) s_red[tid] += s_red[tid + 16u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 8u)  s_red[tid] += s_red[tid + 8u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 4u)  s_red[tid] += s_red[tid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 2u)  s_red[tid] += s_red[tid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 1u)  s_red[tid] += s_red[tid + 1u];
        GroupMemoryBarrierWithGroupSync();

        float s_t = s_red[0] * attn_scale;

        float m_new = max(m, s_t);
        float alpha = exp(m - m_new);
        float w_t = exp(s_t - m_new);

        acc = acc * alpha + w_t * v_d;
        l = l * alpha + w_t;
        m = m_new;

        GroupMemoryBarrierWithGroupSync();
    }

    if (tid < head_dim)
    {
        attn_out[h * head_dim + tid] = (l > 0.0f) ? (acc / l) : 0.0f;
    }
}
";

    public const string Qwen3SparseAttentionTieredF16 = @"
cbuffer Params : register(b0)
{
    uint n_heads_q;
    uint n_heads_kv;
    uint head_dim;
    uint resident_cap;
    uint stage_cap;
    uint selected_count;
    float attn_scale;
};

StructuredBuffer<uint> selected_ids : register(t0);
StructuredBuffer<uint> k_stage : register(t1);
StructuredBuffer<uint> v_stage : register(t2);
RWStructuredBuffer<float> q : register(u0);
RWStructuredBuffer<uint> k_cache : register(u1);
RWStructuredBuffer<uint> v_cache : register(u2);
RWStructuredBuffer<float> attn_out : register(u3);

groupshared float s_red[256];

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint h = gid.x;
    if (h >= n_heads_q) return;

    uint tid = gtid.x;
    uint group_size = n_heads_q / n_heads_kv;
    uint h_kv = h / group_size;
    uint half_dim = (head_dim + 1u) / 2u;

    float q_d = (tid < head_dim) ? q[h * head_dim + tid] : 0.0f;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint s_i = 0u; s_i < selected_count; s_i++)
    {
        uint entry = selected_ids[s_i];
        bool is_staged = (entry & 0x80000000u) != 0u;
        uint slot = entry & 0x7FFFFFFFu;
        uint cap = is_staged ? stage_cap : resident_cap;
        uint kv_base = (h_kv * cap + slot) * half_dim;

        float k_d = 0.0f;
        float v_d = 0.0f;
        if (tid < head_dim)
        {
            uint pair_idx = tid >> 1;
            uint kp, vp;
            [branch]
            if (is_staged)
            {
                kp = k_stage[kv_base + pair_idx];
                vp = v_stage[kv_base + pair_idx];
            }
            else
            {
                kp = k_cache[kv_base + pair_idx];
                vp = v_cache[kv_base + pair_idx];
            }
            k_d = ((tid & 1u) == 0u) ? f16tof32(kp & 0xFFFFu) : f16tof32(kp >> 16);
            v_d = ((tid & 1u) == 0u) ? f16tof32(vp & 0xFFFFu) : f16tof32(vp >> 16);
        }

        s_red[tid] = q_d * k_d;
        GroupMemoryBarrierWithGroupSync();

        if (tid < 128u) s_red[tid] += s_red[tid + 128u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 64u) s_red[tid] += s_red[tid + 64u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 32u) s_red[tid] += s_red[tid + 32u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 16u) s_red[tid] += s_red[tid + 16u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 8u)  s_red[tid] += s_red[tid + 8u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 4u)  s_red[tid] += s_red[tid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 2u)  s_red[tid] += s_red[tid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 1u)  s_red[tid] += s_red[tid + 1u];
        GroupMemoryBarrierWithGroupSync();

        float s_t = s_red[0] * attn_scale;

        float m_new = max(m, s_t);
        float alpha = exp(m - m_new);
        float w_t = exp(s_t - m_new);

        acc = acc * alpha + w_t * v_d;
        l = l * alpha + w_t;
        m = m_new;

        GroupMemoryBarrierWithGroupSync();
    }

    if (tid < head_dim)
    {
        attn_out[h * head_dim + tid] = (l > 0.0f) ? (acc / l) : 0.0f;
    }
}
";

    public const string Qwen3SparseAttentionTieredQ8_0 = @"
cbuffer Params : register(b0)
{
    uint n_heads_q;
    uint n_heads_kv;
    uint head_dim;
    uint resident_cap;
    uint stage_cap;
    uint selected_count;
    float attn_scale;
};

StructuredBuffer<uint> selected_ids : register(t0);
StructuredBuffer<uint> k_stage : register(t1);
StructuredBuffer<uint> v_stage : register(t2);
RWStructuredBuffer<float> q : register(u0);
RWStructuredBuffer<uint> k_cache : register(u1);
RWStructuredBuffer<uint> v_cache : register(u2);
RWStructuredBuffer<float> attn_out : register(u3);

groupshared float s_red[256];

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint h = gid.x;
    if (h >= n_heads_q) return;

    uint tid = gtid.x;
    uint group_size = n_heads_q / n_heads_kv;
    uint h_kv = h / group_size;
    uint nb = (head_dim + 31u) >> 5;
    uint row_uints = nb * 8u + ((nb + 1u) >> 1);

    float q_d = (tid < head_dim) ? q[h * head_dim + tid] : 0.0f;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint s_i = 0u; s_i < selected_count; s_i++)
    {
        uint entry = selected_ids[s_i];
        bool is_staged = (entry & 0x80000000u) != 0u;
        uint slot = entry & 0x7FFFFFFFu;
        uint cap = is_staged ? stage_cap : resident_cap;
        uint row_base = (h_kv * cap + slot) * row_uints;

        float k_d = 0.0f;
        float v_d = 0.0f;
        if (tid < head_dim)
        {
            uint blk = tid >> 5;
            uint elem = tid & 31u;
            uint w_off = row_base + blk * 8u + (elem >> 2);
            uint s_off = row_base + nb * 8u + (blk >> 1);
            uint shift = 24u - (elem & 3u) * 8u;

            uint kw, ksw, vw, vsw;
            [branch]
            if (is_staged)
            {
                kw = k_stage[w_off];
                ksw = k_stage[s_off];
                vw = v_stage[w_off];
                vsw = v_stage[s_off];
            }
            else
            {
                kw = k_cache[w_off];
                ksw = k_cache[s_off];
                vw = v_cache[w_off];
                vsw = v_cache[s_off];
            }
            float ks = ((blk & 1u) == 0u) ? f16tof32(ksw & 0xFFFFu) : f16tof32(ksw >> 16);
            int kq = ((int)(kw << shift)) >> 24;
            k_d = ks * (float)kq;

            float vs = ((blk & 1u) == 0u) ? f16tof32(vsw & 0xFFFFu) : f16tof32(vsw >> 16);
            int vq = ((int)(vw << shift)) >> 24;
            v_d = vs * (float)vq;
        }

        s_red[tid] = q_d * k_d;
        GroupMemoryBarrierWithGroupSync();

        if (tid < 128u) s_red[tid] += s_red[tid + 128u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 64u) s_red[tid] += s_red[tid + 64u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 32u) s_red[tid] += s_red[tid + 32u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 16u) s_red[tid] += s_red[tid + 16u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 8u)  s_red[tid] += s_red[tid + 8u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 4u)  s_red[tid] += s_red[tid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 2u)  s_red[tid] += s_red[tid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 1u)  s_red[tid] += s_red[tid + 1u];
        GroupMemoryBarrierWithGroupSync();

        float s_t = s_red[0] * attn_scale;

        float m_new = max(m, s_t);
        float alpha = exp(m - m_new);
        float w_t = exp(s_t - m_new);

        acc = acc * alpha + w_t * v_d;
        l = l * alpha + w_t;
        m = m_new;

        GroupMemoryBarrierWithGroupSync();
    }

    if (tid < head_dim)
    {
        attn_out[h * head_dim + tid] = (l > 0.0f) ? (acc / l) : 0.0f;
    }
}
";

    public const string Qwen3SparseAttentionTieredQ4_0 = @"
cbuffer Params : register(b0)
{
    uint n_heads_q;
    uint n_heads_kv;
    uint head_dim;
    uint resident_cap;
    uint stage_cap;
    uint selected_count;
    float attn_scale;
};

StructuredBuffer<uint> selected_ids : register(t0);
StructuredBuffer<uint> k_stage : register(t1);
StructuredBuffer<uint> v_stage : register(t2);
RWStructuredBuffer<float> q : register(u0);
RWStructuredBuffer<uint> k_cache : register(u1);
RWStructuredBuffer<uint> v_cache : register(u2);
RWStructuredBuffer<float> attn_out : register(u3);

groupshared float s_red[256];

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint h = gid.x;
    if (h >= n_heads_q) return;

    uint tid = gtid.x;
    uint group_size = n_heads_q / n_heads_kv;
    uint h_kv = h / group_size;
    uint nb = (head_dim + 31u) >> 5;
    uint row_uints = nb * 4u + ((nb + 1u) >> 1);

    float q_d = (tid < head_dim) ? q[h * head_dim + tid] : 0.0f;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint s_i = 0u; s_i < selected_count; s_i++)
    {
        uint entry = selected_ids[s_i];
        bool is_staged = (entry & 0x80000000u) != 0u;
        uint slot = entry & 0x7FFFFFFFu;
        uint cap = is_staged ? stage_cap : resident_cap;
        uint row_base = (h_kv * cap + slot) * row_uints;

        float k_d = 0.0f;
        float v_d = 0.0f;
        if (tid < head_dim)
        {
            uint blk = tid >> 5;
            uint elem = tid & 31u;
            uint l_idx = elem & 15u;
            uint shift = ((l_idx & 3u) * 8u) + ((elem >= 16u) ? 4u : 0u);
            uint w_off = row_base + blk * 4u + (l_idx >> 2);
            uint s_off = row_base + nb * 4u + (blk >> 1);

            uint kw, ksw, vw, vsw;
            [branch]
            if (is_staged)
            {
                kw = k_stage[w_off];
                ksw = k_stage[s_off];
                vw = v_stage[w_off];
                vsw = v_stage[s_off];
            }
            else
            {
                kw = k_cache[w_off];
                ksw = k_cache[s_off];
                vw = v_cache[w_off];
                vsw = v_cache[s_off];
            }
            float ks = ((blk & 1u) == 0u) ? f16tof32(ksw & 0xFFFFu) : f16tof32(ksw >> 16);
            k_d = ks * (float)((int)((kw >> shift) & 0xFu) - 8);

            float vs = ((blk & 1u) == 0u) ? f16tof32(vsw & 0xFFFFu) : f16tof32(vsw >> 16);
            v_d = vs * (float)((int)((vw >> shift) & 0xFu) - 8);
        }

        s_red[tid] = q_d * k_d;
        GroupMemoryBarrierWithGroupSync();

        if (tid < 128u) s_red[tid] += s_red[tid + 128u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 64u) s_red[tid] += s_red[tid + 64u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 32u) s_red[tid] += s_red[tid + 32u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 16u) s_red[tid] += s_red[tid + 16u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 8u)  s_red[tid] += s_red[tid + 8u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 4u)  s_red[tid] += s_red[tid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 2u)  s_red[tid] += s_red[tid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (tid < 1u)  s_red[tid] += s_red[tid + 1u];
        GroupMemoryBarrierWithGroupSync();

        float s_t = s_red[0] * attn_scale;

        float m_new = max(m, s_t);
        float alpha = exp(m - m_new);
        float w_t = exp(s_t - m_new);

        acc = acc * alpha + w_t * v_d;
        l = l * alpha + w_t;
        m = m_new;

        GroupMemoryBarrierWithGroupSync();
    }

    if (tid < head_dim)
    {
        attn_out[h * head_dim + tid] = (l > 0.0f) ? (acc / l) : 0.0f;
    }
}
";
}
