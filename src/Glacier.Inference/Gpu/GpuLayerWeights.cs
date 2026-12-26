namespace Glacier.Inference.Gpu;

using System;
using Glacier.Inference.Gguf;

/// <summary>
/// GPU-accelerated transformer layer weights residing directly in GPU VRAM (with optional Tiered MoE host residency).
/// </summary>
public sealed class GpuLayerWeights
{
    public IntPtr AttnNormWeight { get; init; }
    public IntPtr QWeight { get; init; }
    public IntPtr QBias { get; init; }
    public IntPtr KWeight { get; init; }
    public IntPtr KBias { get; init; }
    public IntPtr VWeight { get; init; }
    public IntPtr VBias { get; init; }
    public IntPtr AttnOutWeight { get; init; }
    public IntPtr AttnOutBias { get; init; }
    public IntPtr AttnQNormWeight { get; init; }
    public IntPtr AttnKNormWeight { get; init; }
    public IntPtr AttnSinksWeight { get; init; }

    public bool IsSwa { get; init; }
    public int SlidingWindow { get; init; }

    public IntPtr FfnNormWeight { get; init; }
    public IntPtr FfnGateWeight { get; init; }
    public IntPtr FfnUpWeight { get; init; }
    public IntPtr FfnDownWeight { get; init; }

    // MoE layer weights (GPU-resident when MoeOnGpu == true, otherwise executed via Tiered CPU-SIMD)
    public bool IsMoe { get; init; }
    public bool MoeOnGpu { get; init; }
    public IntPtr FfnGateInpWeight { get; init; }
    public IntPtr FfnGateInpBias { get; init; }
    public IntPtr FfnGateExpsWeight { get; init; }
    public IntPtr FfnGateExpsBias { get; init; }
    public IntPtr FfnUpExpsWeight { get; init; }
    public IntPtr FfnUpExpsBias { get; init; }
    public IntPtr FfnDownExpsWeight { get; init; }
    public IntPtr FfnDownExpsBias { get; init; }
    public long GateExpertSliceBytes { get; init; }
    public long UpExpertSliceBytes { get; init; }
    public long DownExpertSliceBytes { get; init; }

    // Optional shared expert (GPU-resident when present)
    public IntPtr FfnGateShexpWeight { get; init; }
    public IntPtr FfnUpShexpWeight { get; init; }
    public IntPtr FfnDownShexpWeight { get; init; }
    public IntPtr FfnGateInpShexpWeight { get; init; }
    public int SharedExpertFfnDim { get; init; }
    public GgufType FfnGateShexpType { get; init; }
    public GgufType FfnUpShexpType { get; init; }
    public GgufType FfnDownShexpType { get; init; }

    public GgufType QType { get; init; }
    public GgufType KType { get; init; }
    public GgufType VType { get; init; }
    public GgufType AttnOutType { get; init; }
    public GgufType FfnGateType { get; init; }
    public GgufType FfnUpType { get; init; }
    public GgufType FfnDownType { get; init; }
}
