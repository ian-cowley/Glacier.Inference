namespace Glacier.Inference.Engine;

using Glacier.Inference.Sampling;

/// <summary>
/// Configuration options for speculative decoding execution.
/// </summary>
public sealed record SpeculativeOptions
{
    /// <summary>
    /// Maximum number of speculative candidate tokens to draft per verification step (default: 4).
    /// </summary>
    public int MaxDraftTokens { get; init; } = 4;

    /// <summary>
    /// Minimum n-gram match length for prompt lookup draft provider (default: 2).
    /// </summary>
    public int MinNgramMatch { get; init; } = 2;

    /// <summary>
    /// Maximum n-gram match length for prompt lookup draft provider (default: 4).
    /// </summary>
    public int MaxNgramMatch { get; init; } = 4;

    /// <summary>
    /// Maximum total tokens to generate.
    /// </summary>
    public int MaxTokens { get; init; } = 256;

    /// <summary>
    /// Sampling parameters applied to model verification (default: Greedy).
    /// </summary>
    public SamplingOptions Sampling { get; init; } = SamplingOptions.Greedy;

    /// <summary>
    /// Number of iterative parallel mask-refinement steps for DFlash block-diffusion drafting (default: 3).
    /// </summary>
    public int DFlashDiffusionSteps { get; init; } = 3;

    /// <summary>
    /// Enables deterministic order-invariant Gumbel-max coupled speculative sampling keyed by (seed, pos, tokenId).
    /// </summary>
    public bool UseGumbelCoupledSampling { get; init; } =
        string.Equals(System.Environment.GetEnvironmentVariable("GLACIER_GUMBEL_SPEC"), "1", System.StringComparison.Ordinal);

    /// <summary>
    /// Drafter temperature multiplier used under coupled Gumbel-max speculative sampling (default: 0.55).
    /// </summary>
    public float DraftTemperatureScale { get; init; } =
        float.TryParse(System.Environment.GetEnvironmentVariable("GLACIER_GUMBEL_DRAFT_TEMP_SCALE"), System.Globalization.CultureInfo.InvariantCulture, out float s) && s > 0f ? s : 0.55f;
}
