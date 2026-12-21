namespace Glacier.Inference.Gpu.Strix;

using System;
using System.Runtime.InteropServices;

/// <summary>
/// NativeAOT-safe P/Invoke bridge into <c>Glacier.Engine</c>'s (<c>libglacier_engine</c> / legacy <c>libglacier_strix</c>) Mistral 5 Nano
/// (<c>nemochonk</c>) ForwardHybrid <c>STRIXM5</c> MoE runtime.
/// </summary>
public static unsafe partial class Mistral5StrixMoeInterop
{
    private const string NativeLib = "libglacier_strix";

    /// <summary>Native latent dimension (<c>kMistral5LatentDim</c>).</summary>
    public const int LatentDim = 768;

    /// <summary>Native routed expert count (<c>kMistral5NumExperts</c>).</summary>
    public const int NumExperts = 512;

    [LibraryImport(NativeLib, EntryPoint = "strix_m5_open_dir")]
    private static partial int NativeOpenDir(byte* dirPath, byte* errBuf, nuint errCap);

    [LibraryImport(NativeLib, EntryPoint = "strix_m5_has_layer")]
    public static partial int HasLayer(int layerId);

    [LibraryImport(NativeLib, EntryPoint = "strix_m5_close_all")]
    public static partial void CloseAll();

    [LibraryImport(NativeLib, EntryPoint = "strix_m5_forward_moe_task")]
    private static partial void NativeForwardMoeTask(
        int layerId,
        float* latentIn,
        float* routerLogits,
        float* expProbsBias,
        int nTokens,
        float* latentOut,
        int ith,
        int nth);

    /// <summary>
    /// Memory-maps all <c>layer_*.strixm5</c> files in <paramref name="dirPath"/>.
    /// </summary>
    /// <exception cref="ArgumentException">Null, empty, or embedded NUL in <paramref name="dirPath"/>.</exception>
    public static int OpenDirectory(string dirPath)
    {
        ArgumentException.ThrowIfNullOrEmpty(dirPath);
        if (dirPath.Contains('\0'))
            throw new ArgumentException("Directory path must not contain embedded NUL characters.", nameof(dirPath));

        byte[] utf8 = System.Text.Encoding.UTF8.GetBytes(dirPath + '\0');
        byte[] err = new byte[512];
        fixed (byte* pDir = utf8)
        fixed (byte* pErr = err)
        {
            int rc = NativeOpenDir(pDir, pErr, (nuint)err.Length);
            if (rc < 0)
            {
                int zeroIdx = Array.IndexOf(err, (byte)0);
                string msg = System.Text.Encoding.UTF8.GetString(err, 0, zeroIdx >= 0 ? zeroIdx : err.Length);
                throw new InvalidOperationException($"strix_m5_open_dir failed (rc={rc}): {msg}");
            }
            return rc;
        }
    }

    /// <summary>
    /// Bounds-checked managed wrapper around <c>strix_m5_forward_moe_task</c>.
    /// </summary>
    /// <param name="layerId">Layer index loaded via <see cref="OpenDirectory"/>.</param>
    /// <param name="latentIn"><c>nTokens * 768</c> floats.</param>
    /// <param name="routerLogits"><c>nTokens * 512</c> floats.</param>
    /// <param name="expProbsBias">Optional per-expert bias (<c>512</c> floats) or empty.</param>
    /// <param name="nTokens">Number of tokens (&gt; 0).</param>
    /// <param name="latentOut"><c>nTokens * 768</c> floats.</param>
    /// <param name="ith">Worker thread index (<c>0 &lt;= ith &lt; nth</c>).</param>
    /// <param name="nth">Worker thread count (&gt; 0).</param>
    public static void ForwardMoeTask(
        int layerId,
        ReadOnlySpan<float> latentIn,
        ReadOnlySpan<float> routerLogits,
        ReadOnlySpan<float> expProbsBias,
        int nTokens,
        Span<float> latentOut,
        int ith,
        int nth)
    {
        if (nTokens <= 0)
            throw new ArgumentOutOfRangeException(nameof(nTokens), nTokens, "nTokens must be positive.");
        if (nth <= 0)
            throw new ArgumentOutOfRangeException(nameof(nth), nth, "nth must be positive.");
        if ((uint)ith >= (uint)nth)
            throw new ArgumentOutOfRangeException(nameof(ith), ith, "ith must satisfy 0 <= ith < nth.");

        long latentFloats = checked((long)nTokens * LatentDim);
        long logitFloats = checked((long)nTokens * NumExperts);
        if (latentIn.Length < latentFloats)
            throw new ArgumentException($"latentIn too short: need {latentFloats}, got {latentIn.Length}.", nameof(latentIn));
        if (routerLogits.Length < logitFloats)
            throw new ArgumentException($"routerLogits too short: need {logitFloats}, got {routerLogits.Length}.", nameof(routerLogits));
        if (latentOut.Length < latentFloats)
            throw new ArgumentException($"latentOut too short: need {latentFloats}, got {latentOut.Length}.", nameof(latentOut));
        if (!expProbsBias.IsEmpty && expProbsBias.Length < NumExperts)
            throw new ArgumentException($"expProbsBias too short: need {NumExperts}, got {expProbsBias.Length}.", nameof(expProbsBias));

        fixed (float* pIn = latentIn)
        fixed (float* pLogits = routerLogits)
        fixed (float* pBias = expProbsBias)
        fixed (float* pOut = latentOut)
        {
            NativeForwardMoeTask(
                layerId,
                pIn,
                pLogits,
                expProbsBias.IsEmpty ? null : pBias,
                nTokens,
                pOut,
                ith,
                nth);
        }
    }
}
