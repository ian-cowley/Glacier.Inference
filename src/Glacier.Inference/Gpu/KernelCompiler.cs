namespace Glacier.Inference.Gpu;

using System;
using System.IO;
using System.Reflection;
using System.Text.RegularExpressions;

/// <summary>
/// Manages loading and on-demand JIT compilation of native GPU CUBIN binaries.
/// </summary>
public static partial class KernelCompiler
{
    private static readonly string CacheDir = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "Glacier", "Inference", "Kernels");

    [GeneratedRegex("^(sm|gfx)_?[0-9a-z]+$", RegexOptions.CultureInvariant)]
    private static partial Regex ValidTargetArchRegex();

    private static string ValidateTargetArch(string targetArch, bool allowAuto)
    {
        if (allowAuto && string.Equals(targetArch, "auto", StringComparison.Ordinal))
            return targetArch;
        if (string.IsNullOrWhiteSpace(targetArch) || !ValidTargetArchRegex().IsMatch(targetArch))
            throw new ArgumentException($"Invalid GPU target architecture '{targetArch}'. Expected '^(sm|gfx)_?[0-9a-z]+$'.", nameof(targetArch));
        return targetArch;
    }

    public static byte[] GetOrCompileKernels(string targetArch = "auto")
    {
        targetArch = ValidateTargetArch(targetArch, allowAuto: true);
        // 1. Try to load embedded universal fatbinary resource (supports sm_75, sm_80, sm_86, sm_89, sm_90, and PTX compute_75)
        var asm = Assembly.GetExecutingAssembly();
        using var stream = asm.GetManifestResourceStream("Glacier.Inference.Gpu.Kernels.kernels.cubin");
        if (stream != null)
        {
            using var ms = new MemoryStream();
            stream.CopyTo(ms);
            return ms.ToArray();
        }

        // 2. Check for local file next to source if running from development
        string localSourceCubin = Path.Combine(AppContext.BaseDirectory, "Gpu", "Kernels", "kernels.cubin");
        if (File.Exists(localSourceCubin))
        {
            return File.ReadAllBytes(localSourceCubin);
        }

        Directory.CreateDirectory(CacheDir);
        string cachedPath = Path.Combine(CacheDir, $"kernels_{targetArch}.cubin");
        if (File.Exists(cachedPath))
        {
            return File.ReadAllBytes(cachedPath);
        }

        throw new FileNotFoundException(
            $"Compiled CUDA kernels for architecture {targetArch} not found. Ensure kernels.cubin is present.");
    }

    public static byte[] GetHipKernels(string targetArch = "gfx1150")
    {
        string normalized = string.IsNullOrWhiteSpace(targetArch) ? "gfx1150" : targetArch.Split(':')[0].Trim();
        normalized = ValidateTargetArch(normalized, allowAuto: false);
        var asm = Assembly.GetExecutingAssembly();

        foreach (string resName in new[]
        {
            $"Glacier.Inference.Gpu.Kernels.kernels_{normalized}.hsaco",
            "Glacier.Inference.Gpu.Kernels.kernels_gfx1150.hsaco"
        })
        {
            using var stream = asm.GetManifestResourceStream(resName);
            if (stream != null)
            {
                using var ms = new MemoryStream();
                stream.CopyTo(ms);
                return ms.ToArray();
            }
        }

        foreach (string fileName in new[] { $"kernels_{normalized}.hsaco", "kernels_gfx1150.hsaco" })
        {
            string localPath = Path.Combine(AppContext.BaseDirectory, "Gpu", "Kernels", fileName);
            if (File.Exists(localPath))
                return File.ReadAllBytes(localPath);

            string cachedPath = Path.Combine(CacheDir, fileName);
            if (File.Exists(cachedPath))
                return File.ReadAllBytes(cachedPath);
        }

        throw new FileNotFoundException(
            $"Compiled HIP kernels for architecture {normalized} not found. Ensure kernels_gfx1150.hsaco is embedded.");
    }
}
