namespace Glacier.Inference.Benchmarks;

using BenchmarkDotNet.Running;

public static class Program
{
    public static void Main(string[] args)
    {
        if (args.Length > 0 && string.Equals(args[0], "--gpu-bench", StringComparison.OrdinalIgnoreCase))
        {
            GpuRuntimeBenchmarks.RunAll();
            return;
        }
        BenchmarkSwitcher.FromAssembly(typeof(Program).Assembly).Run(args);
    }
}
