namespace Glacier.Inference.Tests;

using System;
using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading.Tasks;
using Glacier.Inference.Hardware;
using Glacier.Inference.Quant;
using Xunit;
using Xunit.Abstractions;

public sealed unsafe class SgemmNtTests
{
    private readonly ITestOutputHelper _output;

    public SgemmNtTests(ITestOutputHelper output) => _output = output;

    private static void ReferenceSgemmNT(
        ReadOnlySpan<float> a,
        ReadOnlySpan<float> b,
        Span<float> c,
        int m,
        int n,
        int k,
        ReadOnlySpan<float> bias,
        bool accumulate)
    {
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double sum = accumulate ? c[i * n + j] : 0.0;
                if (!bias.IsEmpty)
                    sum += bias[j];
                for (int p = 0; p < k; p++)
                {
                    sum += (double)a[i * k + p] * b[j * k + p];
                }
                c[i * n + j] = (float)sum;
            }
        }
    }

    [Theory]
    [InlineData(1, 1, 1)]
    [InlineData(1, 17, 33)]
    [InlineData(3, 7, 13)]
    [InlineData(7, 15, 19)]
    [InlineData(8, 16, 16)]
    [InlineData(9, 17, 65)]
    [InlineData(15, 31, 129)]
    [InlineData(33, 65, 130)]
    [InlineData(64, 128, 256)]
    [InlineData(129, 257, 131)]
    [InlineData(257, 133, 257)]
    public void SgemmNT_MatchesReference_AcrossOddAndBlockedDimensions(int m, int n, int k)
    {
        var rng = new Random(1000 + m * 31 + n * 17 + k);
        var a = new float[m * k];
        var b = new float[n * k];
        var bias = new float[n];
        for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < b.Length; i++) b[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < bias.Length; i++) bias[i] = (float)(rng.NextDouble() * 0.5 - 0.25);

        foreach (bool useBias in new[] { false, true })
        {
            foreach (bool accumulate in new[] { false, true })
            {
                var expected = new float[m * n];
                var actual = new float[m * n];
                for (int i = 0; i < expected.Length; i++)
                {
                    float init = accumulate ? (float)(rng.NextDouble() * 2.0 - 1.0) : float.NaN;
                    expected[i] = init;
                    actual[i] = init;
                }

                ReferenceSgemmNT(a, b, expected, m, n, k, useBias ? bias : ReadOnlySpan<float>.Empty, accumulate);

                fixed (float* pA = a, pB = b, pC = actual, pBias = bias)
                {
                    QuantKernels.SgemmNT(pA, pB, pC, m, n, k, useBias ? pBias : null, accumulate);
                }

                float maxAbsErr = 0f;
                for (int idx = 0; idx < expected.Length; idx++)
                {
                    Assert.False(float.IsNaN(actual[idx]), $"NaN at idx={idx} for ({m},{n},{k}) bias={useBias} acc={accumulate}");
                    Assert.False(float.IsInfinity(actual[idx]), $"Inf at idx={idx} for ({m},{n},{k}) bias={useBias} acc={accumulate}");
                    float err = MathF.Abs(expected[idx] - actual[idx]);
                    if (err > maxAbsErr) maxAbsErr = err;
                }

                Assert.True(maxAbsErr <= 1e-4f,
                    $"SgemmNT({m},{n},{k}, bias={useBias}, acc={accumulate}) maxAbsErr={maxAbsErr:E3} exceeded 1e-4.");
            }
        }
    }

    [Fact]
    public void SgemmNT_HandlesZeroKAndZeroDimensionsCleanly()
    {
        var bias = new float[] { 1.5f, -2.5f, 3.25f };
        var c = new float[] { 10f, 20f, 30f, 40f, 50f, 60f };

        fixed (float* pC = c, pB = bias)
        {
            QuantKernels.SgemmNT(null, null, pC, m: 2, n: 3, k: 0, bias: pB, accumulate: false);
            Assert.Equal([1.5f, -2.5f, 3.25f, 1.5f, -2.5f, 3.25f], c);

            QuantKernels.SgemmNT(null, null, pC, m: 2, n: 3, k: 0, bias: pB, accumulate: true);
            Assert.Equal([3.0f, -5.0f, 6.5f, 3.0f, -5.0f, 6.5f], c);

            QuantKernels.SgemmNT(null, null, pC, m: 2, n: 3, k: 0, bias: null, accumulate: false);
            Assert.Equal([0f, 0f, 0f, 0f, 0f, 0f], c);

            QuantKernels.SgemmNT(null, null, pC, m: 0, n: 3, k: 4);
            QuantKernels.SgemmNT(null, null, pC, m: 2, n: 0, k: 4);
        }
    }

    [Fact]
    public void SgemmNT_BenchmarksLargeMatrixAndMaintainsParity()
    {
        const int m = 256, n = 512, k = 512;
        var rng = new Random(42);
        var a = new float[m * k];
        var b = new float[n * k];
        var bias = new float[n];
        var c = new float[m * n];
        for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() * 0.5 - 0.25);
        for (int i = 0; i < b.Length; i++) b[i] = (float)(rng.NextDouble() * 0.5 - 0.25);
        for (int i = 0; i < bias.Length; i++) bias[i] = (float)(rng.NextDouble() * 0.2 - 0.1);

        fixed (float* pA = a, pB = b, pC = c, pBias = bias)
        {
            // Warmup
            QuantKernels.SgemmNT(pA, pB, pC, m, n, k, pBias, accumulate: false);

            const int iters = 20;
            var sw = Stopwatch.StartNew();
            for (int it = 0; it < iters; it++)
            {
                QuantKernels.SgemmNT(pA, pB, pC, m, n, k, pBias, accumulate: false);
            }
            sw.Stop();

            double gflops = (2.0 * m * n * k * iters) / (sw.Elapsed.TotalSeconds * 1e9);
            _output.WriteLine($"SgemmNT ({m}x{n}x{k}) x{iters}: {sw.Elapsed.TotalMilliseconds / iters:F3} ms/call ({gflops:F1} GFLOPS)");
        }

        // Spot-check parity on sample coordinates
        for (int i = 0; i < m; i += 31)
        {
            for (int j = 0; j < n; j += 47)
            {
                double expected = bias[j];
                for (int p = 0; p < k; p++) expected += (double)a[i * k + p] * b[j * k + p];
                Assert.InRange(Math.Abs(c[i * n + j] - (float)expected), 0.0, 1e-4);
            }
        }
    }

    [Fact]
    public async Task NpuSidecarDiscovery_LoopbackProbe_BypassesHttpProxy()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;

        var serveTask = Task.Run(async () =>
        {
            using var tcp = await listener.AcceptTcpClientAsync();
            using var stream = tcp.GetStream();
            var buf = new byte[1024];
            _ = await stream.ReadAsync(buf);
            const string json = """{"object":"list","data":[{"id":"whisper-npu-test"}]}""";
            string resp = $"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {Encoding.UTF8.GetByteCount(json)}\r\nConnection: close\r\n\r\n{json}";
            byte[] respBytes = Encoding.UTF8.GetBytes(resp);
            await stream.WriteAsync(respBytes);
            await stream.FlushAsync();
        });

        var endpoint = await NpuSidecarDiscovery.ProbeAsync(
            httpClient: null,
            candidates: [($"http://127.0.0.1:{port}", NpuSidecarRuntime.CustomOpenAi)],
            perEndpointTimeout: TimeSpan.FromSeconds(2));

        await serveTask;
        Assert.NotNull(endpoint);
        Assert.Contains("whisper-npu-test", endpoint!.Models);
    }
}
