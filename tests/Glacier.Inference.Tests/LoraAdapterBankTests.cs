using System;
using System.Diagnostics;
using System.IO;
using System.Threading.Tasks;
using Glacier.Inference.Model;
using Xunit;

namespace Glacier.Inference.Tests;

public sealed unsafe class LoraAdapterBankTests
{
    private static LoraAdapterWeights MakeAdapter(int layerCount = 2, int inDim = 16, int outDim = 16, int rank = 4, float alpha = 8.0f, float seedVal = 0.1f)
    {
        var w = new LoraAdapterWeights(layerCount, rank, alpha);
        for (int l = 0; l < layerCount; l++)
        {
            var a = new float[inDim * rank];
            var b = new float[rank * outDim];
            for (int i = 0; i < a.Length; i++) a[i] = seedVal + i * 0.001f + l * 0.01f;
            for (int i = 0; i < b.Length; i++) b[i] = seedVal * 0.5f + i * 0.0005f;
            ref var q = ref w.GetProjections(l).Q;
            q.A = a;
            q.B = b;
            q.inDim = inDim;
            q.outDim = outDim;
        }
        return w;
    }

    [Fact]
    public void LruEviction_And_ByteBudget_EvictLeastRecentlyUsed()
    {
        var bank = new LoraAdapterBank(capacity: 2, baseModelSha256: "deadbeef");
        var a1 = MakeAdapter(seedVal: 0.1f);
        var a2 = MakeAdapter(seedVal: 0.2f);
        var a3 = MakeAdapter(seedVal: 0.3f);

        bank.Register("repo-a", a1, "deadbeef", "commit1");
        bank.Register("repo-b", a2, "deadbeef", "commit2");

        // Touch repo-a so repo-b becomes LRU
        Assert.True(bank.TryGet("repo-a".AsSpan(), out var gotA, out _));
        Assert.Same(a1, gotA);

        bank.Register("repo-c", a3, "deadbeef", "commit3");
        Assert.Equal(2, bank.Count);
        Assert.True(bank.TryGet("repo-a".AsSpan(), out _, out _));
        Assert.True(bank.TryGet("repo-c".AsSpan(), out _, out _));
        Assert.False(bank.TryGet("repo-b".AsSpan(), out _, out _));

        var stats = bank.GetStats();
        Assert.Equal(1, stats.EvictionCount);
        Assert.Equal(new[] { "repo-a", "repo-c" }, bank.GetLoadedAdapterIds());

        // Byte-budget eviction test
        long oneBytes = LoraAdapterBank.ComputeAdapterBytes(a1);
        var byteBank = new LoraAdapterBank(capacity: 8, baseModelSha256: "deadbeef", maxTotalBytes: oneBytes * 2);
        byteBank.Register("x1", a1, "deadbeef", "c1");
        byteBank.Register("x2", a2, "deadbeef", "c2");
        byteBank.Register("x3", a3, "deadbeef", "c3");
        Assert.Equal(2, byteBank.Count);
        Assert.True(byteBank.ResidentBytes <= oneBytes * 2);
        Assert.False(byteBank.TryGet("x1".AsSpan(), out _, out _));
    }

    [Fact]
    public void HotSwap_Under5Ms_AndZeroManagedAllocationSteadyState()
    {
        var bank = new LoraAdapterBank(capacity: 4, baseModelSha256: "base123");
        var a1 = MakeAdapter(layerCount: 4, inDim: 32, outDim: 32, rank: 8, seedVal: 0.1f);
        var a2 = MakeAdapter(layerCount: 4, inDim: 32, outDim: 32, rank: 8, seedVal: 0.25f);
        bank.Register("adapter-one", a1, "base123", "sha1");
        bank.Register("adapter-two", a2, "base123", "sha2");

        // Warmup JIT
        ReadOnlySpan<char> id1 = "adapter-one".AsSpan();
        ReadOnlySpan<char> id2 = "adapter-two".AsSpan();
        for (int i = 0; i < 64; i++)
        {
            Assert.True(bank.TryActivate(id1, out _));
            Assert.True(bank.TryActivate(id2, out _));
        }

        // Measure swap latency (< 5 ms gate)
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < 1000; i++)
        {
            Assert.True(bank.TryActivate((i & 1) == 0 ? id1 : id2, out _));
        }
        sw.Stop();
        double avgSwapMs = sw.Elapsed.TotalMilliseconds / 1000.0;
        Assert.True(avgSwapMs < LoraAdapterBank.SwapLatencyGateMs, $"Avg swap latency {avgSwapMs:F4} ms exceeded 5 ms gate.");
        Assert.True(bank.GetStats().LastSwapMs < LoraAdapterBank.SwapLatencyGateMs);

        // Zero managed allocation steady-state decode + lookup + apply
        float[] x = new float[32];
        float[] y = new float[32];
        for (int i = 0; i < x.Length; i++) x[i] = 0.05f * (i + 1);
        fixed (float* px = x, py = y)
        {
            Assert.True(bank.TryGet(id1, out var warmed, out _));
            warmed!.Apply(0, LoraProjection.Q, px, py, 32, 32);

            long before = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < 200; i++)
            {
                Assert.True(bank.TryGet((i & 1) == 0 ? id1 : id2, out var w, out _));
                w!.Apply(0, LoraProjection.Q, px, py, 32, 32);
                Assert.True(bank.TryActivate((i & 1) == 0 ? id1 : id2, out var act));
                act!.Apply(0, LoraProjection.Q, px, py, 32, 32);
            }
            long after = GC.GetAllocatedBytesForCurrentThread();
            Assert.Equal(0L, after - before);
        }
    }

    [Fact]
    public void BindingAndStaleInvalidation_EnforcesBaseModelAndRepoCommitSha()
    {
        var bank = new LoraAdapterBank(capacity: 4, baseModelSha256: "ABC123");
        var a1 = MakeAdapter(seedVal: 0.1f);

        // Base model SHA mismatch rejected
        Assert.Throws<InvalidOperationException>(() => bank.Register("repo", a1, "wrong-base", "commit1"));

        var meta = bank.Register("repo", a1, "abc123", "commit-old");
        Assert.Equal(LoraAdapterBank.ComputeCacheKey("abc123", "commit-old"), meta.CacheKey);
        Assert.Equal(64, meta.CacheKey.Length);
        Assert.NotEqual(
            LoraAdapterBank.ComputeCacheKey("ab", "c"),
            LoraAdapterBank.ComputeCacheKey("a", "bc"));

        // Matching commit SHA (including surrounding whitespace) succeeds without false invalidation
        Assert.True(bank.TryGet("repo".AsSpan(), out _, out _, expectedRepoCommitSha: "commit-old".AsSpan()));
        Assert.True(bank.TryGet("repo".AsSpan(), out _, out _, expectedRepoCommitSha: "  commit-old  ".AsSpan()));
        Assert.Equal(1, bank.Count);

        // Mismatched commit SHA auto-invalidates stale adapter
        Assert.False(bank.TryGet("repo".AsSpan(), out _, out _, out bool stale, expectedRepoCommitSha: "commit-new".AsSpan()));
        Assert.True(stale);
        Assert.Equal(0, bank.Count);
        Assert.Equal(1, bank.GetStats().StaleInvalidationCount);

        // RebindBaseModel invalidates old-base adapters
        bank.Register("repo2", a1, "abc123", "commit-2");
        Assert.Equal(1, bank.RebindBaseModel("def456"));
        Assert.Equal(0, bank.Count);
    }

    [Fact]
    public void Register_RejectsNonFiniteWeights_And_InvalidIds()
    {
        var bank = new LoraAdapterBank(capacity: 4);
        var badNan = MakeAdapter(seedVal: 0.1f);
        badNan.GetProjections(0).Q.A![0] = float.NaN;
        Assert.Throws<InvalidDataException>(() => bank.Register("nan-adapter", badNan));

        var badInf = MakeAdapter(seedVal: 0.1f);
        badInf.GetProjections(0).Q.B![1] = float.PositiveInfinity;
        Assert.Throws<InvalidDataException>(() => bank.Register("inf-adapter", badInf));

        var valid = MakeAdapter(seedVal: 0.1f);
        Assert.Throws<ArgumentException>(() => bank.Register("bad:id", valid));
        Assert.Throws<ArgumentException>(() => bank.Register("   ", valid));
    }

    [Fact]
    public async Task ConcurrentReadsAndSwaps_RemainThreadSafe()
    {
        var bank = new LoraAdapterBank(capacity: 4, baseModelSha256: "base");
        for (int i = 0; i < 4; i++)
        {
            bank.Register($"a{i}", MakeAdapter(seedVal: 0.1f * (i + 1)), "base", $"c{i}");
        }

        Task[] tasks = new Task[8];
        for (int t = 0; t < tasks.Length; t++)
        {
            int tid = t;
            tasks[t] = Task.Run(() =>
            {
                for (int i = 0; i < 500; i++)
                {
                    string id = $"a{(tid + i) % 4}";
                    bank.TryActivate(id.AsSpan(), out _);
                    bank.TryGet(id.AsSpan(), out _, out _);
                    _ = bank.ActiveWeights;
                }
            });
        }
        await Task.WhenAll(tasks);
        Assert.Equal(4, bank.Count);
    }
}
