namespace Glacier.Inference.Quant;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;

/// <summary>
/// Zero-allocation persistent worker thread pool with hybrid spin-wait synchronization
/// for low-latency quantized CPU GEMV/GEMM dispatches (~448+ barriers per token).
/// Eliminates TPL <c>Parallel.For</c> delegate allocations and OS wakeup jitter.
/// </summary>
public static unsafe class GlacierCpuPool
{
    private static readonly int _workerCount = ResolveWorkerCount();
    private static readonly bool _useLegacyParallelFor =
        Environment.GetEnvironmentVariable("GLACIER_CPU_POOL") == "0";

    private static readonly Thread[]? _workers = InitializeWorkers();
    private static readonly object _sleepGate = new();

    private static int _inUse;
    private static int _generation;
    private static int _completed;
    private static int _sleepingCount;
    private static delegate*<int, int, nint, void> _fn;
    private static nint _ctx;
    private static int _totalItems;
    private static int _activeWorkers;
    private static Exception? _workerException;

    /// <summary>
    /// Number of threads used by <see cref="GlacierCpuPool"/> (calling thread + persistent workers).
    /// </summary>
    public static int WorkerCount => _workerCount;

    /// <summary>
    /// When <c>true</c> (<c>GLACIER_CPU_POOL=0</c>), <see cref="ParallelFor"/> falls back to
    /// <c>Parallel.For</c> for A/B benchmarking.
    /// </summary>
    public static bool UseLegacyParallelFor => _useLegacyParallelFor;

    private static int ResolveWorkerCount()
    {
        string? env = Environment.GetEnvironmentVariable("GLACIER_CPU_THREADS");
        if (!string.IsNullOrWhiteSpace(env) && int.TryParse(env, out int requested) && requested > 0)
            return Math.Clamp(requested, 1, Environment.ProcessorCount);

        int logical = Environment.ProcessorCount;
        // On SMT CPUs (>= 8 logical threads), physical core count avoids hyperthread thrashing
        // on memory-bandwidth- and L1/L2-saturated AVX-512/AVX2 GEMV kernels.
        return logical >= 8 ? Math.Max(4, logical / 2) : Math.Max(1, logical);
    }

    private static Thread[]? InitializeWorkers()
    {
        if (_workerCount <= 1 || _useLegacyParallelFor)
            return null;

        var workers = new Thread[_workerCount - 1];
        for (int i = 0; i < workers.Length; i++)
        {
            int workerId = i + 1;
            var t = new Thread(() => WorkerLoop(workerId))
            {
                IsBackground = true,
                Name = $"GlacierCpuPool-{workerId}"
            };
            try
            {
                t.Priority = ThreadPriority.AboveNormal;
            }
            catch
            {
                // Ignore on restricted platforms/sandboxes.
            }
            t.Start();
            workers[i] = t;
        }
        return workers;
    }

    private static void WorkerLoop(int workerId)
    {
        int seenGen = 0;
        while (true)
        {
            int nextGen = seenGen;
            // Hybrid spin-wait: keep cores warm across intra-token layer barriers without stealing boost TDP
            for (int s = 0; s < 256; s++)
            {
                nextGen = Volatile.Read(ref _generation);
                if (nextGen != seenGen)
                    break;
                Thread.SpinWait(16);
            }

            if (nextGen == seenGen)
            {
                lock (_sleepGate)
                {
                    nextGen = Volatile.Read(ref _generation);
                    if (nextGen == seenGen)
                    {
                        Interlocked.Increment(ref _sleepingCount);
                        try
                        {
                            while ((nextGen = Volatile.Read(ref _generation)) == seenGen)
                                Monitor.Wait(_sleepGate);
                        }
                        finally
                        {
                            Interlocked.Decrement(ref _sleepingCount);
                        }
                    }
                }
            }

            seenGen = nextGen;

            try
            {
                int active = Volatile.Read(ref _activeWorkers);
                if (workerId < active)
                {
                    int total = _totalItems;
                    var fn = _fn;
                    nint ctx = _ctx;
                    int chunk = (total + active - 1) / active;
                    int start = workerId * chunk;
                    int end = Math.Min(start + chunk, total);
                    if (start < end && fn != null)
                    {
                        fn(start, end, ctx);
                    }
                }
            }
            catch (Exception ex)
            {
                Interlocked.CompareExchange(ref _workerException, ex, null);
            }
            finally
            {
                Interlocked.Increment(ref _completed);
            }
        }
    }

    /// <summary>
    /// Executes <paramref name="body"/> over contiguous chunks covering <c>[0, totalItems)</c>
    /// using the persistent lock-free worker pool without managed allocations.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ParallelFor(
        int totalItems,
        delegate*<int, int, nint, void> body,
        nint ctx,
        int minItemsPerWorker = 1)
    {
        if (totalItems <= 0 || body == null)
            return;

        if (minItemsPerWorker < 1)
            minItemsPerWorker = 1;

        int maxWorkers = _workerCount;
        int active = Math.Min(maxWorkers, (totalItems + minItemsPerWorker - 1) / minItemsPerWorker);
        if (active <= 1)
        {
            body(0, totalItems, ctx);
            return;
        }

        if (_useLegacyParallelFor || _workers == null)
        {
            LegacyParallelFor(totalItems, active, body, ctx);
            return;
        }

        // Reentrancy / concurrent caller guard: never deadlock on nested dispatches.
        if (Interlocked.CompareExchange(ref _inUse, 1, 0) != 0)
        {
            LegacyParallelFor(totalItems, active, body, ctx);
            return;
        }

        bool dispatched = false;
        Exception? callerException = null;
        Exception? workerException = null;
        try
        {
            _fn = body;
            _ctx = ctx;
            _totalItems = totalItems;
            _activeWorkers = active;
            Volatile.Write(ref _workerException, null);
            Volatile.Write(ref _completed, 1);

            Interlocked.Increment(ref _generation);
            dispatched = true;
            if (Volatile.Read(ref _sleepingCount) > 0)
            {
                lock (_sleepGate)
                    Monitor.PulseAll(_sleepGate);
            }

            int chunk = (totalItems + active - 1) / active;
            int end0 = Math.Min(chunk, totalItems);
            if (end0 > 0)
            {
                try
                {
                    body(0, end0, ctx);
                }
                catch (Exception ex)
                {
                    callerException = ex;
                }
            }
        }
        finally
        {
            if (dispatched)
            {
                while (Volatile.Read(ref _completed) < _workerCount)
                    Thread.SpinWait(4);
                workerException = Interlocked.Exchange(ref _workerException, null);
            }
            _fn = null;
            _ctx = 0;
            Volatile.Write(ref _workerException, null);
            Volatile.Write(ref _inUse, 0);
        }

        if (callerException is not null)
            ExceptionDispatchInfo.Capture(callerException).Throw();
        if (workerException is not null)
            ExceptionDispatchInfo.Capture(workerException).Throw();
    }

    private static void LegacyParallelFor(
        int totalItems,
        int active,
        delegate*<int, int, nint, void> body,
        nint ctx)
    {
        int chunk = (totalItems + active - 1) / active;
        Exception? callerException = null;
        Exception? workerException = null;
        Parallel.For(0, active, t =>
        {
            int start = t * chunk;
            int end = Math.Min(start + chunk, totalItems);
            if (start < end)
            {
                try
                {
                    body(start, end, ctx);
                }
                catch (Exception ex)
                {
                    if (t == 0)
                        Volatile.Write(ref callerException, ex);
                    else
                        Interlocked.CompareExchange(ref workerException, ex, null);
                }
            }
        });

        if (callerException is not null)
            ExceptionDispatchInfo.Capture(callerException).Throw();
        if (workerException is not null)
            ExceptionDispatchInfo.Capture(workerException).Throw();
    }
}
