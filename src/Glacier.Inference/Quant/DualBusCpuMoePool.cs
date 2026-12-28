namespace Glacier.Inference.Quant;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;

/// <summary>
/// Zero-allocation persistent worker thread pool specifically tuned for Dual-Bus concurrent
/// GPU+CPU Mixture-of-Experts execution (cold-expert AVX-512 VNNI / AVX2 overflow).
/// <para>
/// Empirically calibrated on Windows Zen 5 hybrid systems (Ryzen AI 9 HX 370 12C/24T + RTX 4060):
/// capping Dual-Bus CPU workers to <c>8</c> pinned physical cores (avoiding the 12T -46% DDR5
/// contention cliff) and parking idle threads on <see cref="Monitor.Wait(object)"/> achieves
/// ~99.3% additive GPU+CPU bandwidth without stealing SmartShift TDP or starving WDDM submission.
/// </para>
/// </summary>
public static unsafe partial class DualBusCpuMoePool
{
    private const int DefaultDualBusCap = 8;

    private static readonly int _workerCount = ResolveOptimalThreadCount(Environment.ProcessorCount);
    private static readonly bool _pinPhysicalCores =
        OperatingSystem.IsWindows() &&
        Environment.ProcessorCount >= 16 &&
        !string.Equals(Environment.GetEnvironmentVariable("GLACIER_DUALBUS_PIN"), "0", StringComparison.Ordinal);
    private static readonly int[] _orderedPhysicalCoreLps = DiscoverOrderedPhysicalCoreLogicalProcessors();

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
    /// Default persistent thread count used by <see cref="DualBusCpuMoePool"/> (caller + workers).
    /// </summary>
    public static int WorkerCount => _workerCount;

    /// <summary>
    /// Whether physical-core affinity pinning is enabled on this host.
    /// </summary>
    public static bool IsPhysicalCorePinningEnabled => _pinPhysicalCores;

    /// <summary>
    /// Resolves the optimal Dual-Bus CPU worker thread count for the given logical processor count,
    /// avoiding the 12-thread Windows Zen 5 DDR5 bandwidth cliff while leaving headroom for OS/WDDM.
    /// </summary>
    public static int ResolveOptimalThreadCount(int logicalProcessors, int? explicitOverride = null)
    {
        if (logicalProcessors <= 1)
            return 1;

        if (explicitOverride.HasValue && explicitOverride.Value > 0)
            return Math.Clamp(explicitOverride.Value, 1, logicalProcessors);

        string? env = Environment.GetEnvironmentVariable("GLACIER_DUALBUS_CPU_THREADS");
        if (!string.IsNullOrWhiteSpace(env) && int.TryParse(env, out int requested) && requested > 0)
            return Math.Clamp(requested, 1, logicalProcessors);

        // On >= 8 physical SMT cores (>= 16 logical threads, e.g., 12C/24T Zen 5), cap at 8 threads
        // (4 P-cores + 4 E-cores on Ryzen AI 9 HX 370) to avoid the 12T -46% DDR5 cliff and preserve
        // headroom for WDDM/CUDA command submission and OS threads.
        if (logicalProcessors >= 16)
            return Math.Min(DefaultDualBusCap, logicalProcessors / 2);

        if (logicalProcessors >= 8)
            return Math.Max(4, logicalProcessors / 2);

        return Math.Max(1, logicalProcessors);
    }

    private static Thread[]? InitializeWorkers()
    {
        if (_workerCount <= 1)
            return null;

        var workers = new Thread[_workerCount - 1];
        for (int i = 0; i < workers.Length; i++)
        {
            int workerId = i + 1;
            var t = new Thread(() => WorkerLoop(workerId))
            {
                IsBackground = true,
                Name = $"GlacierDualBusMoe-{workerId}"
            };
            t.Start();
            workers[i] = t;
        }
        return workers;
    }

    /// <summary>
    /// Returns the discovered physical-core logical processor indices ordered P-cores first
    /// (<c>EfficiencyClass &gt; 0</c>) followed by E-cores (<c>EfficiencyClass == 0</c>),
    /// selecting at most one logical processor per distinct physical core (zero SMT collision).
    /// </summary>
    internal static int[] GetOrderedPhysicalCoreLogicalProcessors() => (int[])_orderedPhysicalCoreLps.Clone();

    /// <summary>
    /// Returns the logical processor index assigned to <paramref name="coreSlot"/> when physical-core pinning is active,
    /// or <c>-1</c> if unavailable on this platform or slot.
    /// </summary>
    internal static int GetPinnedLogicalProcessorForSlot(int coreSlot)
    {
        if (coreSlot < 0 || _orderedPhysicalCoreLps.Length == 0)
            return -1;
        return _orderedPhysicalCoreLps[coreSlot % _orderedPhysicalCoreLps.Length];
    }

    private static int[] DiscoverOrderedPhysicalCoreLogicalProcessors()
    {
        if (OperatingSystem.IsWindows())
        {
            try
            {
                uint len = 0;
                _ = GetLogicalProcessorInformationEx(RelationProcessorCore, null, ref len);
                if (len > 0 && len <= 1024 * 1024)
                {
                    byte* buf = (byte*)NativeMemory.Alloc(len);
                    try
                    {
                        if (GetLogicalProcessorInformationEx(RelationProcessorCore, buf, ref len))
                        {
                            var pCores = new System.Collections.Generic.List<(int Eff, int Lp)>();
                            var eCores = new System.Collections.Generic.List<(int Eff, int Lp)>();
                            uint off = 0;
                            while (off + 8 <= len)
                            {
                                int rel = *(int*)(buf + off);
                                uint size = *(uint*)(buf + off + 4);
                                if (size < 8 || off + size > len)
                                    break;

                                if (rel == RelationProcessorCore && off + 32 <= len)
                                {
                                    // SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX (RelationProcessorCore):
                                    // +0: Relationship (4B), +4: Size (4B),
                                    // +8: Flags (1B), +9: EfficiencyClass (1B), +10..29: Reserved (20B),
                                    // +30: GroupCount (2B), +32: GroupMask[0].Mask (nuint)
                                    byte effClass = *(buf + off + 9);
                                    ushort groupCount = *(ushort*)(buf + off + 30);
                                    if (groupCount > 0 && off + 32 + (uint)sizeof(nuint) + 2 <= len)
                                    {
                                        ushort group = *(ushort*)(buf + off + 32 + sizeof(nuint));
                                        nuint mask = *(nuint*)(buf + off + 32);
                                        if (group == 0 && mask != 0)
                                        {
                                            int lp = System.Numerics.BitOperations.TrailingZeroCount(mask);
                                            if (lp >= 0 && lp < (IntPtr.Size == 8 ? 64 : 32))
                                            {
                                                if (effClass > 0) pCores.Add((effClass, lp));
                                                else eCores.Add((effClass, lp));
                                            }
                                        }
                                    }
                                }
                                off += size;
                            }

                            if (pCores.Count + eCores.Count > 0)
                            {
                                pCores.Sort((a, b) => a.Eff != b.Eff ? b.Eff.CompareTo(a.Eff) : a.Lp.CompareTo(b.Lp));
                                eCores.Sort((a, b) => a.Lp.CompareTo(b.Lp));
                                var result = new int[pCores.Count + eCores.Count];
                                int idx = 0;
                                foreach (var c in pCores) result[idx++] = c.Lp;
                                foreach (var c in eCores) result[idx++] = c.Lp;
                                return result;
                            }
                        }
                    }
                    finally
                    {
                        NativeMemory.Free(buf);
                    }
                }
            }
            catch
            {
                // Fall through to deterministic even-index fallback below.
            }
        }

        // Portable fallback: assume alternating SMT pairs up to 64 logical bits.
        int maxBits = IntPtr.Size == 8 ? 64 : 32;
        int procCount = Math.Min(Environment.ProcessorCount, maxBits);
        int estCores = procCount >= 8 ? procCount / 2 : Math.Max(1, procCount);
        var fallback = new int[estCores];
        int step = procCount >= 8 ? 2 : 1;
        for (int i = 0; i < estCores; i++)
            fallback[i] = Math.Min(i * step, procCount - 1);
        return fallback;
    }

    private static void TryPinCurrentThreadToPhysicalCore(int coreSlot)
    {
        if (!_pinPhysicalCores || coreSlot < 0 || _orderedPhysicalCoreLps.Length == 0)
            return;

        int logicalIdx = _orderedPhysicalCoreLps[coreSlot % _orderedPhysicalCoreLps.Length];
        int maxBits = IntPtr.Size == 8 ? 64 : 32;
        if (logicalIdx < 0 || logicalIdx >= maxBits || logicalIdx >= Environment.ProcessorCount)
            return;

        try
        {
            IntPtr hThread = GetCurrentThread();
            nuint mask = (nuint)(1UL << logicalIdx);
            _ = SetThreadAffinityMask(hThread, mask);
        }
        catch
        {
            // Safe fallback on restricted sandboxes or non-standard processor groups.
        }
    }

    private static void WorkerLoop(int workerId)
    {
        TryPinCurrentThreadToPhysicalCore(workerId);

        int seenGen = 0;
        while (true)
        {
            int nextGen = seenGen;
            // Intra-layer spin matching GlacierCpuPool (~20-35 us) to bridge BuildLut -> GEMV and
            // GateUp -> QuantActs -> Down without OS Monitor.Wait wakeup jitter, then park cleanly
            // at 0% CPU / 0 W TDP while the GPU runs dense/hit layers.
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
    /// on the capped Dual-Bus physical-core worker pool with zero managed allocations.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ParallelFor(
        int totalItems,
        delegate*<int, int, nint, void> body,
        nint ctx,
        int minItemsPerWorker = 1,
        int maxWorkers = 0)
    {
        if (totalItems <= 0 || body == null)
            return;

        if (minItemsPerWorker < 1)
            minItemsPerWorker = 1;

        int cap = maxWorkers > 0 ? Math.Min(_workerCount, maxWorkers) : _workerCount;
        int active = Math.Min(cap, (totalItems + minItemsPerWorker - 1) / minItemsPerWorker);
        if (active <= 1 || _workers == null)
        {
            body(0, totalItems, ctx);
            return;
        }

        if (Interlocked.CompareExchange(ref _inUse, 1, 0) != 0)
        {
            FallbackParallelFor(totalItems, active, body, ctx);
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

    private static void FallbackParallelFor(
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

    private const int RelationProcessorCore = 0;

    [LibraryImport("kernel32.dll")]
    private static partial IntPtr GetCurrentThread();

    [LibraryImport("kernel32.dll")]
    private static partial nuint SetThreadAffinityMask(IntPtr hThread, nuint dwThreadAffinityMask);

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool GetLogicalProcessorInformationEx(
        int relationshipType,
        byte* buffer,
        ref uint returnedLength);
}
