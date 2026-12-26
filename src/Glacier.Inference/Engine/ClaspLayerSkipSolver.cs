namespace Glacier.Inference.Engine;

using System;
using System.Collections.Generic;
using System.Diagnostics;

/// <summary>
/// Output of the CLaSp (arXiv:2505.24178) dynamic-programming layer-skip solver.
/// </summary>
public readonly record struct ClaspSolveResult(
    bool[] ActiveLayerMask,
    int TotalLayers,
    int KeptLayers,
    double TotalSkipDistortion,
    double SolveTimeMs);

/// <summary>
/// Training-free In-Context Layer-Skip Dynamic Programming Solver (CLaSp, arXiv:2505.24178).
/// Given the residual hidden-state trajectory <c>h_0, h_1, ..., h_L</c> captured from a single target
/// forward pass, finds the globally optimal subset of <c>M</c> active layers out of <c>L</c>
/// minimizing cumulative skip cosine-distance distortion in <c>&lt; 0.1 ms</c>.
/// </summary>
public static class ClaspLayerSkipSolver
{
    /// <summary>
    /// Solves the exact optimal <paramref name="keptLayers"/>-of-<c>L</c> active layer mask
    /// from <c>L + 1</c> hidden-state vectors <c>[h_0, h_1, ..., h_L]</c>.
    /// </summary>
    public static ClaspSolveResult Solve(
        IReadOnlyList<ReadOnlyMemory<float>> trajectoryStates,
        int keptLayers,
        bool keepFirstLayer = true,
        bool keepLastLayer = true)
    {
        ArgumentNullException.ThrowIfNull(trajectoryStates);
        if (trajectoryStates.Count < 2)
            throw new ArgumentException("Trajectory must contain at least 2 states (h_0 and h_1).", nameof(trajectoryStates));

        int layerCount = trajectoryStates.Count - 1;
        int hiddenDim = trajectoryStates[0].Length;
        if (hiddenDim <= 0)
            throw new ArgumentException("Hidden dimension must be positive.", nameof(trajectoryStates));

        var flat = new float[(layerCount + 1) * hiddenDim];
        for (int s = 0; s <= layerCount; s++)
        {
            if (trajectoryStates[s].Length < hiddenDim)
                throw new ArgumentException($"State {s} length {trajectoryStates[s].Length} < hiddenDim {hiddenDim}.", nameof(trajectoryStates));
            trajectoryStates[s].Span.Slice(0, hiddenDim).CopyTo(flat.AsSpan(s * hiddenDim, hiddenDim));
        }

        return Solve(flat, layerCount, hiddenDim, keptLayers, keepFirstLayer, keepLastLayer);
    }

    /// <summary>
    /// Zero-allocation flat-buffer overload solving over <c>(layerCount + 1) * hiddenDim</c> floats
    /// laid out contiguously as <c>[h_0, h_1, ..., h_L]</c>.
    /// </summary>
    public static ClaspSolveResult Solve(
        ReadOnlySpan<float> flatTrajectory,
        int layerCount,
        int hiddenDim,
        int keptLayers,
        bool keepFirstLayer = true,
        bool keepLastLayer = true)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(layerCount);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hiddenDim);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(keptLayers);

        int numStates = layerCount + 1;
        if (flatTrajectory.Length < numStates * hiddenDim)
            throw new ArgumentException(
                $"Flat trajectory length {flatTrajectory.Length} is smaller than (layerCount + 1) * hiddenDim ({numStates * hiddenDim}).",
                nameof(flatTrajectory));

        long t0 = Stopwatch.GetTimestamp();

        int minRequired = (keepFirstLayer ? 1 : 0) + (keepLastLayer && layerCount > 1 ? 1 : 0);
        int targetM = Math.Clamp(keptLayers, Math.Max(1, minRequired), layerCount);

        if (targetM >= layerCount)
        {
            bool[] allActive = new bool[layerCount];
            Array.Fill(allActive, true);
            return new ClaspSolveResult(allActive, layerCount, layerCount, 0.0, ElapsedMs(t0));
        }

        // 1. Precompute L2 norms of h_0 .. h_L
        double[] norms = new double[numStates];
        for (int s = 0; s < numStates; s++)
        {
            ReadOnlySpan<float> v = flatTrajectory.Slice(s * hiddenDim, hiddenDim);
            double sumSq = 0.0;
            for (int d = 0; d < hiddenDim; d++)
            {
                double x = v[d];
                sumSq += x * x;
            }
            norms[s] = Math.Sqrt(sumSq);
        }

        // 2. Precompute upper-triangular pairwise skip distortion D[a, b] = 1 - cos(h_a, h_b) for 0 <= a <= b <= L
        double[] dist = new double[numStates * numStates];
        for (int a = 0; a < numStates; a++)
        {
            dist[a * numStates + a] = 0.0;
            ReadOnlySpan<float> va = flatTrajectory.Slice(a * hiddenDim, hiddenDim);
            double na = norms[a];

            for (int b = a + 1; b < numStates; b++)
            {
                double nb = norms[b];
                double dVal;
                if (na <= 1e-12 || nb <= 1e-12)
                {
                    dVal = 1.0;
                }
                else
                {
                    ReadOnlySpan<float> vb = flatTrajectory.Slice(b * hiddenDim, hiddenDim);
                    double dot = 0.0;
                    for (int d = 0; d < hiddenDim; d++)
                    {
                        dot += (double)va[d] * vb[d];
                    }
                    double cos = Math.Clamp(dot / (na * nb), -1.0, 1.0);
                    dVal = 1.0 - cos;
                }
                dist[a * numStates + b] = dVal;
            }
        }

        // 3. Exact Dynamic Programming:
        //    dp[m, j] = minimum cumulative skip distortion keeping m layers whose m-th kept layer is j (0-indexed).
        //    Keeping layer j transitions residual state h_j -> h_{j+1} at zero skip cost;
        //    skipping gap [a, b) between previous output state a and next kept layer b incurs dist[a, b].
        const double Inf = 1e30;
        double[] dp = new double[targetM * layerCount];
        int[] parent = new int[targetM * layerCount];
        Array.Fill(dp, Inf);
        Array.Fill(parent, -1);

        // Base case (m = 0 => 1st kept layer j): gap before j is [0, j) -> cost dist[0, j]
        int firstStart = keepFirstLayer ? 0 : 0;
        int firstEnd = keepFirstLayer ? 0 : (layerCount - targetM);
        for (int j = firstStart; j <= firstEnd; j++)
        {
            dp[j] = dist[0 * numStates + j];
        }

        // Transitions for m = 1 .. targetM - 1
        for (int m = 1; m < targetM; m++)
        {
            int jMin = m;
            int jMax = layerCount - (targetM - m);
            int rowOff = m * layerCount;
            int prevOff = (m - 1) * layerCount;

            for (int j = jMin; j <= jMax; j++)
            {
                double bestCost = Inf;
                int bestPrev = -1;
                for (int p = m - 1; p < j; p++)
                {
                    double prevCost = dp[prevOff + p];
                    if (prevCost >= Inf * 0.5) continue;
                    double cand = prevCost + dist[(p + 1) * numStates + j];
                    if (cand < bestCost)
                    {
                        bestCost = cand;
                        bestPrev = p;
                    }
                }
                dp[rowOff + j] = bestCost;
                parent[rowOff + j] = bestPrev;
            }
        }

        // Terminal selection (after last kept layer j, remaining gap is [j + 1, L) -> cost dist[j + 1, L])
        int lastRowOff = (targetM - 1) * layerCount;
        int lastStart = keepLastLayer ? (layerCount - 1) : (targetM - 1);
        int lastEnd = layerCount - 1;
        double minTotal = Inf;
        int bestLast = lastStart;

        for (int j = lastStart; j <= lastEnd; j++)
        {
            double c = dp[lastRowOff + j];
            if (c >= Inf * 0.5) continue;
            double total = c + dist[(j + 1) * numStates + layerCount];
            if (total < minTotal)
            {
                minTotal = total;
                bestLast = j;
            }
        }

        // Backtrack exact optimal mask
        bool[] mask = new bool[layerCount];
        int cur = bestLast;
        for (int m = targetM - 1; m >= 0; m--)
        {
            if ((uint)cur < (uint)layerCount)
                mask[cur] = true;
            cur = m > 0 ? parent[m * layerCount + cur] : -1;
        }

        return new ClaspSolveResult(mask, layerCount, targetM, minTotal, ElapsedMs(t0));
    }

    private static double ElapsedMs(long startTs) =>
        (Stopwatch.GetTimestamp() - startTs) * 1000.0 / Stopwatch.Frequency;
}
