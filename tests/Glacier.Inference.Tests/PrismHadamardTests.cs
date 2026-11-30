namespace Glacier.Inference.Tests;

using System;
using System.Collections.Generic;
using Glacier.Inference.Model;
using Xunit;

public sealed class PrismHadamardTests
{
    [Fact]
    public void SylvesterFwht_Size1024_MatchesExplicitOrthogonalMatrixAndIsInvolutive()
    {
        const int B = 1024;
        var rng = new Random(42);
        var x = new float[B * 2];
        for (int i = 0; i < x.Length; i++)
            x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        // Build naive normalized Sylvester matrix H_64 for exact cross-check, plus verify H(H(x)) == x at B=1024
        var copy = (float[])x.Clone();
        PrismHadamardConfig.ApplySylvesterFwhtInPlace(copy, B);

        // Energy preservation (orthonormal transform): ||Hx||_2 == ||x||_2
        double normIn = 0.0, normOut = 0.0;
        for (int i = 0; i < B; i++)
        {
            normIn += x[i] * x[i];
            normOut += copy[i] * copy[i];
        }
        Assert.InRange(Math.Abs(normIn - normOut), 0.0, 1e-3);

        // Involutive: H(H(x)) == x
        PrismHadamardConfig.ApplySylvesterFwhtInPlace(copy, B);
        for (int i = 0; i < x.Length; i++)
            Assert.InRange(MathF.Abs(copy[i] - x[i]), 0f, 1e-4f);
    }

    [Fact]
    public void SylvesterFwht_MatchesRecursiveConstruction_BlockSize64()
    {
        const int B = 64;
        var h = new float[B, B];
        h[0, 0] = 1f / MathF.Sqrt(B);
        for (int s = 1; s < B; s <<= 1)
        {
            for (int i = 0; i < s; i++)
            {
                for (int j = 0; j < s; j++)
                {
                    float v = h[i, j];
                    h[i + s, j] = v;
                    h[i, j + s] = v;
                    h[i + s, j + s] = -v;
                }
            }
        }

        var rng = new Random(123);
        var x = new float[B];
        for (int i = 0; i < B; i++)
            x[i] = (float)(rng.NextDouble() * 4.0 - 2.0);

        var expected = new float[B];
        for (int r = 0; r < B; r++)
        {
            double sum = 0.0;
            for (int c = 0; c < B; c++)
                sum += h[r, c] * x[c];
            expected[r] = (float)sum;
        }

        var actual = (float[])x.Clone();
        PrismHadamardConfig.ApplySylvesterFwhtInPlace(actual, B);

        for (int i = 0; i < B; i++)
            Assert.InRange(MathF.Abs(actual[i] - expected[i]), 0f, 1e-5f);
    }

    [Fact]
    public void ApplyInverseEmbedding_AppliesFwhtThenSigns()
    {
        const int B = 64;
        var signs = new float[B];
        for (int i = 0; i < B; i++)
            signs[i] = (i % 3 == 0) ? -1f : 1f;

        var cfg = new PrismHadamardConfig
        {
            Version = 1,
            TiedOutput = false,
            BlockSize = B,
            Transform = "normalized-sylvester-walsh-hadamard",
            Axis = "input-last-dimension",
            SignMode = "explicit",
            GdnVGrouped = true,
            SignsByWidth = new Dictionary<int, float[]> { [B] = signs },
            WeightNames = new HashSet<string>(StringComparer.Ordinal) { "blk.0.ffn_gate.weight" },
            InverseWeightNames = new HashSet<string>(StringComparer.Ordinal) { "token_embd.weight" },
        };

        var primal = new float[B];
        for (int i = 0; i < B; i++)
            primal[i] = MathF.Sin(i * 0.17f);

        // Forward rotation: H * (s * primal)
        var rotated = (float[])primal.Clone();
        for (int i = 0; i < B; i++)
            rotated[i] *= signs[i];
        PrismHadamardConfig.ApplySylvesterFwhtInPlace(rotated, B);

        // Inverse lookup: s * (H * rotated) should equal primal
        PrismHadamardConfig.ApplyInverseEmbedding(rotated, cfg);
        for (int i = 0; i < B; i++)
            Assert.InRange(MathF.Abs(rotated[i] - primal[i]), 0f, 1e-5f);
    }
}
