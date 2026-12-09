namespace Glacier.Inference.Tests;

using System;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using Glacier.Inference.Cli;
using Glacier.Inference.Compression;
using Xunit;

public sealed class NeuralZipCliTests
{
    private sealed class ByteIdentityLogitProvider : INextTokenLogitProvider
    {
        public int VocabSize => 256;
        public int MaxSeqLen => 1024;
        public int BosTokenId => -1;
        public void Reset() { }

        public void ForwardToken(int tokenId, int position, Span<float> logitsOut)
        {
            logitsOut.Slice(0, 256).Clear();
            // Favor ASCII lowercase / spaces / repeating byte strongly so predictable text compresses well
            logitsOut[tokenId] = 3.5f;
            if (tokenId + 1 < 256) logitsOut[tokenId + 1] = 2.0f;
            logitsOut[(byte)' '] = 1.5f;
            logitsOut[(byte)'a'] = 1.5f;
            logitsOut[(byte)'e'] = 1.5f;
        }
    }

    [Fact]
    public void NeuralZipArchive_UnsealedRoundTrip_IsBitExactAndVerifiesBlake3()
    {
        byte[] payload = Encoding.UTF8.GetBytes("Glacier NeuralZip lossless archive test: aaaaabbbbbccccc 1234567890!");
        int[] tokens = new int[payload.Length];
        for (int i = 0; i < payload.Length; i++) tokens[i] = payload[i];

        var encProvider = new NeuralProbabilityProvider(
            new ByteIdentityLogitProvider(),
            precisionBits: 16,
            adaptationOptions: new OnlineAdaptationOptions { EnableTemperatureCalibration = true, EnableCacheMixing = false });

        var comp = NeuralZipArchive.Compress(
            payload,
            tokens,
            encProvider,
            useBosToken: false,
            enableOnlineTemperature: true);

        Assert.False(comp.IsSealed);
        Assert.Equal(payload.Length, comp.RawBytes);
        Assert.Equal(payload.Length, comp.TokenCount);
        Assert.True(comp.ArchiveBytes.Length > NeuralZipArchive.HeaderBytes);

        var dec = NeuralZipArchive.Decompress(
            comp.ArchiveBytes,
            providerFactory: (prec, onlineTemp) => new NeuralProbabilityProvider(
                new ByteIdentityLogitProvider(),
                precisionBits: prec,
                adaptationOptions: onlineTemp
                    ? new OnlineAdaptationOptions { EnableTemperatureCalibration = true, EnableCacheMixing = false }
                    : OnlineAdaptationOptions.Disabled),
            tokenToBytes: tok => [(byte)tok]);

        Assert.False(dec.WasSealed);
        Assert.Equal(payload, dec.PayloadBytes);
        Assert.Equal(comp.Blake3Hash, dec.Blake3Hash);

        // Tamper with a single bit in the BLAKE3 header and verify strict rejection
        byte[] tampered = comp.ArchiveBytes.ToArray();
        tampered[20] ^= 0x01;
        Assert.Throws<InvalidDataException>(() => NeuralZipArchive.Decompress(
            tampered,
            providerFactory: (prec, onlineTemp) => new NeuralProbabilityProvider(
                new ByteIdentityLogitProvider(),
                precisionBits: prec,
                adaptationOptions: onlineTemp
                    ? new OnlineAdaptationOptions { EnableTemperatureCalibration = true, EnableCacheMixing = false }
                    : OnlineAdaptationOptions.Disabled),
            tokenToBytes: tok => [(byte)tok]));
    }

    [Fact]
    public void NeuralZipArchive_SealedGpqcRoundTrip_DecryptsAndVerifiesBlake3()
    {
        byte[] payload = Encoding.UTF8.GetBytes("Top-secret telemetry payload sealed in GlacierEnvelope .gpqc v1!");
        int[] tokens = new int[payload.Length];
        for (int i = 0; i < payload.Length; i++) tokens[i] = payload[i];

        string testPassphrase = "glacier-unit-test-ephemeral-passphrase";
        var encProvider = new NeuralProbabilityProvider(
            new ByteIdentityLogitProvider(),
            precisionBits: 16,
            adaptationOptions: OnlineAdaptationOptions.Disabled);

        var comp = NeuralZipArchive.Compress(
            payload,
            tokens,
            encProvider,
            useBosToken: false,
            enableOnlineTemperature: false,
            sealPassphrase: testPassphrase.AsSpan());

        Assert.True(comp.IsSealed);
        Assert.True(NeuralZipArchive.IsSealedEnvelope(comp.ArchiveBytes));

        // Missing passphrase must fail clearly
        Assert.Throws<InvalidOperationException>(() => NeuralZipArchive.Decompress(
            comp.ArchiveBytes,
            providerFactory: (prec, _) => new NeuralProbabilityProvider(new ByteIdentityLogitProvider(), prec, OnlineAdaptationOptions.Disabled),
            tokenToBytes: tok => [(byte)tok]));

        // Correct passphrase must unseal + decompress bit-identically
        var dec = NeuralZipArchive.Decompress(
            comp.ArchiveBytes,
            providerFactory: (prec, _) => new NeuralProbabilityProvider(new ByteIdentityLogitProvider(), prec, OnlineAdaptationOptions.Disabled),
            tokenToBytes: tok => [(byte)tok],
            sealPassphrase: testPassphrase.AsSpan());

        Assert.True(dec.WasSealed);
        Assert.Equal(payload, dec.PayloadBytes);
        Assert.Equal(comp.Blake3Hash, dec.Blake3Hash);
    }

    [Fact]
    public void NeuralZipArchive_AnalyzeLineSurprisal_RanksAnomalousLineAboveRepeatingNoise()
    {
        var sb = new StringBuilder();
        for (int i = 0; i < 6; i++)
            sb.AppendLine("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
        sb.AppendLine("CRITICAL_ANOMALY_XYZ_987654321_QZV");
        for (int i = 0; i < 4; i++)
            sb.AppendLine("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");

        var provider = new NeuralProbabilityProvider(
            new ByteIdentityLogitProvider(),
            precisionBits: 16,
            adaptationOptions: OnlineAdaptationOptions.Disabled);

        SurprisalReport report = NeuralZipArchive.AnalyzeLineSurprisal(
            sb.ToString(),
            line =>
            {
                byte[] b = Encoding.UTF8.GetBytes(line);
                int[] t = new int[b.Length];
                for (int i = 0; i < b.Length; i++) t[i] = b[i];
                return t;
            },
            provider,
            useBosToken: false,
            newlineTokenId: (byte)'\n',
            topK: 3);

        Assert.NotEmpty(report.TopAnomalousLines);
        Assert.Contains("CRITICAL_ANOMALY_XYZ_987654321_QZV", report.TopAnomalousLines[0].LineText);
        Assert.Equal(7, report.TopAnomalousLines[0].LineNumber);
        Assert.True(report.TopAnomalousLines[0].BitsPerChar > report.TopAnomalousLines[1].BitsPerChar);
    }

    [Theory]
    [InlineData("zip")]
    [InlineData("unzip")]
    [InlineData("surprisal")]
    public async Task CliHelpCommands_ReturnZero(string subcommand)
    {
        int exitCode = await Glacier.Inference.Cli.Program.Main([subcommand, "--help"]);
        Assert.Equal(0, exitCode);
    }
}
