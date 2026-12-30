// <copyright file="Pillar25GrammarDecodingTests.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Gpu.D3D12;
using Glacier.Inference.Grammar;
using Glacier.Inference.Sampling;
using Glacier.Inference.Tokenizer;
using Xunit;
using Xunit.Abstractions;

namespace Glacier.Inference.Tests;

public sealed class Pillar25GrammarDecodingTests
{
    private readonly ITestOutputHelper _output;

    public Pillar25GrammarDecodingTests(ITestOutputHelper output)
    {
        _output = output;
    }

    /// <summary>
    /// Builds a compact byte-level BPE test vocabulary containing ASCII chars, merged JSON/BPE
    /// tokens (e.g. ": ", ",\n  \"", "{\n  \""), UTF-8 multi-byte tokens («, », é), raw control bytes,
    /// invalid UTF-8 bytes, <think>/</think>, and EOS.
    /// </summary>
    private static (GrammarVocabulary Vocab, Dictionary<string, int> PieceMap, int EosId, int ThinkStartId, int ThinkEndId) BuildRichBpeTestVocab()
    {
        var pieces = new List<byte[]>();
        var map = new Dictionary<string, int>(StringComparer.Ordinal);

        int AddStr(string s)
        {
            int id = pieces.Count;
            pieces.Add(Encoding.UTF8.GetBytes(s));
            map[s] = id;
            return id;
        }

        int AddRaw(string key, byte[] raw)
        {
            int id = pieces.Count;
            pieces.Add(raw);
            map[key] = id;
            return id;
        }

        // Single printable ASCII characters 0x20..0x7E
        for (int b = 0x20; b <= 0x7E; b++)
        {
            AddStr(((char)b).ToString());
        }

        // Merged BPE punctuation / whitespace tokens (spec Section 7)
        AddStr(": ");
        AddStr(", ");
        AddStr(",\n  \"");
        AddStr("{\n  \"");
        AddStr("\n}");
        AddStr("\": ");
        AddStr("true");
        AddStr("false");
        AddStr("null");
        AddStr("click!");
        AddStr("type!");
        AddStr("scroll!");
        AddStr("down");
        AddStr("done");
        AddStr("«");
        AddStr("»");
        AddStr("«click!");
        AddStr("é");
        AddStr("\\n");
        AddStr("<tool_call>");
        AddStr("</tool_call>");
        AddStr("name");
        AddStr("count");
        AddStr("mode");
        AddStr("strict");
        AddStr("fast");
        AddStr("glacier");
        AddStr("city");
        AddStr("London");
        AddStr("arguments");
        AddStr("get_weather");
        AddStr("reasoning step ");

        // Raw control bytes & invalid UTF-8 tokens (must be masked inside JSON strings!)
        AddRaw("<RAW_NL>", [(byte)'\n']);
        AddRaw("<RAW_TAB>", [(byte)'\t']);
        AddRaw("<RAW_NUL>", [0x00]);
        AddRaw("<RAW_STR_WITH_NL>", Encoding.UTF8.GetBytes("bad\nline"));
        AddRaw("<INVALID_UTF8_FF>", [0xFF]);
        AddRaw("<INVALID_UTF8_OVERLONG>", [0xC0, 0xAF]);
        AddRaw("<INVALID_UTF8_LONE_CONT>", [0x80]);

        // Reasoning tags & stop token
        int thinkStartId = AddStr("<think>");
        int thinkEndId = AddStr("</think>");
        int eosId = pieces.Count;
        pieces.Add(Array.Empty<byte>());
        map["<eos>"] = eosId;

        var vocab = GrammarVocabulary.FromByteTable(
            "test-rich-bpe-v1",
            pieces.ToArray(),
            [eosId],
            thinkStartTokenId: thinkStartId,
            thinkEndTokenId: thinkEndId);

        return (vocab, map, eosId, thinkStartId, thinkEndId);
    }

    private static string DecodeByGreedyGrammar(
        GrammarVocabulary vocab,
        IGrammarConstraint grammar,
        int eosId,
        Func<int, float[]> logitsForStep,
        int maxSteps = 128)
    {
        var sampler = new Sampler(42);
        var state = grammar.InitialState;
        var mask = new uint[grammar.MaskWordCount];
        var bytes = new List<byte>(256);

        for (int step = 0; step < maxSteps; step++)
        {
            grammar.FillNextTokenMask(state, mask);
            float[] logits = logitsForStep(step);
            int tok = sampler.Sample(logits, SamplingOptions.Greedy, ReadOnlySpan<int>.Empty, mask);

            Assert.True(grammar.IsTokenAllowed(state, tok), $"Step {step}: sampled token {tok} was not allowed by bitmask.");
            Assert.True(grammar.TryAdvance(state, tok, out GrammarStateHandle next), $"Step {step}: TryAdvance failed for allowed token {tok}.");
            state = next;

            if (tok == eosId)
                break;

            bytes.AddRange(vocab.TokenBytes[tok]);
        }

        return Encoding.UTF8.GetString(bytes.ToArray());
    }

    [Fact]
    public void Phase0_StrictJsonSchema_WithMergedBpeTokensAndBounds_Produces100PercentValidJson()
    {
        var (vocab, map, eosId, _, _) = BuildRichBpeTestVocab();
        const string schema = """
            {
              "type": "object",
              "required": ["name", "count", "mode"],
              "additionalProperties": false,
              "properties": {
                "name": { "type": "string", "minLength": 2, "maxLength": 10 },
                "count": { "type": "integer", "minimum": 1, "maximum": 100 },
                "mode": { "enum": ["fast", "strict"] },
                "meta": {
                  "anyOf": [
                    { "type": "null" },
                    { "type": "boolean" }
                  ]
                }
              }
            }
            """;

        var opts = new GrammarCompileOptions
        {
            Kind = GrammarKind.JsonSchema,
            Strict = true,
            EnableThinkDormancyGate = false,
            PreferNativeLlguidance = false
        };

        using var grammar = GrammarCompiler.Compile(vocab, schema, opts, new GrammarCache());
        Assert.Equal("cleanroom-pda", grammar.BackendName);

        // Verify merged BPE tokens like "{\n  \"" and "\": " are explicitly allowed at the right states!
        var st0 = grammar.InitialState;
        Assert.True(grammar.IsTokenAllowed(st0, map["{\n  \""]), "Merged BPE token '{\\n  \"' should be allowed at root.");
        Assert.True(grammar.TryAdvance(st0, map["{\n  \""], out var st1));
        Assert.True(grammar.IsTokenAllowed(st1, map["name"]));
        Assert.True(grammar.TryAdvance(st1, map["name"], out var st2));
        Assert.True(grammar.IsTokenAllowed(st2, map["\": "]), "Merged BPE token '\": ' should be allowed after property name.");

        // Drive decoding with adversarial logits preferring garbage / out-of-range tokens
        var rng = new Random(1234);
        string output = DecodeByGreedyGrammar(vocab, grammar, eosId, step =>
        {
            var logits = new float[vocab.VocabSize];
            for (int i = 0; i < logits.Length; i++) logits[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
            // Strongly bias toward universally illegal tokens (raw NUL, invalid UTF-8) to prove bitmask blocks them
            logits[map["<RAW_NUL>"]] = 100f;
            logits[map["<INVALID_UTF8_FF>"]] = 100f;
            logits[map["<INVALID_UTF8_OVERLONG>"]] = 100f;
            // Prefer completing nicely
            logits[map["{"]] = 6f;
            logits[map["\""]] = 5.5f;
            logits[map["glacier"]] = 5f;
            logits[map["4"]] = 5f;
            logits[map["2"]] = 4.9f;
            logits[map["strict"]] = 5f;
            logits[map["true"]] = 5f;
            logits[map["}"]] = 5.5f;
            logits[eosId] = 6f;
            return logits;
        });

        _output.WriteLine($"Generated JSON: {output}");
        using var doc = JsonDocument.Parse(output);
        Assert.Equal(JsonValueKind.Object, doc.RootElement.ValueKind);
        Assert.True(doc.RootElement.TryGetProperty("name", out var nameEl));
        string name = nameEl.GetString()!;
        Assert.InRange(name.Length, 2, 10);
        Assert.True(doc.RootElement.TryGetProperty("count", out var countEl));
        int count = countEl.GetInt32();
        Assert.InRange(count, 1, 100);
        Assert.True(doc.RootElement.TryGetProperty("mode", out var modeEl));
        Assert.Contains(modeEl.GetString(), new[] { "fast", "strict" });
    }

    [Fact]
    public void Phase0_JsonString_MasksRawControlBytesAndInvalidUtf8_AllowsValidEscapesAndUtf8()
    {
        var (vocab, map, _, _, _) = BuildRichBpeTestVocab();
        const string schema = """{ "type": "string" }""";
        using var grammar = GrammarCompiler.Compile(
            vocab,
            schema,
            new GrammarCompileOptions { EnableThinkDormancyGate = false, PreferNativeLlguidance = false },
            new GrammarCache());

        // Advance past opening quote '"'
        Assert.True(grammar.TryAdvance(grammar.InitialState, map["\""], out var inStr));

        // Raw control bytes & invalid UTF-8 MUST be masked out inside JSON strings
        Assert.False(grammar.IsTokenAllowed(inStr, map["<RAW_NL>"]));
        Assert.False(grammar.IsTokenAllowed(inStr, map["<RAW_TAB>"]));
        Assert.False(grammar.IsTokenAllowed(inStr, map["<RAW_NUL>"]));
        Assert.False(grammar.IsTokenAllowed(inStr, map["<RAW_STR_WITH_NL>"]));
        Assert.False(grammar.IsTokenAllowed(inStr, map["<INVALID_UTF8_FF>"]));
        Assert.False(grammar.IsTokenAllowed(inStr, map["<INVALID_UTF8_OVERLONG>"]));
        Assert.False(grammar.IsTokenAllowed(inStr, map["<INVALID_UTF8_LONE_CONT>"]));

        // Escaped \n, printable ASCII, and valid multi-byte UTF-8 MUST be allowed
        Assert.True(grammar.IsTokenAllowed(inStr, map["\\n"]));
        Assert.True(grammar.IsTokenAllowed(inStr, map["é"]));
        Assert.True(grammar.IsTokenAllowed(inStr, map["glacier"]));
        Assert.True(grammar.IsTokenAllowed(inStr, map["\""]));
    }

    [Theory]
    [InlineData("""{ "type": "object", "patternProperties": { "^x-": { "type": "string" } } }""")]
    [InlineData("""{ "$ref": "#/$defs/node" }""")]
    [InlineData("""{ "not": { "type": "null" } }""")]
    [InlineData("""{ "type": "array", "uniqueItems": true, "items": { "type": "string" } }""")]
    [InlineData("""{ "type": "integer", "multipleOf": 5 }""")]
    public void Phase0_UnsupportedSchemaKeywords_FailFastWithHttp400UnsupportedKeyword(string badSchema)
    {
        var (vocab, _, _, _, _) = BuildRichBpeTestVocab();
        var ex = Assert.Throws<GrammarCompilationException>(() =>
            GrammarCompiler.Compile(vocab, badSchema, new GrammarCompileOptions { PreferNativeLlguidance = false }, new GrammarCache()));

        Assert.Equal(GrammarCompileErrorCode.UnsupportedKeyword, ex.ErrorCode);
        Assert.Equal(400, ex.HttpStatusCode);
        Assert.Equal("invalid_request_error", ex.ApiErrorType);
    }

    [Fact]
    public void Phase0_AdversarialDeepRecursion_EnforcesDepthCap16Within250ms()
    {
        var (vocab, _, _, _, _) = BuildRichBpeTestVocab();

        // Build depth-20 nested object schema (> cap 16)
        var sb = new StringBuilder();
        for (int i = 0; i < 20; i++)
            sb.Append("""{"type":"object","required":["a"],"properties":{"a":""");
        sb.Append("""{"type":"integer"}""");
        for (int i = 0; i < 20; i++)
            sb.Append("}}");

        var sw = Stopwatch.StartNew();
        var ex = Assert.Throws<GrammarCompilationException>(() =>
            GrammarCompiler.Compile(
                vocab,
                sb.ToString(),
                new GrammarCompileOptions { MaxRecursionDepth = 16, CompileTimeoutMs = 250, PreferNativeLlguidance = false },
                new GrammarCache()));
        sw.Stop();

        Assert.Equal(GrammarCompileErrorCode.RecursionDepthExceeded, ex.ErrorCode);
        Assert.True(sw.ElapsedMilliseconds <= 250, $"Recursion rejection took {sw.ElapsedMilliseconds} ms (> 250 ms).");
    }

    [Fact]
    public void Phase0_LruCache_DefaultCapacity64_TracksHitsMissesAndEviction()
    {
        var (vocab, _, _, _, _) = BuildRichBpeTestVocab();
        var cache = new GrammarCache();
        Assert.Equal(64, cache.Capacity);

        var opts = new GrammarCompileOptions { EnableThinkDormancyGate = false, PreferNativeLlguidance = false };
        string schema0 = """{"type":"object","required":["k0"],"properties":{"k0":{"type":"boolean"}}}""";

        using (var g1 = cache.GetOrCompile(vocab, schema0, opts))
        using (var g2 = cache.GetOrCompile(vocab, schema0, opts))
        {
            var stats = cache.GetStats();
            Assert.Equal(1, stats.Entries);
            Assert.Equal(1, stats.Hits);
            Assert.Equal(1, stats.Misses);
        }

        // Insert 64 more distinct schemas -> schema0 should be evicted (total entries capped at 64)
        for (int i = 1; i <= 64; i++)
        {
            string s = "{\"type\":\"object\",\"required\":[\"k" + i + "\"],\"properties\":{\"k" + i + "\":{\"type\":\"boolean\"}}}";
            using var g = cache.GetOrCompile(vocab, s, opts);
        }

        var finalStats = cache.GetStats();
        Assert.Equal(64, finalStats.Entries);
        Assert.Equal(65, finalStats.Misses);
    }

    [Theory]
    [InlineData(128256)]
    [InlineData(256000)]
    public void Phase0_NextMaskLatency_Meets50usMedianGateAcross128kAnd256kVocabs(int vocabSize)
    {
        // Construct realistic synthetic BPE vocab of size 128K / 256K
        var tokenBytes = new byte[vocabSize][];
        for (int b = 0x20; b <= 0x7E; b++) tokenBytes[b - 0x20] = [(byte)b];
        for (int i = 95; i < vocabSize - 1; i++)
        {
            // Realistic mix of alphanumeric words, leading-space tokens, and punctuation merges
            int mod = i & 7;
            tokenBytes[i] = mod switch
            {
                0 => Encoding.UTF8.GetBytes($" w{i}"),
                1 => Encoding.UTF8.GetBytes($"tok{i & 4095}"),
                2 => Encoding.UTF8.GetBytes($"_{i & 2047}"),
                3 => Encoding.UTF8.GetBytes($"\"{i & 1023}"),
                _ => Encoding.UTF8.GetBytes($"v{i & 65535}")
            };
        }
        int eosId = vocabSize - 1;
        tokenBytes[eosId] = Array.Empty<byte>();

        var vocab = GrammarVocabulary.FromByteTable($"bench-vocab-{vocabSize}", tokenBytes, [eosId]);
        const string schema = """
            {
              "type": "object",
              "required": ["ok", "score"],
              "additionalProperties": false,
              "properties": {
                "ok": { "type": "boolean" },
                "score": { "type": "integer", "minimum": 0, "maximum": 100 }
              }
            }
            """;

        var cache = new GrammarCache();
        using var grammar = cache.GetOrCompile(
            vocab,
            schema,
            new GrammarCompileOptions { EnableThinkDormancyGate = false, PreferNativeLlguidance = false });

        var mask = new uint[grammar.MaskWordCount];
        Assert.Equal((vocabSize + 31) / 32, grammar.MaskWordCount);

        // Warmup
        for (int i = 0; i < 20; i++)
            grammar.FillNextTokenMask(grammar.InitialState, mask);

        const int iters = 200;
        var samplesUs = new double[iters];
        double ticksToUs = 1_000_000.0 / Stopwatch.Frequency;
        for (int i = 0; i < iters; i++)
        {
            long t0 = Stopwatch.GetTimestamp();
            grammar.FillNextTokenMask(grammar.InitialState, mask);
            long t1 = Stopwatch.GetTimestamp();
            samplesUs[i] = (t1 - t0) * ticksToUs;
        }

        Array.Sort(samplesUs);
        double medianUs = samplesUs[iters / 2];
        double p95Us = samplesUs[(int)(iters * 0.95)];
        _output.WriteLine($"Vocab={vocabSize}: FillNextTokenMask median={medianUs:F2} us, p95={p95Us:F2} us, words={mask.Length} ({mask.Length * 4} B)");
        Assert.True(medianUs <= 50.0, $"Median FillNextTokenMask latency {medianUs:F2} us exceeded 50 us gate for vocab={vocabSize}.");
    }

    [Fact]
    public void Phase1_SamplerAppliesBitmaskBeforeTopKTopP_ZeroNaNsAndZeroIllegalMass()
    {
        const int vocab = 256;
        var logits = new float[vocab];
        for (int i = 0; i < vocab; i++) logits[i] = 10.0f - i * 0.05f;
        // Put huge logits on disallowed tokens 0..10
        for (int i = 0; i <= 10; i++) logits[i] = 50.0f;

        // Only allow tokens 200 and 205 (which would be dropped by TopK=4 if bitmask were applied AFTER TopK!)
        var mask = new uint[(vocab + 31) / 32];
        mask[200 >> 5] |= 1u << (200 & 31);
        mask[205 >> 5] |= 1u << (205 & 31);

        var stochOpts = new SamplingOptions { Temperature = 0.8f, TopK = 4, TopP = 0.85f, RepetitionPenalty = 1.0f };
        var probs = new float[vocab];
        Sampler.ComputeFilteredDistribution(logits, stochOpts, ReadOnlySpan<int>.Empty, probs, mask);

        float sum = 0f;
        for (int i = 0; i < vocab; i++)
        {
            Assert.False(float.IsNaN(probs[i]));
            if (i != 200 && i != 205) Assert.Equal(0f, probs[i]);
            sum += probs[i];
        }
        Assert.InRange(sum, 0.9999f, 1.0001f);
        Assert.True(probs[200] > 0f && probs[205] > 0f);

        var sampler = new Sampler(7);
        for (int trial = 0; trial < 32; trial++)
        {
            int tok = sampler.Sample((float[])logits.Clone(), stochOpts, ReadOnlySpan<int>.Empty, mask);
            Assert.True(tok == 200 || tok == 205, $"Sampled disallowed token {tok}.");
        }

        // Greedy check (temperature = 0)
        int greedyTok = sampler.Sample((float[])logits.Clone(), SamplingOptions.Greedy, ReadOnlySpan<int>.Empty, mask);
        Assert.Equal(200, greedyTok);
    }

    [Fact]
    public void Phase1_ThinkDormancyGate_StaysDormantInsideThinkAndArmsOnExactNextTokenAfterClose()
    {
        var (vocab, map, eosId, thinkStart, thinkEnd) = BuildRichBpeTestVocab();
        const string schema = """{"type":"object","required":["ok"],"additionalProperties":false,"properties":{"ok":{"type":"boolean"}}}""";

        using var grammar = GrammarCompiler.Compile(
            vocab,
            schema,
            new GrammarCompileOptions
            {
                EnableThinkDormancyGate = true,
                PromptStartsInThink = false,
                ThinkStartTokenId = thinkStart,
                ThinkEndTokenId = thinkEnd,
                PreferNativeLlguidance = false
            },
            new GrammarCache());

        // Start: ReadyForThinkOrArmed allows '<think>' AND '{'
        var s0 = grammar.InitialState;
        Assert.False(grammar.IsDormant(s0));
        Assert.True(grammar.IsTokenAllowed(s0, thinkStart));
        Assert.True(grammar.IsTokenAllowed(s0, map["{"]));
        Assert.False(grammar.IsTokenAllowed(s0, map["reasoning step "]));

        // Emit '<think>' -> enters DormantInThink (all tokens allowed for free-form reasoning!)
        Assert.True(grammar.TryAdvance(s0, thinkStart, out var sThink));
        Assert.True(grammar.IsDormant(sThink));
        Assert.True(grammar.IsTokenAllowed(sThink, map["reasoning step "]));
        Assert.True(grammar.IsTokenAllowed(sThink, map["«"]));
        Assert.True(grammar.IsTokenAllowed(sThink, thinkEnd));

        Assert.True(grammar.TryAdvance(sThink, map["reasoning step "], out var sThink2));
        Assert.True(grammar.IsDormant(sThink2));

        // Emit '</think>' -> IMMEDIATELY ARMED on the exact next token!
        Assert.True(grammar.TryAdvance(sThink2, thinkEnd, out var sArmed));
        Assert.False(grammar.IsDormant(sArmed));
        Assert.True(grammar.IsTokenAllowed(sArmed, map["{"]));
        Assert.False(grammar.IsTokenAllowed(sArmed, map["reasoning step "]));
        Assert.False(grammar.IsTokenAllowed(sArmed, map["«"]));
        Assert.False(grammar.IsTokenAllowed(sArmed, eosId));
    }

    [Fact]
    public void Phase1_GpuBitmaskKernels_PresentAcrossMetalD3D12CudaAndVulkan()
    {
        // 1. Apple Metal 4 MSL source contains apply_grammar_bitmask_f32
        Assert.Contains("kernel void apply_grammar_bitmask_f32", MetalInferenceKernels.MslSource, StringComparison.Ordinal);

        // 2. Direct3D 12 HLSL shader compiles cleanly on Windows via Vortice.D3DCompiler
        Assert.Contains("mask_words[tid >> 5]", D3D12Shaders.ApplyGrammarBitmask, StringComparison.Ordinal);
        if (OperatingSystem.IsWindows())
        {
            byte[] dxbc = Vortice.D3DCompiler.Compiler.Compile(
                D3D12Shaders.ApplyGrammarBitmask,
                "main",
                "ApplyGrammarBitmask.hlsl",
                "cs_5_0").ToArray();
            Assert.True(dxbc.Length > 64, "Compiled D3D12 ApplyGrammarBitmask shader bytecode was unexpectedly empty.");
        }

        // 3. Embedded CUDA fatbinary resource exists (and after build_kernels.bat includes apply_grammar_bitmask_f32_kernel)
        using var cubinStream = typeof(CudaDeviceSampler).Assembly.GetManifestResourceStream("Glacier.Inference.Gpu.Kernels.kernels.cubin");
        Assert.NotNull(cubinStream);
        Assert.True(cubinStream!.Length > 1024);

        // 4. Embedded Vulkan SPIR-V resource (glslc-compiled sample_grammar_bitmask.spv) exists with valid SPIR-V magic 0x07230203
        using var spvStream = typeof(CudaDeviceSampler).Assembly.GetManifestResourceStream("vkshader.sample_grammar_bitmask.spv");
        Assert.NotNull(spvStream);
        Assert.True(spvStream!.Length >= 1000, $"Expected >= 1000 bytes for vkshader.sample_grammar_bitmask.spv, got {spvStream.Length}.");
        var header = new byte[4];
        int read = spvStream.Read(header, 0, 4);
        Assert.Equal(4, read);
        uint magic = BitConverter.ToUInt32(header, 0);
        Assert.Equal(0x07230203u, magic);
    }

    [Fact]
    public async Task Phase2_CoWBranchingAndSpeculativeParity_ExactBitMatchWithSerialDecode()
    {
        var (vocab, map, eosId, thinkStart, thinkEnd) = BuildRichBpeTestVocab();
        const string schema = """
            {
              "type": "object",
              "required": ["name", "count"],
              "additionalProperties": false,
              "properties": {
                "name": { "type": "string", "minLength": 2, "maxLength": 8 },
                "count": { "type": "integer", "minimum": 1, "maximum": 99 }
              }
            }
            """;

        using var grammar = GrammarCompiler.Compile(
            vocab,
            schema,
            new GrammarCompileOptions
            {
                EnableThinkDormancyGate = true,
                ThinkStartTokenId = thinkStart,
                ThinkEndTokenId = thinkEnd,
                PreferNativeLlguidance = false
            },
            new GrammarCache());

        // 1. Verify CoW branching: 16 parallel branches from same parent handle never mutate parent or siblings
        var root = grammar.InitialState;
        Assert.True(grammar.TryAdvance(root, map["{"], out var afterBrace));
        var branches = new GrammarStateHandle[16];
        for (int b = 0; b < 16; b++)
        {
            Assert.True(grammar.TryAdvance(afterBrace, map["\""], out branches[b]));
            Assert.Equal(branches[0], branches[b]); // Interned identical CoW handles
        }
        // Parent still accepts '"' and rejects 'n' (hasn't consumed quote)
        Assert.True(grammar.IsTokenAllowed(afterBrace, map["\""]));
        Assert.False(grammar.IsTokenAllowed(afterBrace, map["name"]));

        // 2. End-to-end exact bit-parity test between SpeculativeEngine (MaxDraftTokens = 4, DFlashDraftProvider + mismatches/rollbacks)
        //    and non-speculative serial decode (MaxDraftTokens = 0) using a deterministic mock ISpeculativeTarget!
        var mockTokenizer = CreateSyntheticBpeTokenizer(vocab, map, eosId, thinkStart, thinkEnd);
        int[] targetScript =
        [
            thinkStart,
            map["reasoning step "],
            thinkEnd,
            map["{"],
            map["\""],
            map["name"],
            map["\": "],
            map["\""],
            map["glacier"],
            map["\""],
            map[", "],
            map["\""],
            map["count"],
            map["\": "],
            map["4"],
            map["2"],
            map["}"],
            eosId
        ];

        using var serialTarget = new DeterministicGrammarMockTarget(mockTokenizer, targetScript, injectNoiseTokenId: map["<RAW_NUL>"]);
        using var specTarget = new DeterministicGrammarMockTarget(mockTokenizer, targetScript, injectNoiseTokenId: map["<RAW_NUL>"]);

        // Serial (MaxDraftTokens = 0)
        using var serialEngine = new SpeculativeEngine(serialTarget, new PromptLookupDraftProvider(), seed: 123);
        var serialRes = await serialEngine.GenerateAsync(
            "generate json",
            new SpeculativeOptions
            {
                MaxDraftTokens = 0,
                MaxTokens = 48,
                Sampling = SamplingOptions.Greedy,
                Grammar = grammar
            },
            formatChat: false);

        // Speculative with adversarial drafter (proposes some matching and some mismatching legal tokens to exercise O(1) rollback!)
        using var drafter = new ScriptedBranchingDraftProvider(targetScript, mismatchToken: map[" "]);
        using var specEngine = new SpeculativeEngine(specTarget, drafter, seed: 123);
        var specRes = await specEngine.GenerateAsync(
            "generate json",
            new SpeculativeOptions
            {
                MaxDraftTokens = 4,
                MaxTokens = 48,
                Sampling = SamplingOptions.Greedy,
                Grammar = grammar
            },
            formatChat: false);

        _output.WriteLine($"Serial output:      {serialRes.Text}");
        _output.WriteLine($"Speculative output: {specRes.Text}");
        Assert.Equal(serialRes.Text, specRes.Text);
        Assert.True(specRes.SpeculativeMetrics.SpeculativeSteps > 0);
        Assert.True(specRes.SpeculativeMetrics.DraftTokensProposed > 0);

        // Extract JSON after </think> and validate strictly!
        int endThinkPos = specRes.Text.IndexOf("</think>", StringComparison.Ordinal);
        Assert.True(endThinkPos >= 0);
        string jsonPart = specRes.Text[(endThinkPos + "</think>".Length)..];
        using var parsed = JsonDocument.Parse(jsonPart);
        Assert.Equal("glacier", parsed.RootElement.GetProperty("name").GetString());
        Assert.Equal(42, parsed.RootElement.GetProperty("count").GetInt32());
    }

    [Fact]
    public void Phase3_FlashCuaRilCfg_AndToolCallEnvelopes_AcceptValidAndRejectMalformed()
    {
        var (vocab, map, eosId, _, _) = BuildRichBpeTestVocab();

        // 1. FlashCUA RIL CFG: «click!511,413»
        using var rilGrammar = GrammarCompiler.Compile(
            vocab,
            GrammarPresets.FlashCuaRilCfg,
            new GrammarCompileOptions
            {
                Kind = GrammarKind.Cfg,
                EnableThinkDormancyGate = false,
                PreferNativeLlguidance = false
            },
            new GrammarCache());

        string[] validRilTokens = ["«click!", "5", "1", "1", ",", "4", "1", "3", "»"];
        var state = rilGrammar.InitialState;
        Assert.False(rilGrammar.IsTokenAllowed(state, map["{"]));
        Assert.True(rilGrammar.IsTokenAllowed(state, map["«click!"]));

        foreach (string piece in validRilTokens)
        {
            Assert.True(rilGrammar.TryAdvance(state, map[piece], out var next), $"Failed to advance RIL on '{piece}'.");
            state = next;
        }
        Assert.True(rilGrammar.IsAccepting(state));
        Assert.True(rilGrammar.IsTokenAllowed(state, eosId));

        // 2. OpenAI Tool-Call Envelope with forced tool_choice
        const string toolContract = """
            {
              "envelope": "qwen_xml",
              "tool_choice": { "type": "function", "function": { "name": "get_weather" } },
              "tools": [
                {
                  "type": "function",
                  "function": {
                    "name": "get_weather",
                    "strict": true,
                    "parameters": {
                      "type": "object",
                      "required": ["city"],
                      "additionalProperties": false,
                      "properties": { "city": { "type": "string", "minLength": 2 } }
                    }
                  }
                }
              ]
            }
            """;

        using var toolGrammar = GrammarCompiler.Compile(
            vocab,
            toolContract,
            new GrammarCompileOptions
            {
                Kind = GrammarKind.ToolCall,
                Strict = true,
                EnableThinkDormancyGate = false,
                PreferNativeLlguidance = false
            },
            new GrammarCache());

        string[] validToolTokens =
        [
            "<tool_call>", "{", "\"", "name", "\": ", "\"", "get_weather", "\"", ", ",
            "\"", "arguments", "\": ", "{", "\"", "city", "\": ", "\"", "London", "\"", "}", "}", "</tool_call>"
        ];
        var tState = toolGrammar.InitialState;
        foreach (string piece in validToolTokens)
        {
            Assert.True(toolGrammar.TryAdvance(tState, map[piece], out var next), $"Failed to advance ToolCall on '{piece}'.");
            tState = next;
        }
        Assert.True(toolGrammar.IsAccepting(tState));
        Assert.True(toolGrammar.IsTokenAllowed(tState, eosId));
    }

    [Fact]
    public unsafe void Phase0_LlGuidanceNativeGrammar_StructLayoutAndErrorMapping_MatchStrixApiExact()
    {
        // Exact 1:1 parity with strix_grammar_options_t (10 int32/uint32 + 6 pointers = 88 bytes on 64-bit)
        int expectedSize = 10 * sizeof(int) + 6 * IntPtr.Size;
        Assert.Equal(expectedSize, sizeof(LlGuidanceNativeGrammar.NativeGrammarOptions));
        Assert.Equal(ulong.MaxValue, LlGuidanceNativeGrammar.InvalidNativeState);

        Assert.Equal(0, LlGuidanceNativeGrammar.MapGrammarKindToStrix(GrammarKind.JsonSchema));
        Assert.Equal(1, LlGuidanceNativeGrammar.MapGrammarKindToStrix(GrammarKind.ToolCall));
        Assert.Equal(2, LlGuidanceNativeGrammar.MapGrammarKindToStrix(GrammarKind.Regex));
        Assert.Equal(3, LlGuidanceNativeGrammar.MapGrammarKindToStrix(GrammarKind.Cfg));

        Assert.Equal(GrammarCompileErrorCode.SyntaxError, LlGuidanceNativeGrammar.MapStrixErrorCode(-2));
        Assert.Equal(GrammarCompileErrorCode.UnsupportedKeyword, LlGuidanceNativeGrammar.MapStrixErrorCode(-3));
        Assert.Equal(GrammarCompileErrorCode.RecursionDepthExceeded, LlGuidanceNativeGrammar.MapStrixErrorCode(-4));
        Assert.Equal(GrammarCompileErrorCode.CompileTimeoutExceeded, LlGuidanceNativeGrammar.MapStrixErrorCode(-5));
    }

    private static BpeTokenizer CreateSyntheticBpeTokenizer(
        GrammarVocabulary vocab,
        Dictionary<string, int> map,
        int eosId,
        int thinkStartId,
        int thinkEndId)
    {
        // Build a minimal in-memory GGUF metadata dictionary via reflection-free test GGUF file helper
        string tmpPath = System.IO.Path.Combine(System.IO.Path.GetTempPath(), $"p25_tok_{Guid.NewGuid():N}.gguf");
        try
        {
            WriteMinimalTokenizerGguf(tmpPath, vocab, eosId);
            using var gguf = GgufFile.Open(tmpPath);
            return new BpeTokenizer(gguf);
        }
        finally
        {
            try { System.IO.File.Delete(tmpPath); } catch { }
        }
    }

    private static void WriteMinimalTokenizerGguf(string path, GrammarVocabulary vocab, int eosId)
    {
        using var fs = System.IO.File.Create(path);
        using var bw = new System.IO.BinaryWriter(fs, Encoding.UTF8, leaveOpen: false);

        void WriteStr(string s)
        {
            byte[] b = Encoding.UTF8.GetBytes(s);
            bw.Write((ulong)b.Length);
            bw.Write(b);
        }

        // GGUF v3 header: magic, version=3, tensor_count=0, metadata_kv_count=4
        bw.Write(0x46554747u); // "GGUF"
        bw.Write(3u);
        bw.Write(0UL);
        bw.Write(4UL);

        // 1. general.architecture = "qwen2"
        WriteStr("general.architecture");
        bw.Write(8u); // GGUF_TYPE_STRING
        WriteStr("qwen2");

        // 2. tokenizer.ggml.model = "gpt2"
        WriteStr("tokenizer.ggml.model");
        bw.Write(8u);
        WriteStr("gpt2");

        // 3. tokenizer.ggml.eos_token_id
        WriteStr("tokenizer.ggml.eos_token_id");
        bw.Write(4u); // GGUF_TYPE_UINT32
        bw.Write((uint)eosId);

        // 4. tokenizer.ggml.tokens (GPT-2 byte-encoded strings so BpeTokenizer.GetTokenBytes recovers exact bytes!)
        var byteToChar = BuildGpt2ByteToChar();
        WriteStr("tokenizer.ggml.tokens");
        bw.Write(9u); // GGUF_TYPE_ARRAY
        bw.Write(8u); // element type STRING
        bw.Write((ulong)vocab.VocabSize);
        for (int i = 0; i < vocab.VocabSize; i++)
        {
            if (i == eosId)
            {
                WriteStr("<|im_end|>");
                continue;
            }
            byte[] raw = vocab.TokenBytes[i];
            if (i == vocab.ThinkStartTokenId) { WriteStr("<think>"); continue; }
            if (i == vocab.ThinkEndTokenId) { WriteStr("</think>"); continue; }
            var chars = new char[raw.Length];
            for (int k = 0; k < raw.Length; k++) chars[k] = byteToChar[raw[k]];
            WriteStr(new string(chars));
        }
    }

    private static char[] BuildGpt2ByteToChar()
    {
        var bs = new List<int>();
        for (int i = '!'; i <= '~'; i++) bs.Add(i);
        for (int i = '¡'; i <= '¬'; i++) bs.Add(i);
        for (int i = '®'; i <= 'ÿ'; i++) bs.Add(i);
        var cs = new List<int>(bs);
        int n = 0;
        for (int b = 0; b < 256; b++)
        {
            if (!bs.Contains(b)) { bs.Add(b); cs.Add(256 + n); n++; }
        }
        var lut = new char[256];
        for (int i = 0; i < 256; i++) lut[bs[i]] = (char)cs[i];
        return lut;
    }

    private sealed class DeterministicGrammarMockTarget : ISpeculativeTarget
    {
        private readonly int[] _script;
        private readonly int _noiseToken;
        private int _promptLen;
        private int _cursor;
        private readonly float[] _currentLogits;

        public int MaxSeqLen => 256;
        public BpeTokenizer Tokenizer { get; }
        public int VocabSize => Tokenizer.VocabSize;
        public bool SupportsLogitVerification => true;

        public DeterministicGrammarMockTarget(BpeTokenizer tokenizer, int[] script, int injectNoiseTokenId)
        {
            Tokenizer = tokenizer;
            _script = script;
            _noiseToken = injectNoiseTokenId;
            _currentLogits = new float[tokenizer.VocabSize];
        }

        public void ResetKvCache() => _cursor = 0;

        public void Prefill(ReadOnlySpan<int> promptTokens)
        {
            _promptLen = promptTokens.Length;
            _cursor = 0;
            FillLogitsForStep(0, _currentLogits);
        }

        public void ForwardToken(int token, int pos, bool computeLogits)
        {
            int genStep = Math.Max(0, pos - _promptLen + 1);
            _cursor = genStep;
            if (computeLogits)
                FillLogitsForStep(genStep, _currentLogits);
        }

        public void CopyCurrentLogits(Span<float> destination) => _currentLogits.CopyTo(destination);

        public int SampleNextToken(SamplingOptions options, ReadOnlySpan<int> recentTokens = default)
        {
            var copy = (float[])_currentLogits.Clone();
            return new Sampler(0).Sample(copy, options, recentTokens);
        }

        public void VerifyBatch(ReadOnlySpan<int> tokens, int startPos, Span<int> predictedTokens)
        {
            for (int i = 0; i < tokens.Length; i++)
            {
                ForwardToken(tokens[i], startPos + i, computeLogits: true);
                predictedTokens[i] = SampleNextToken(SamplingOptions.Greedy);
            }
        }

        private void FillLogitsForStep(int step, Span<float> dst)
        {
            dst.Fill(-5.0f);
            // Put massive logit on illegal noise token when past </think> to prove bitmask filters it out!
            if (step >= 3 && (uint)_noiseToken < (uint)dst.Length)
                dst[_noiseToken] = 50.0f;

            int desired = step < _script.Length ? _script[step] : Tokenizer.EosTokenId;
            if ((uint)desired < (uint)dst.Length)
                dst[desired] = 10.0f;
        }

        public void Dispose() { }
    }

    private sealed class ScriptedBranchingDraftProvider : IDraftProvider
    {
        private readonly int[] _script;
        private readonly int _mismatchToken;
        private int _round;

        public ScriptedBranchingDraftProvider(int[] script, int mismatchToken)
        {
            _script = script;
            _mismatchToken = mismatchToken;
        }

        public void Reset() => _round = 0;

        public int Draft(ReadOnlySpan<int> tokens, int maxDraftTokens, Span<int> draftTokens) => 0;

        public int DraftWithGrammar(
            ReadOnlySpan<int> tokens,
            int maxDraftTokens,
            IGrammarConstraint grammar,
            GrammarStateHandle rootState,
            Span<int> draftTokens,
            Span<GrammarStateHandle> draftStates)
        {
            _round++;
            // Find how many script tokens already matched tail
            int emitted = 0;
            GrammarStateHandle cur = rootState;
            int startIdx = FindNextScriptIndex(tokens);

            for (int i = 0; i < maxDraftTokens && startIdx + i < _script.Length; i++)
            {
                // Deliberately inject a legal-but-mismatching whitespace draft on round 2 slot 1 to exercise O(1) rollback!
                int cand = (_round == 2 && i == 1 && grammar.IsTokenAllowed(cur, _mismatchToken))
                    ? _mismatchToken
                    : _script[startIdx + i];

                if (!grammar.TryAdvance(cur, cand, out GrammarStateHandle next))
                    break;

                draftTokens[emitted] = cand;
                draftStates[emitted] = next;
                cur = next;
                emitted++;
            }
            return emitted;
        }

        private int FindNextScriptIndex(ReadOnlySpan<int> tokens)
        {
            if (tokens.IsEmpty) return 0;
            int last = tokens[^1];
            for (int i = _script.Length - 1; i >= 0; i--)
            {
                if (_script[i] == last) return i + 1;
            }
            return 0;
        }

        public void Dispose() { }
    }
}
