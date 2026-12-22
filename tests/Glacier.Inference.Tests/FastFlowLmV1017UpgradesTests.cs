namespace Glacier.Inference.Tests;

using System;
using System.Collections.Generic;
using System.Net;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Engine;
using Glacier.Inference.Hardware;
using Glacier.Inference.Scheduling;
using Glacier.Inference.Tokenizer;
using Xunit;

public sealed class FastFlowLmV1017UpgradesTests
{
    private sealed class StubHttpHandler(Func<HttpRequestMessage, byte[]?, HttpResponseMessage> responder) : HttpMessageHandler
    {
        public List<(Uri? Uri, string? BodyText)> Requests { get; } = [];

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            byte[]? raw = request.Content != null
                ? await request.Content.ReadAsByteArrayAsync(cancellationToken).ConfigureAwait(false)
                : null;
            string? text = raw != null ? Encoding.UTF8.GetString(raw) : null;
            Requests.Add((request.RequestUri, text));
            return responder(request, raw);
        }
    }

    private static BpeTokenizer CreateMinimalTokenizer()
    {
        var vocab = new List<string> { "<unk>", "<s>", "</s>", "h", "e", "l", "o", "he", "ll", "hel", "hell", "hello" };
        var merges = new[] { "h e", "he l", "hel l", "hell o" };
        return new BpeTokenizer(vocab, merges, isSentencePiece: false, eosTokenId: 2, bosTokenId: 1);
    }

    [Fact]
    public void NpuModelCatalog_ClassifiesFastFlowLmV1017ModelFamiliesAndOsGuards()
    {
        var gemma4 = NpuModelCatalog.ClassifyModel("gemma4-it:26b-a4b");
        Assert.True(gemma4.Capabilities.HasFlag(NpuModelCapabilities.Chat | NpuModelCapabilities.Completion | NpuModelCapabilities.Vision));
        Assert.True(gemma4.SupportsNpuOnCurrentOs);

        var embedGemma2 = NpuModelCatalog.ClassifyModel("embed-gemma2:740m");
        Assert.True(embedGemma2.Capabilities.HasFlag(NpuModelCapabilities.Embedding | NpuModelCapabilities.Vision));
        Assert.False(embedGemma2.Capabilities.HasFlag(NpuModelCapabilities.Chat));

        var reranker = NpuModelCatalog.ClassifyModel("qwen3-reranker:8b");
        Assert.Equal(NpuModelCapabilities.Rerank, reranker.Capabilities);

        var parakeetWin = NpuModelCatalog.ClassifyModel("parakeet-tdt-v3:0.6b", isLinuxOverride: false);
        Assert.Equal(NpuModelCapabilities.Asr, parakeetWin.Capabilities);
        Assert.False(parakeetWin.SupportsNpuOnCurrentOs);
        Assert.Contains("Linux XRT", parakeetWin.PlatformNotes!, StringComparison.Ordinal);

        var parakeetLinux = NpuModelCatalog.ClassifyModel("parakeet-tdt-v2:0.6b", isLinuxOverride: true);
        Assert.Equal(NpuModelCapabilities.Asr, parakeetLinux.Capabilities);
        Assert.True(parakeetLinux.SupportsNpuOnCurrentOs);

        var bonsai = NpuModelCatalog.ClassifyModel("bonsai:8b");
        Assert.True(bonsai.Capabilities.HasFlag(NpuModelCapabilities.Q1_0Binary | NpuModelCapabilities.Chat));

        var dflash = NpuModelCatalog.ClassifyModel("muse-glimmer1.5-dflash2:30b");
        Assert.True(dflash.Capabilities.HasFlag(NpuModelCapabilities.DFlashSpeculative | NpuModelCapabilities.Vision));

        var hipEp = NpuModelCatalog.ClassifyModel("qwen3.5-oga-hipep:9b");
        Assert.True(hipEp.Capabilities.HasFlag(NpuModelCapabilities.OgaHipEpGpu));
        Assert.False(hipEp.SupportsNpuOnCurrentOs);

        var endpoint = new NpuSidecarEndpoint(
            "http://127.0.0.1:52625",
            NpuSidecarRuntime.FastFlowLM,
            ["gemma4-it:26b-a4b", "embed-gemma2:740m", "qwen3-reranker:8b", "parakeet-tdt-v3:0.6b"],
            1.2);
        Assert.Equal("embed-gemma2:740m", endpoint.FindModelWithCapability(NpuModelCapabilities.Embedding));
        Assert.Equal("qwen3-reranker:8b", endpoint.FindModelWithCapability(NpuModelCapabilities.Rerank));
        Assert.Null(endpoint.FindModelWithCapability(NpuModelCapabilities.Asr, requireNpuOnCurrentOs: true, isLinuxOverride: false));
        Assert.Equal("parakeet-tdt-v3:0.6b", endpoint.FindModelWithCapability(NpuModelCapabilities.Asr, requireNpuOnCurrentOs: true, isLinuxOverride: true));
        Assert.Equal(4, endpoint.GetClassifiedModels().Count);

        Assert.True(NpuModelCatalog.IsAtLeastVersion("1.0.17", 1, 0, 17));
        Assert.True(NpuModelCatalog.IsAtLeastVersion("v1.0.18-rc1", 1, 0, 17));
        Assert.True(NpuModelCatalog.IsAtLeastVersion("2.0.0", 1, 0, 17));
        Assert.False(NpuModelCatalog.IsAtLeastVersion("1.0.16", 1, 0, 17));
        Assert.False(NpuModelCatalog.IsAtLeastVersion("invalid", 1, 0, 17));
    }

    [Fact]
    public async Task NpuSidecarClient_EmbedAsync_SendsMatryoshkaDimensionsAndOrdersVectorsByIndex()
    {
        const string respJson = """
            {
              "model": "embed-gemma2:740m",
              "data": [
                { "index": 1, "embedding": [0.3, 0.4] },
                { "index": 0, "embedding": [0.1, 0.2] }
              ],
              "usage": { "prompt_tokens": 9, "total_tokens": 9 }
            }
            """;

        using var handler = new StubHttpHandler((req, raw) =>
        {
            Assert.Equal("/v1/embeddings", req.RequestUri?.AbsolutePath);
            using var doc = JsonDocument.Parse(Encoding.UTF8.GetString(raw!));
            Assert.Equal("embed-gemma2:740m", doc.RootElement.GetProperty("model").GetString());
            Assert.Equal(256, doc.RootElement.GetProperty("dimensions").GetInt32());
            Assert.Equal(2, doc.RootElement.GetProperty("input").GetArrayLength());
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(respJson, Encoding.UTF8, "application/json")
            };
        });

        using var http = new HttpClient(handler);
        using var client = new NpuSidecarClient("http://127.0.0.1:52625", NpuSidecarRuntime.FastFlowLM, http);

        NpuEmbeddingResult res = await client.EmbedAsync("embed-gemma2:740m", ["alpha", "beta"], dimensions: 256);
        Assert.Equal("embed-gemma2:740m", res.Model);
        Assert.Equal(2, res.Embeddings.Count);
        Assert.Equal([0.1f, 0.2f], res.Embeddings[0]);
        Assert.Equal([0.3f, 0.4f], res.Embeddings[1]);
        Assert.Equal(9, res.PromptTokens);
    }

    [Fact]
    public async Task NpuSidecarClient_RerankAsync_PostsV1RerankAndSortsByDescendingScore()
    {
        const string respJson = """
            {
              "model": "qwen3-reranker:8b",
              "object": "list",
              "results": [
                { "index": 0, "relevance_score": 0.12, "document": { "text": "irrelevant" } },
                { "index": 1, "relevance_score": 0.94, "document": { "text": "AMD XDNA 2 NPU" } }
              ],
              "usage": { "prompt_tokens": 42, "total_tokens": 42 }
            }
            """;

        using var handler = new StubHttpHandler((req, raw) =>
        {
            Assert.Equal("/v1/rerank", req.RequestUri?.AbsolutePath);
            using var doc = JsonDocument.Parse(Encoding.UTF8.GetString(raw!));
            Assert.Equal("qwen3-reranker:8b", doc.RootElement.GetProperty("model").GetString());
            Assert.Equal("What is XDNA 2?", doc.RootElement.GetProperty("query").GetString());
            Assert.Equal(2, doc.RootElement.GetProperty("top_n").GetInt32());
            Assert.True(doc.RootElement.GetProperty("return_documents").GetBoolean());
            Assert.Equal("Rank technical relevance", doc.RootElement.GetProperty("instruction").GetString());
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(respJson, Encoding.UTF8, "application/json")
            };
        });

        using var http = new HttpClient(handler);
        using var client = new NpuSidecarClient("http://127.0.0.1:52625", NpuSidecarRuntime.FastFlowLM, http);

        NpuRerankResult res = await client.RerankAsync(
            "qwen3-reranker:8b",
            "What is XDNA 2?",
            ["irrelevant", "AMD XDNA 2 NPU"],
            topN: 2,
            returnDocuments: true,
            instruction: "Rank technical relevance");

        Assert.Equal(2, res.Results.Count);
        Assert.Equal(1, res.Results[0].Index);
        Assert.Equal(0.94, res.Results[0].RelevanceScore, precision: 4);
        Assert.Equal("AMD XDNA 2 NPU", res.Results[0].DocumentText);
        Assert.Equal(0, res.Results[1].Index);
        Assert.Equal(42, res.PromptTokens);
    }

    [Fact]
    public async Task NpuSidecarClient_TranscribeAudioAsync_PostsMultipartAudioToV1Transcriptions()
    {
        const string respJson = """{"text":"FastFlowLM runs on XDNA 2.","language":"en","duration":2.5}""";

        using var handler = new StubHttpHandler((req, raw) =>
        {
            Assert.Equal("/v1/audio/transcriptions", req.RequestUri?.AbsolutePath);
            string multipartText = Encoding.UTF8.GetString(raw!);
            Assert.Contains("parakeet-tdt-v3:0.6b", multipartText, StringComparison.Ordinal);
            Assert.Contains("sample.wav", multipartText, StringComparison.Ordinal);
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(respJson, Encoding.UTF8, "application/json")
            };
        });

        using var http = new HttpClient(handler);
        using var client = new NpuSidecarClient("http://127.0.0.1:52625", NpuSidecarRuntime.FastFlowLM, http);

        byte[] wavHeader = Encoding.ASCII.GetBytes("RIFF\x24\x00\x00\x00WAVEfmt ");
        NpuTranscriptionResult res = await client.TranscribeAudioAsync(
            "parakeet-tdt-v3:0.6b",
            wavHeader,
            fileName: "sample.wav",
            language: "en");

        Assert.Equal("FastFlowLM runs on XDNA 2.", res.Text);
        Assert.Equal("en", res.Language);
        Assert.Equal(2.5, res.AudioDurationSeconds);
    }

    [Fact]
    public async Task NpuSidecarClient_ParsesPrefixCache_Version_Status_AndDeviceTelemetry()
    {
        const string devicesJson = """
            {
              "devices": [
                { "device": "npu", "name": "AMD XDNA 2", "utilization_percent": 72.5, "own_utilization_percent": 70.0, "memory_shared_bytes": 4294967296, "memory_dedicated_bytes": 0 },
                { "device": "gpu", "name": "Radeon 890M", "utilization_percent": 31.0, "own_utilization_percent": 12.0, "memory_shared_bytes": 2147483648, "memory_dedicated_bytes": 536870912 }
              ],
              "system_memory_available_bytes": 17179869184,
              "sampled_at": "2026-12-22T07:00:00Z",
              "server": { "accelerator_busy": true, "queued_requests": 1 }
            }
            """;
        const string statusJson = """{"npu_available":true,"active_requests":1,"message":"ready"}""";
        const string versionJson = """{"version":"1.0.17","runtime":"fastflowlm"}""";
        const string sseChat =
            "data: {\"choices\":[{\"delta\":{\"content\":\"OK\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":600,\"completion_tokens\":1,\"flm_prefix_cache\":{\"hit_tokens\":512,\"total_tokens\":600,\"end_snapshots\":2,\"hint\":\"reuse\"}}}\n\n" +
            "data: [DONE]\n\n";

        using var handler = new StubHttpHandler((req, raw) =>
        {
            return req.RequestUri?.AbsolutePath switch
            {
                "/v1/flm/devices" => new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent(devicesJson, Encoding.UTF8, "application/json") },
                "/api/npu/status" => new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent(statusJson, Encoding.UTF8, "application/json") },
                "/v1/version" => new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent(versionJson, Encoding.UTF8, "application/json") },
                "/v1/chat/completions" => ValidateSystemMessage(raw, sseChat),
                _ => new HttpResponseMessage(HttpStatusCode.NotFound)
            };
        });

        static HttpResponseMessage ValidateSystemMessage(byte[]? raw, string sse)
        {
            using var doc = JsonDocument.Parse(Encoding.UTF8.GetString(raw!));
            var msgs = doc.RootElement.GetProperty("messages");
            Assert.Equal(2, msgs.GetArrayLength());
            Assert.Equal("system", msgs[0].GetProperty("role").GetString());
            Assert.Equal("user", msgs[1].GetProperty("role").GetString());
            return new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent(sse, Encoding.UTF8, "text/event-stream") };
        }

        using var http = new HttpClient(handler);
        using var client = new NpuSidecarClient("http://127.0.0.1:52625", NpuSidecarRuntime.FastFlowLM, http);

        NpuDeviceTelemetrySnapshot? telemetry = await client.GetDeviceTelemetryAsync();
        Assert.NotNull(telemetry);
        Assert.Equal(72.5, telemetry.NpuUtilizationPercent, precision: 2);
        Assert.Equal(31.0, telemetry.GpuUtilizationPercent, precision: 2);
        Assert.Equal(17179869184L, telemetry.SystemMemoryAvailableBytes);
        Assert.True(telemetry.AcceleratorBusy);
        Assert.Equal(1, telemetry.QueuedRequests);

        NpuStatusInfo? status = await client.GetNpuStatusAsync();
        Assert.NotNull(status);
        Assert.True(status.NpuAvailable);
        Assert.Equal(1, status.ActiveRequests);

        NpuServerVersionInfo? ver = await client.GetServerVersionAsync();
        Assert.NotNull(ver);
        Assert.Equal("1.0.17", ver.Version);
        Assert.True(ver.SupportsV1017Capabilities);

        NpuSidecarResult chat = await client.GenerateChatAsync("gemma4-it:26b-a4b", "You are concise.", "Hi", maxTokens: 8);
        Assert.Equal("OK", chat.Text);
        Assert.NotNull(chat.PrefixCache);
        Assert.Equal(512, chat.PrefixCache.HitTokens);
        Assert.Equal(600, chat.PrefixCache.TotalTokens);
        Assert.Equal(2, chat.PrefixCache.EndSnapshots);
        Assert.Equal("reuse", chat.PrefixCache.Hint);
    }

    [Fact]
    public void BandwidthCoScheduler_AndNpuDraftProvider_GateOffloadUnderNpuContention()
    {
        var scheduler = new BandwidthCoScheduler();
        Assert.True(scheduler.ShouldOffloadToNpu());
        Assert.Equal(0.0, scheduler.GetNpuContentionFactor());

        // Omitted/zero system_memory_available_bytes must be treated as unreported (not 0 bytes RAM left)
        scheduler.RecordNpuSidecarTelemetry(new NpuDeviceTelemetrySnapshot(
            Devices: [new NpuDeviceMetric("npu", "XDNA 2", 25.0, 25.0, 2L * 1024 * 1024 * 1024, 0)],
            SystemMemoryAvailableBytes: 0,
            SampledAt: null,
            AcceleratorBusy: false,
            QueuedRequests: 0));
        Assert.True(scheduler.ShouldOffloadToNpu());
        Assert.True(scheduler.GetNpuContentionFactor() < 0.5);

        // Healthy load -> allow offload
        scheduler.RecordNpuSidecarTelemetry(new NpuDeviceTelemetrySnapshot(
            Devices: [new NpuDeviceMetric("npu", "XDNA 2", 35.0, 35.0, 2L * 1024 * 1024 * 1024, 0)],
            SystemMemoryAvailableBytes: 12L * 1024 * 1024 * 1024,
            SampledAt: null,
            AcceleratorBusy: false,
            QueuedRequests: 0));
        Assert.True(scheduler.ShouldOffloadToNpu());
        Assert.True(scheduler.GetNpuContentionFactor() < 0.4);

        // Saturated queue -> block NPU speculative draft offload before issuing HTTP call
        scheduler.RecordNpuSidecarTelemetry(new NpuDeviceTelemetrySnapshot(
            Devices: [new NpuDeviceMetric("npu", "XDNA 2", 98.0, 95.0, 8L * 1024 * 1024 * 1024, 0)],
            SystemMemoryAvailableBytes: 12L * 1024 * 1024 * 1024,
            SampledAt: null,
            AcceleratorBusy: true,
            QueuedRequests: 4));
        Assert.False(scheduler.ShouldOffloadToNpu());
        Assert.Equal(1.0, scheduler.GetNpuContentionFactor(), precision: 3);

        int httpCalls = 0;
        using var handler = new StubHttpHandler((_, _) =>
        {
            httpCalls++;
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent("""{"choices":[{"text":"!"}]}""", Encoding.UTF8, "application/json")
            };
        });
        using var http = new HttpClient(handler);
        using var client = new NpuSidecarClient("http://127.0.0.1:52625", NpuSidecarRuntime.FastFlowLM, http);
        var tokenizer = CreateMinimalTokenizer();
        int[] promptIds = tokenizer.Encode("hello");

        using var provider = new NpuSidecarDraftProvider(client, "qwen3.5:0.8b", tokenizer, coScheduler: scheduler);
        Span<int> draftBuf = stackalloc int[4];
        Assert.Equal(0, provider.Draft(promptIds, 4, draftBuf));
        Assert.Equal(0, httpCalls);
        Assert.Equal(1, provider.CoSchedulerSkippedRounds);
    }

    [Fact]
    public void XdnaRuntimeProbe_SafeCloseGuard_AndGracefulProbe_NeverThrow()
    {
        Assert.True(XdnaRuntimeProbe.IsSafeToCloseRunHandle(XdnaErtCmdState.Completed));
        Assert.True(XdnaRuntimeProbe.IsSafeToCloseRunHandle(XdnaErtCmdState.Error));
        Assert.False(XdnaRuntimeProbe.IsSafeToCloseRunHandle(XdnaErtCmdState.Running));
        Assert.False(XdnaRuntimeProbe.IsSafeToCloseRunHandle(XdnaErtCmdState.Timeout));
        Assert.False(XdnaRuntimeProbe.IsSafeToCloseRunHandle(XdnaErtCmdState.NoResponse));

        XdnaRuntimeStatus status = XdnaRuntimeProbe.Probe();
        Assert.NotNull(status);
        Assert.False(string.IsNullOrWhiteSpace(status.Summary));
        Assert.Equal(XdnaRuntimeProbe.IsXrtLibraryLoaded(), status.IsXrtLibraryLoaded);
    }

    [Fact]
    public async Task LiveFlmV1017Contracts_NullDeviceMetrics_PrefixCacheHitMiss_AndInstalledModels_ParseCleanly()
    {
        // Exact raw idle JSON from Win11 & Fedora 45 FLM v1.0.17 (all numeric fields null)
        const string idleDevicesJson = """
            {"devices":[{"device":"npu","name":null,"utilization_percent":null,"own_utilization_percent":null,"memory_shared_bytes":null,"memory_dedicated_bytes":null},{"device":"gpu","name":null,"utilization_percent":null,"own_utilization_percent":null,"memory_shared_bytes":null,"memory_dedicated_bytes":null}],"system_memory_available_bytes":null,"sampled_at":null,"server":{"accelerator_busy":false,"queued_requests":0}}
            """;

        // Exact raw busy JSON from Win11 FLM v1.0.17 (NPU populated, GPU still null)
        const string busyDevicesJson = """
            {"devices":[{"device":"npu","name":"NPU Compute Accelerator Device","utilization_percent":40.67737063301182,"own_utilization_percent":40.67737063301182,"memory_shared_bytes":6653059072,"memory_dedicated_bytes":0},{"device":"gpu","name":null,"utilization_percent":null,"own_utilization_percent":null,"memory_shared_bytes":null,"memory_dedicated_bytes":null}],"system_memory_available_bytes":6210830336,"sampled_at":"2026-12-22T07:47:31.103Z","server":{"accelerator_busy":true,"queued_requests":0}}
            """;

        // Exact raw v1.0.17 chat usage payload with flm_prefix_cache miss + saved array + server timings
        const string realMissSse =
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":12,\"prompt_tokens_details\":{\"cached_tokens\":0},\"completion_tokens\":16,\"total_tokens\":28,\"kv_token_occupancy_rate_percentage\":0.08544921875,\"load_duration\":2.5538e-05,\"prefill_duration_ttft\":0.280529504,\"decoding_duration\":0.340435,\"prefill_speed_tps\":42.776,\"decoding_speed_tps\":46.998,\"flm_prefix_cache\":{\"lookup\":\"miss\",\"prompt_tokens\":12,\"miss_reason\":\"no snapshots saved yet\",\"saved\":[{\"slot\":4,\"slot_type\":\"end\",\"tokens\":12,\"kv_from\":0,\"bytes\":19685376}],\"dropped\":0,\"slots_used\":1,\"slots_max\":8,\"bytes_used\":19685376,\"bytes_budget\":4294967296,\"end_snapshots\":false}}}\n\n" +
            "data: [DONE]\n\n";

        // Exact raw v1.0.17 /v1/models payload with installed + capabilities metadata
        const string modelsJson = """
            {
              "object": "list",
              "data": [
                { "id": "qwen3-reranker:8b", "installed": false, "capabilities": ["rerank"], "context_length": 8192, "device": "npu" },
                { "id": "cohere-transcribe2:nano", "installed": false, "capabilities": ["audio"], "device": "npu" },
                { "id": "r2t2:1.7b", "installed": false, "capabilities": ["audio"], "device": "npu" },
                { "id": "bonsai:8b", "installed": true, "capabilities": ["completion"], "context_length": 16384, "device": "npu" },
                { "id": "embed-gemma2:740m", "installed": true, "capabilities": ["embedding", "vision"], "device": "npu" }
              ]
            }
            """;

        int devicesCall = 0;
        using var handler = new StubHttpHandler((req, _) =>
        {
            return req.RequestUri?.AbsolutePath switch
            {
                "/v1/flm/devices" => new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent(devicesCall++ == 0 ? idleDevicesJson : busyDevicesJson, Encoding.UTF8, "application/json")
                },
                "/v1/chat/completions" => new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent(realMissSse, Encoding.UTF8, "text/event-stream")
                },
                "/v1/models" => new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent(modelsJson, Encoding.UTF8, "application/json")
                },
                _ => new HttpResponseMessage(HttpStatusCode.NotFound)
            };
        });

        using var http = new HttpClient(handler);
        using var client = new NpuSidecarClient("http://127.0.0.1:52625", NpuSidecarRuntime.FastFlowLM, http);

        // 1. Idle all-null /v1/flm/devices must NOT return null and must keep co-scheduler offload enabled
        NpuDeviceTelemetrySnapshot? idle = await client.GetDeviceTelemetryAsync();
        Assert.NotNull(idle);
        Assert.Equal(2, idle.Devices.Count);
        Assert.False(idle.Devices[0].HasMetrics);
        Assert.False(idle.AcceleratorBusy);
        Assert.Equal(0, idle.QueuedRequests);
        Assert.Equal(0L, idle.SystemMemoryAvailableBytes);

        var scheduler = new BandwidthCoScheduler();
        scheduler.RecordNpuSidecarTelemetry(idle);
        Assert.True(scheduler.ShouldOffloadToNpu());

        // 2. Busy mixed NPU/null-GPU /v1/flm/devices must parse NPU utilization & available RAM accurately
        NpuDeviceTelemetrySnapshot? busy = await client.GetDeviceTelemetryAsync();
        Assert.NotNull(busy);
        Assert.True(busy.Devices[0].HasMetrics);
        Assert.False(busy.Devices[1].HasMetrics);
        Assert.Equal(40.677, busy.NpuUtilizationPercent, precision: 2);
        Assert.Equal(6210830336L, busy.SystemMemoryAvailableBytes);
        Assert.True(busy.AcceleratorBusy);

        // 3. Real flm_prefix_cache miss + end_snapshots:false bool + server timings
        NpuSidecarResult chat = await client.GenerateChatAsync("bonsai:8b", "Hello", maxTokens: 16);
        Assert.NotNull(chat.PrefixCache);
        Assert.False(chat.PrefixCache.IsHit);
        Assert.Equal(0, chat.PrefixCache.HitTokens);
        Assert.Equal(12, chat.PrefixCache.TotalTokens);
        Assert.Equal(1, chat.PrefixCache.EndSnapshots);
        Assert.Equal(1, chat.PrefixCache.SlotsUsed);
        Assert.Equal(8, chat.PrefixCache.SlotsMax);
        Assert.Equal(19685376L, chat.PrefixCache.BytesUsed);
        Assert.Equal("no snapshots saved yet", chat.PrefixCache.MissReason);

        Assert.NotNull(chat.ServerTiming);
        Assert.Equal(42.776, chat.ServerTiming.PrefillSpeedTps!.Value, precision: 3);
        Assert.Equal(46.998, chat.ServerTiming.DecodingSpeedTps!.Value, precision: 3);
        Assert.Equal(0.2805, chat.ServerTiming.PrefillDurationTtftSeconds!.Value, precision: 4);

        // 4. Real /v1/models installed + capabilities filtering & ASR classification
        NpuSidecarEndpoint? endpoint = await NpuSidecarDiscovery.ProbeSingleAsync(http, "http://127.0.0.1:52625", NpuSidecarRuntime.FastFlowLM);
        Assert.NotNull(endpoint);
        Assert.Equal("bonsai:8b", endpoint.PrimaryModel); // Prefers first installed model over uninstalled catalog entry
        Assert.Equal(["bonsai:8b", "embed-gemma2:740m"], endpoint.InstalledModels);
        Assert.Null(endpoint.FindModelWithCapability(NpuModelCapabilities.Rerank, requireInstalled: true));
        Assert.Equal("qwen3-reranker:8b", endpoint.FindModelWithCapability(NpuModelCapabilities.Rerank, requireInstalled: false));
        Assert.Equal("embed-gemma2:740m", endpoint.FindModelWithCapability(NpuModelCapabilities.Embedding, requireInstalled: true));

        // Verify audio models classify cleanly as Asr both from server capabilities and name fallback
        Assert.Equal(NpuModelCapabilities.Asr, NpuModelCatalog.ClassifyModel("cohere-transcribe2:nano").Capabilities);
        Assert.Equal(NpuModelCapabilities.Asr, NpuModelCatalog.ClassifyModel("r2t2:1.7b").Capabilities);
    }
}
