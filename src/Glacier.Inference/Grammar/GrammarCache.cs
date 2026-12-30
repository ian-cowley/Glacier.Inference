// <copyright file="GrammarCache.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Grammar;

using System;
using System.Collections.Generic;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Glacier.Inference.Tokenizer;

/// <summary>
/// Thread-safe <c>(tokenizer_id, schema_hash)</c> LRU cache of compiled grammar blueprints
/// (default capacity: 64) with precomputed packed <c>uint32</c> token bitmasks.
/// </summary>
public sealed class GrammarCache
{
    public const int DefaultCapacity = 64;

    private readonly Lock _lock = new();
    private readonly Dictionary<string, LinkedListNode<CacheEntry>> _map;
    private readonly LinkedList<CacheEntry> _lru = new();
    private int _capacity;
    private long _hits;
    private long _misses;

    private sealed class CacheEntry
    {
        public required string Key { get; init; }
        public required CompiledGrammarBlueprint Blueprint { get; init; }
    }

    public static GrammarCache Shared { get; } = new(DefaultCapacity);

    public GrammarCache(int capacity = DefaultCapacity)
    {
        if (capacity < 1)
            throw new ArgumentOutOfRangeException(nameof(capacity), capacity, "Cache capacity must be >= 1.");
        _capacity = capacity;
        _map = new Dictionary<string, LinkedListNode<CacheEntry>>(capacity, StringComparer.Ordinal);
    }

    public int Capacity
    {
        get { lock (_lock) return _capacity; }
        set
        {
            if (value < 1)
                throw new ArgumentOutOfRangeException(nameof(value), value, "Cache capacity must be >= 1.");
            lock (_lock)
            {
                _capacity = value;
                TrimToCapacityLocked();
            }
        }
    }

    public GrammarCacheStats GetStats()
    {
        lock (_lock)
        {
            return new GrammarCacheStats(_map.Count, _capacity, _hits, _misses);
        }
    }

    public void Clear()
    {
        lock (_lock)
        {
            _map.Clear();
            _lru.Clear();
            _hits = 0;
            _misses = 0;
        }
    }

    /// <summary>
    /// Compiles (or retrieves from the LRU cache) an <see cref="IGrammarConstraint"/> for <paramref name="tokenizer"/>.
    /// </summary>
    public IGrammarConstraint GetOrCompile(
        BpeTokenizer tokenizer,
        string specUtf8,
        GrammarCompileOptions? options = null)
    {
        GrammarVocabulary vocab = GrammarVocabulary.FromTokenizer(tokenizer);
        return GetOrCompile(vocab, specUtf8, options);
    }

    /// <summary>
    /// Compiles (or retrieves from the LRU cache) an <see cref="IGrammarConstraint"/> for <paramref name="vocab"/>.
    /// </summary>
    public IGrammarConstraint GetOrCompile(
        GrammarVocabulary vocab,
        string specUtf8,
        GrammarCompileOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(vocab);
        options ??= new GrammarCompileOptions();

        if (options.MaxRecursionDepth < 1)
            throw new GrammarCompilationException(GrammarCompileErrorCode.InvalidArgument, "MaxRecursionDepth must be >= 1.");
        if (options.CompileTimeoutMs < 1)
            throw new GrammarCompilationException(GrammarCompileErrorCode.InvalidArgument, "CompileTimeoutMs must be >= 1.");

        // Optional native libllguidance probe first (transparent fallback if unavailable)
        if (options.PreferNativeLlguidance &&
            LlGuidanceNativeGrammar.TryCompile(vocab, specUtf8, options, out IGrammarConstraint? nativeGrammar) &&
            nativeGrammar != null)
        {
            return nativeGrammar;
        }

        string key = ComputeCacheKey(vocab.TokenizerId, specUtf8, options);

        lock (_lock)
        {
            if (_map.TryGetValue(key, out LinkedListNode<CacheEntry>? node))
            {
                _hits++;
                _lru.Remove(node);
                _lru.AddFirst(node);
                return node.Value.Blueprint.CreateSession();
            }
            _misses++;
        }

        ByteDfa dfa = CompileDfa(specUtf8, options);
        var blueprint = new CompiledGrammarBlueprint(dfa, vocab, options);

        lock (_lock)
        {
            if (_map.TryGetValue(key, out LinkedListNode<CacheEntry>? existing))
            {
                _lru.Remove(existing);
                _lru.AddFirst(existing);
                return existing.Value.Blueprint.CreateSession();
            }

            var entry = new CacheEntry { Key = key, Blueprint = blueprint };
            var newNode = new LinkedListNode<CacheEntry>(entry);
            _lru.AddFirst(newNode);
            _map[key] = newNode;
            TrimToCapacityLocked();
        }

        return blueprint.CreateSession();
    }

    private void TrimToCapacityLocked()
    {
        while (_map.Count > _capacity && _lru.Last != null)
        {
            LinkedListNode<CacheEntry> victim = _lru.Last;
            _lru.RemoveLast();
            _map.Remove(victim.Value.Key);
        }
    }

    private static ByteDfa CompileDfa(string specUtf8, GrammarCompileOptions options) => options.Kind switch
    {
        GrammarKind.JsonSchema => JsonSchemaToDfaCompiler.CompileSchema(specUtf8, options),
        GrammarKind.Regex => RegexToDfaCompiler.Compile(specUtf8, options.CompileTimeoutMs, options.MaxRecursionDepth),
        GrammarKind.Cfg => CfgToDfaCompiler.Compile(specUtf8, options),
        GrammarKind.ToolCall => JsonSchemaToDfaCompiler.CompileToolCallContract(specUtf8, options),
        _ => throw new GrammarCompilationException(
            GrammarCompileErrorCode.InvalidArgument,
            $"Unsupported grammar kind '{options.Kind}'.")
    };

    public static string ComputeCacheKey(string tokenizerId, string specUtf8, GrammarCompileOptions options)
    {
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        sha.AppendData(Encoding.UTF8.GetBytes(tokenizerId));
        sha.AppendData([(byte)0, (byte)options.Kind, (byte)(options.Strict ? 1 : 0),
            (byte)(options.EnableThinkDormancyGate ? 1 : 0),
            (byte)(options.PromptStartsInThink ? 1 : 0),
            (byte)(options.IsGemmaChannel ? 1 : 0)]);
        Span<byte> intBuf = stackalloc byte[12];
        BitConverter.TryWriteBytes(intBuf[..4], options.MaxRecursionDepth);
        BitConverter.TryWriteBytes(intBuf[4..8], options.ThinkStartTokenId);
        BitConverter.TryWriteBytes(intBuf[8..12], options.ThinkEndTokenId);
        sha.AppendData(intBuf);
        if (!string.IsNullOrEmpty(options.ArmAfterTag))
            sha.AppendData(Encoding.UTF8.GetBytes(options.ArmAfterTag));
        sha.AppendData([(byte)0]);
        sha.AppendData(Encoding.UTF8.GetBytes(specUtf8 ?? string.Empty));
        return Convert.ToHexString(sha.GetHashAndReset());
    }
}

/// <summary>
/// Convenience facade for compiling grammar constraints and validating JSON Schema support.
/// </summary>
public static class GrammarCompiler
{
    public static IGrammarConstraint Compile(
        BpeTokenizer tokenizer,
        string specUtf8,
        GrammarCompileOptions? options = null,
        GrammarCache? cache = null) =>
        (cache ?? GrammarCache.Shared).GetOrCompile(tokenizer, specUtf8, options);

    public static IGrammarConstraint Compile(
        GrammarVocabulary vocab,
        string specUtf8,
        GrammarCompileOptions? options = null,
        GrammarCache? cache = null) =>
        (cache ?? GrammarCache.Shared).GetOrCompile(vocab, specUtf8, options);

    /// <summary>
    /// Validates that a <see cref="JsonElement"/> JSON Schema uses only supported keywords and respects
    /// <paramref name="maxRecursionDepth"/>; throws <see cref="GrammarCompilationException"/> (HTTP 400) otherwise.
    /// </summary>
    public static void ValidateJsonSchemaSupport(JsonElement schema, int maxRecursionDepth = 16) =>
        JsonSchemaToDfaCompiler.ValidateSchemaSupport(schema, maxRecursionDepth);
}
