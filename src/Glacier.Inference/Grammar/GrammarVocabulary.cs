// <copyright file="GrammarVocabulary.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Grammar;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using Glacier.Inference.Tokenizer;

/// <summary>
/// Exact byte-level BPE token table and compact byte prefix trie built once per tokenizer.
/// Enables sub-millisecond DFA-state bitmask compilation over 128K-256K vocabularies without
/// approximating merged BPE punctuation/whitespace tokens (e.g. <c>": "</c>, <c>"\n  \""</c>).
/// </summary>
public sealed class GrammarVocabulary
{
    private static readonly ConditionalWeakTable<BpeTokenizer, GrammarVocabulary> s_tokenizerCache = new();

    public string TokenizerId { get; }
    public int VocabSize { get; }
    public int MaskWordCount { get; }
    public byte[][] TokenBytes { get; }
    public bool[] IsStopToken { get; }
    public int[] StopTokenIds { get; }
    public int ThinkStartTokenId { get; }
    public int ThinkEndTokenId { get; }
    public int GemmaChannelStartTokenId { get; }
    public int GemmaChannelEndTokenId { get; }
    public bool HasGemma4Turns { get; }

    internal TokenByteTrie ByteTrie { get; }

    private GrammarVocabulary(
        string tokenizerId,
        byte[][] tokenBytes,
        bool[] isStopToken,
        int[] stopTokenIds,
        int thinkStartTokenId,
        int thinkEndTokenId,
        int gemmaChannelStartTokenId,
        int gemmaChannelEndTokenId,
        bool hasGemma4Turns)
    {
        TokenizerId = tokenizerId;
        VocabSize = tokenBytes.Length;
        MaskWordCount = (VocabSize + 31) >> 5;
        TokenBytes = tokenBytes;
        IsStopToken = isStopToken;
        StopTokenIds = stopTokenIds;
        ThinkStartTokenId = thinkStartTokenId;
        ThinkEndTokenId = thinkEndTokenId;
        GemmaChannelStartTokenId = gemmaChannelStartTokenId;
        GemmaChannelEndTokenId = gemmaChannelEndTokenId;
        HasGemma4Turns = hasGemma4Turns;
        ByteTrie = TokenByteTrie.Build(tokenBytes, isStopToken);
    }

    /// <summary>
    /// Extracts (and weakly caches) the exact byte-level token table from a <see cref="BpeTokenizer"/>.
    /// </summary>
    public static GrammarVocabulary FromTokenizer(BpeTokenizer tokenizer, string? tokenizerId = null)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        if (string.IsNullOrEmpty(tokenizerId))
        {
            return s_tokenizerCache.GetValue(tokenizer, static tok => BuildFromTokenizer(tok, null));
        }

        return BuildFromTokenizer(tokenizer, tokenizerId);
    }

    private static GrammarVocabulary BuildFromTokenizer(BpeTokenizer tokenizer, string? explicitId)
    {
        int vocab = tokenizer.VocabSize;
        var bytes = new byte[vocab][];
        var isStop = new bool[vocab];
        var stops = new List<int>(8);

        for (int i = 0; i < vocab; i++)
        {
            bool stop = tokenizer.IsStopToken(i) || (tokenizer.EosTokenId >= 0 && i == tokenizer.EosTokenId);
            isStop[i] = stop;
            if (stop)
            {
                stops.Add(i);
                bytes[i] = Array.Empty<byte>();
            }
            else
            {
                bytes[i] = tokenizer.GetTokenBytes(i);
            }
        }

        int thinkStart = tokenizer.TryGetTokenId("<think>", out int ts) ? ts : -1;
        int thinkEnd = tokenizer.TryGetTokenId("</think>", out int te) ? te : -1;
        int gemmaStart = tokenizer.TryGetTokenId("<|channel>", out int gs) ? gs : -1;
        int gemmaEnd = tokenizer.TryGetTokenId("<channel|>", out int ge) ? ge : -1;

        string id = string.IsNullOrEmpty(explicitId) ? ComputeVocabularyId(bytes, stops) : explicitId;
        return new GrammarVocabulary(
            id,
            bytes,
            isStop,
            stops.ToArray(),
            thinkStart,
            thinkEnd,
            gemmaStart,
            gemmaEnd,
            tokenizer.HasGemma4Turns);
    }

    /// <summary>
    /// Constructs a <see cref="GrammarVocabulary"/> directly from an exact byte-level token table
    /// (useful for synthetic 128K-256K benchmarks, tests, and external tokenizer bridges).
    /// </summary>
    public static GrammarVocabulary FromByteTable(
        string tokenizerId,
        byte[][] tokenBytes,
        ReadOnlySpan<int> stopTokenIds,
        int thinkStartTokenId = -1,
        int thinkEndTokenId = -1,
        int gemmaChannelStartTokenId = -1,
        int gemmaChannelEndTokenId = -1,
        bool hasGemma4Turns = false)
    {
        ArgumentNullException.ThrowIfNull(tokenBytes);
        if (tokenBytes.Length == 0)
            throw new ArgumentException("Token table must not be empty.", nameof(tokenBytes));

        int vocab = tokenBytes.Length;
        var isStop = new bool[vocab];
        var stops = new List<int>(stopTokenIds.Length);
        for (int i = 0; i < stopTokenIds.Length; i++)
        {
            int sid = stopTokenIds[i];
            if ((uint)sid < (uint)vocab && !isStop[sid])
            {
                isStop[sid] = true;
                stops.Add(sid);
            }
        }

        string id = string.IsNullOrEmpty(tokenizerId) ? ComputeVocabularyId(tokenBytes, stops) : tokenizerId;
        return new GrammarVocabulary(
            id,
            tokenBytes,
            isStop,
            stops.ToArray(),
            thinkStartTokenId,
            thinkEndTokenId,
            gemmaChannelStartTokenId,
            gemmaChannelEndTokenId,
            hasGemma4Turns);
    }

    /// <summary>
    /// Helper to build a vocabulary from UTF-8 strings (encoding each non-stop piece as UTF-8 bytes).
    /// </summary>
    public static GrammarVocabulary FromUtf8Pieces(
        string tokenizerId,
        IReadOnlyList<string> pieces,
        ReadOnlySpan<int> stopTokenIds,
        int thinkStartTokenId = -1,
        int thinkEndTokenId = -1)
    {
        ArgumentNullException.ThrowIfNull(pieces);
        var bytes = new byte[pieces.Count][];
        for (int i = 0; i < pieces.Count; i++)
        {
            bytes[i] = string.IsNullOrEmpty(pieces[i]) ? Array.Empty<byte>() : Encoding.UTF8.GetBytes(pieces[i]);
        }
        return FromByteTable(tokenizerId, bytes, stopTokenIds, thinkStartTokenId, thinkEndTokenId);
    }

    private static string ComputeVocabularyId(byte[][] tokenBytes, List<int> stopIds)
    {
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Span<byte> lenBuf = stackalloc byte[4];
        BitConverter.TryWriteBytes(lenBuf, tokenBytes.Length);
        sha.AppendData(lenBuf);

        // Hash a deterministic stride + boundary tokens so 256K vocab IDs compute in < 1 ms.
        int step = Math.Max(1, tokenBytes.Length / 4096);
        for (int i = 0; i < tokenBytes.Length; i += step)
        {
            BitConverter.TryWriteBytes(lenBuf, i);
            sha.AppendData(lenBuf);
            byte[] b = tokenBytes[i];
            if (b.Length > 0) sha.AppendData(b);
        }
        for (int i = 0; i < stopIds.Count; i++)
        {
            BitConverter.TryWriteBytes(lenBuf, stopIds[i]);
            sha.AppendData(lenBuf);
        }
        return Convert.ToHexString(sha.GetHashAndReset());
    }
}

/// <summary>
/// Flat CSR-packed byte prefix trie over all non-stop tokens in a vocabulary.
/// Walking a byte-level DFA against this trie prunes unreachable branches on the first byte,
/// compiling exact packed token bitmasks for 256K vocabularies in sub-millisecond time.
/// </summary>
internal sealed class TokenByteTrie
{
    public readonly struct Edge
    {
        public readonly byte Byte;
        public readonly int ChildNode;

        public Edge(byte b, int childNode)
        {
            Byte = b;
            ChildNode = childNode;
        }
    }

    // Flat CSR arrays for cache-friendly traversal with zero per-node object allocations.
    public readonly int[] EdgeStart;
    public readonly int[] EdgeCount;
    public readonly Edge[] Edges;

    public readonly int[] TokenStart;
    public readonly int[] TokenCount;
    public readonly int[] TokenIds;

    public int NodeCount => EdgeStart.Length;

    private TokenByteTrie(
        int[] edgeStart,
        int[] edgeCount,
        Edge[] edges,
        int[] tokenStart,
        int[] tokenCount,
        int[] tokenIds)
    {
        EdgeStart = edgeStart;
        EdgeCount = edgeCount;
        Edges = edges;
        TokenStart = tokenStart;
        TokenCount = tokenCount;
        TokenIds = tokenIds;
    }

    public static TokenByteTrie Build(byte[][] tokenBytes, bool[] isStopToken)
    {
        // Build via flat dynamic arrays using first-child / next-sibling linked lists
        // (avoids allocating 500K Dictionary/List objects on 256K vocabularies).
        int vocab = tokenBytes.Length;
        int initialNodes = Math.Max(256, vocab * 2);

        var firstChild = new List<int>(initialNodes) { -1 };
        var nextSibling = new List<int>(initialNodes) { -1 };
        var nodeByte = new List<byte>(initialNodes) { 0 };
        var childCount = new List<int>(initialNodes) { 0 };

        // Linked list of token IDs terminating at each trie node
        var firstTok = new List<int>(initialNodes) { -1 };
        var tokCount = new List<int>(initialNodes) { 0 };
        var nextTok = new int[vocab];
        Array.Fill(nextTok, -1);

        // Fast 256-entry root dispatch table for byte 0
        int[] rootChild = new int[256];
        Array.Fill(rootChild, -1);

        int totalEdges = 0;
        int totalStoredTokens = 0;

        for (int tid = 0; tid < vocab; tid++)
        {
            if (isStopToken[tid]) continue;
            byte[] seq = tokenBytes[tid];
            if (seq.Length == 0) continue;

            int cur = 0;
            for (int k = 0; k < seq.Length; k++)
            {
                byte b = seq[k];
                int child;
                if (cur == 0)
                {
                    child = rootChild[b];
                    if (child < 0)
                    {
                        child = firstChild.Count;
                        firstChild.Add(-1);
                        nextSibling.Add(firstChild[0]);
                        nodeByte.Add(b);
                        childCount.Add(0);
                        firstTok.Add(-1);
                        tokCount.Add(0);
                        firstChild[0] = child;
                        childCount[0]++;
                        rootChild[b] = child;
                        totalEdges++;
                    }
                }
                else
                {
                    child = -1;
                    for (int e = firstChild[cur]; e >= 0; e = nextSibling[e])
                    {
                        if (nodeByte[e] == b)
                        {
                            child = e;
                            break;
                        }
                    }

                    if (child < 0)
                    {
                        child = firstChild.Count;
                        firstChild.Add(-1);
                        nextSibling.Add(firstChild[cur]);
                        nodeByte.Add(b);
                        childCount.Add(0);
                        firstTok.Add(-1);
                        tokCount.Add(0);
                        firstChild[cur] = child;
                        childCount[cur]++;
                        totalEdges++;
                    }
                }

                cur = child;
            }

            nextTok[tid] = firstTok[cur];
            firstTok[cur] = tid;
            tokCount[cur]++;
            totalStoredTokens++;
        }

        int numNodes = firstChild.Count;
        var edgeStart = new int[numNodes];
        var edgeCountArr = new int[numNodes];
        var edges = new Edge[totalEdges];

        var tokenStart = new int[numNodes];
        var tokenCountArr = new int[numNodes];
        var tokenIds = new int[totalStoredTokens];

        int edgeCursor = 0;
        int tokCursor = 0;

        for (int n = 0; n < numNodes; n++)
        {
            int ec = childCount[n];
            edgeStart[n] = edgeCursor;
            edgeCountArr[n] = ec;
            for (int e = firstChild[n]; e >= 0; e = nextSibling[e])
            {
                edges[edgeCursor++] = new Edge(nodeByte[e], e);
            }

            int tc = tokCount[n];
            tokenStart[n] = tokCursor;
            tokenCountArr[n] = tc;
            for (int t = firstTok[n]; t >= 0; t = nextTok[t])
            {
                tokenIds[tokCursor++] = t;
            }
        }

        return new TokenByteTrie(edgeStart, edgeCountArr, edges, tokenStart, tokenCountArr, tokenIds);
    }
}
