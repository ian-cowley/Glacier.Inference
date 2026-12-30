// <copyright file="ByteDfa.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Grammar;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Text;

/// <summary>
/// Byte-level Thompson NFA builder + subset-construction DFA compiler over the exact 256-byte alphabet.
/// Enforces strict wall-clock compile timeout budgets (default 250 ms) and exact UTF-8/JSON string byte rules.
/// </summary>
internal sealed class ByteNfaBuilder
{
    public const int Epsilon = -1;

    private readonly List<List<(int ByteVal, int Target)>> _transitions = new(256);
    private readonly long _deadlineTimestamp;
    private readonly int _timeoutMs;
    private int _ops;

    public ByteNfaBuilder(int timeoutMs)
    {
        _timeoutMs = Math.Max(1, timeoutMs);
        _deadlineTimestamp = Stopwatch.GetTimestamp() + (long)(_timeoutMs * (Stopwatch.Frequency / 1000.0));
    }

    public int StateCount => _transitions.Count;

    public void CheckTimeout()
    {
        if ((++_ops & 255) == 0 && Stopwatch.GetTimestamp() > _deadlineTimestamp)
        {
            throw new GrammarCompilationException(
                GrammarCompileErrorCode.CompileTimeoutExceeded,
                $"Grammar compilation exceeded the {_timeoutMs} ms timeout cap.");
        }
    }

    public int NewState()
    {
        CheckTimeout();
        int id = _transitions.Count;
        _transitions.Add(new List<(int, int)>(4));
        return id;
    }

    public void AddEpsilon(int from, int to)
    {
        _transitions[from].Add((Epsilon, to));
    }

    public void AddByte(int from, byte b, int to)
    {
        _transitions[from].Add((b, to));
    }

    public void AddByteRange(int from, byte lo, byte hi, int to)
    {
        for (int b = lo; b <= hi; b++)
        {
            _transitions[from].Add((b, to));
        }
    }

    public void AddBytesSet(int from, ReadOnlySpan<bool> allowed256, int to)
    {
        for (int b = 0; b < 256; b++)
        {
            if (allowed256[b])
            {
                _transitions[from].Add((b, to));
            }
        }
    }

    public (int Start, int End) EmitLiteralBytes(ReadOnlySpan<byte> bytes)
    {
        int start = NewState();
        int cur = start;
        for (int i = 0; i < bytes.Length; i++)
        {
            int next = NewState();
            AddByte(cur, bytes[i], next);
            cur = next;
        }
        return (start, cur);
    }

    public (int Start, int End) EmitLiteralUtf8(string text)
    {
        if (text.Length == 0)
        {
            int s = NewState();
            return (s, s);
        }
        byte[] bytes = Encoding.UTF8.GetBytes(text);
        return EmitLiteralBytes(bytes);
    }

    public (int Start, int End) EmitConcat((int Start, int End) a, (int Start, int End) b)
    {
        AddEpsilon(a.End, b.Start);
        return (a.Start, b.End);
    }

    public (int Start, int End) EmitUnion(ReadOnlySpan<(int Start, int End)> branches)
    {
        if (branches.Length == 0)
        {
            int dead = NewState();
            int end = NewState();
            return (dead, end);
        }
        if (branches.Length == 1)
            return branches[0];

        int s = NewState();
        int e = NewState();
        for (int i = 0; i < branches.Length; i++)
        {
            AddEpsilon(s, branches[i].Start);
            AddEpsilon(branches[i].End, e);
        }
        return (s, e);
    }

    public (int Start, int End) EmitOptional((int Start, int End) inner)
    {
        int s = NewState();
        int e = NewState();
        AddEpsilon(s, inner.Start);
        AddEpsilon(s, e);
        AddEpsilon(inner.End, e);
        return (s, e);
    }

    public (int Start, int End) EmitStar((int Start, int End) inner)
    {
        int s = NewState();
        int e = NewState();
        AddEpsilon(s, inner.Start);
        AddEpsilon(s, e);
        AddEpsilon(inner.End, inner.Start);
        AddEpsilon(inner.End, e);
        return (s, e);
    }

    public (int Start, int End) EmitPlus((int Start, int End) inner)
    {
        int s = NewState();
        int e = NewState();
        AddEpsilon(s, inner.Start);
        AddEpsilon(inner.End, inner.Start);
        AddEpsilon(inner.End, e);
        return (s, e);
    }

    /// <summary>
    /// Emits optional JSON whitespace: <c>[ \t\r\n]*</c>.
    /// </summary>
    public (int Start, int End) EmitJsonWhitespace()
    {
        int s = NewState();
        AddByte(s, (byte)' ', s);
        AddByte(s, (byte)'\t', s);
        AddByte(s, (byte)'\r', s);
        AddByte(s, (byte)'\n', s);
        return (s, s);
    }

    /// <summary>
    /// Emits a single valid UTF-8 character inside a JSON string:
    /// - Printable ASCII excluding <c>"</c> (0x22) and <c>\</c> (0x5C) — raw control bytes 0x00..0x1F are strictly masked out!
    /// - Valid 2/3/4-byte UTF-8 sequences (rejecting overlongs, UTF-16 surrogates U+D800..U+DFFF, and > U+10FFFF).
    /// - Valid JSON escape sequences: <c>\" \\ \/ \b \f \n \r \t \uXXXX</c>.
    /// </summary>
    public (int Start, int End) EmitJsonStringChar()
    {
        int s = NewState();
        int e = NewState();

        // Printable ASCII: 0x20..0x7E excluding '"' (0x22) and '\' (0x5C)
        for (int b = 0x20; b <= 0x7E; b++)
        {
            if (b != '"' && b != '\\')
                AddByte(s, (byte)b, e);
        }

        // Valid JSON escapes
        int esc = NewState();
        AddByte(s, (byte)'\\', esc);
        AddByte(esc, (byte)'"', e);
        AddByte(esc, (byte)'\\', e);
        AddByte(esc, (byte)'/', e);
        AddByte(esc, (byte)'b', e);
        AddByte(esc, (byte)'f', e);
        AddByte(esc, (byte)'n', e);
        AddByte(esc, (byte)'r', e);
        AddByte(esc, (byte)'t', e);

        // \uXXXX (4 hex digits)
        int u0 = NewState();
        int u1 = NewState();
        int u2 = NewState();
        int u3 = NewState();
        AddByte(esc, (byte)'u', u0);
        AddHexDigit(u0, u1);
        AddHexDigit(u1, u2);
        AddHexDigit(u2, u3);
        AddHexDigit(u3, e);

        // Valid multi-byte UTF-8 sequences
        EmitMultiByteUtf8(s, e);

        return (s, e);
    }

    /// <summary>
    /// Emits any single valid UTF-8 codepoint (optionally excluding raw control bytes and/or specific ASCII bytes).
    /// </summary>
    public (int Start, int End) EmitUtf8Char(ReadOnlySpan<bool> allowedAscii128, bool allowMultiByteUtf8 = true)
    {
        int s = NewState();
        int e = NewState();
        for (int b = 0; b < 128; b++)
        {
            if (allowedAscii128[b])
                AddByte(s, (byte)b, e);
        }
        if (allowMultiByteUtf8)
        {
            EmitMultiByteUtf8(s, e);
        }
        return (s, e);
    }

    private void EmitMultiByteUtf8(int s, int e)
    {
        // 2-byte UTF-8: C2..DF, 80..BF
        int c2 = NewState();
        AddByteRange(s, 0xC2, 0xDF, c2);
        AddByteRange(c2, 0x80, 0xBF, e);

        // 3-byte UTF-8:
        // E0, A0..BF, 80..BF
        int e0a = NewState();
        int e0b = NewState();
        AddByte(s, 0xE0, e0a);
        AddByteRange(e0a, 0xA0, 0xBF, e0b);
        AddByteRange(e0b, 0x80, 0xBF, e);

        // E1..EC | EE..EF, 80..BF, 80..BF
        int e1a = NewState();
        int e1b = NewState();
        AddByteRange(s, 0xE1, 0xEC, e1a);
        AddByteRange(s, 0xEE, 0xEF, e1a);
        AddByteRange(e1a, 0x80, 0xBF, e1b);
        AddByteRange(e1b, 0x80, 0xBF, e);

        // ED, 80..9F, 80..BF (excludes surrogates U+D800..U+DFFF)
        int eda = NewState();
        int edb = NewState();
        AddByte(s, 0xED, eda);
        AddByteRange(eda, 0x80, 0x9F, edb);
        AddByteRange(edb, 0x80, 0xBF, e);

        // 4-byte UTF-8:
        // F0, 90..BF, 80..BF, 80..BF
        int f0a = NewState();
        int f0b = NewState();
        int f0c = NewState();
        AddByte(s, 0xF0, f0a);
        AddByteRange(f0a, 0x90, 0xBF, f0b);
        AddByteRange(f0b, 0x80, 0xBF, f0c);
        AddByteRange(f0c, 0x80, 0xBF, e);

        // F1..F3, 80..BF, 80..BF, 80..BF
        int f1a = NewState();
        int f1b = NewState();
        int f1c = NewState();
        AddByteRange(s, 0xF1, 0xF3, f1a);
        AddByteRange(f1a, 0x80, 0xBF, f1b);
        AddByteRange(f1b, 0x80, 0xBF, f1c);
        AddByteRange(f1c, 0x80, 0xBF, e);

        // F4, 80..8F, 80..BF, 80..BF
        int f4a = NewState();
        int f4b = NewState();
        int f4c = NewState();
        AddByte(s, 0xF4, f4a);
        AddByteRange(f4a, 0x80, 0x8F, f4b);
        AddByteRange(f4b, 0x80, 0xBF, f4c);
        AddByteRange(f4c, 0x80, 0xBF, e);
    }

    private void AddHexDigit(int from, int to)
    {
        AddByteRange(from, (byte)'0', (byte)'9', to);
        AddByteRange(from, (byte)'a', (byte)'f', to);
        AddByteRange(from, (byte)'A', (byte)'F', to);
    }

    /// <summary>
    /// Determinizes this NFA (from <paramref name="startState"/> to <paramref name="acceptState"/>)
    /// into a compact, dead-state-pruned <see cref="ByteDfa"/> within the configured compile timeout.
    /// </summary>
    public ByteDfa CompileToDfa(int startState, int acceptState, int maxDfaStates = 32768)
    {
        int nfaCount = _transitions.Count;
        int wordCount = (nfaCount + 63) >> 6;

        // Precompute flat epsilon and byte adjacency tables for speed
        var epsAdj = new int[nfaCount][];
        var byteAdj = new (byte B, int Target)[nfaCount][];
        for (int s = 0; s < nfaCount; s++)
        {
            var list = _transitions[s];
            int ec = 0, bc = 0;
            for (int i = 0; i < list.Count; i++)
            {
                if (list[i].ByteVal == Epsilon) ec++;
                else bc++;
            }
            var eArr = ec == 0 ? Array.Empty<int>() : new int[ec];
            var bArr = bc == 0 ? Array.Empty<(byte, int)>() : new (byte, int)[bc];
            int ei = 0, bi = 0;
            for (int i = 0; i < list.Count; i++)
            {
                if (list[i].ByteVal == Epsilon) eArr[ei++] = list[i].Target;
                else bArr[bi++] = ((byte)list[i].ByteVal, list[i].Target);
            }
            epsAdj[s] = eArr;
            byteAdj[s] = bArr;
        }

        var stack = new Stack<int>(64);

        void ComputeEpsilonClosure(ulong[] bits)
        {
            stack.Clear();
            for (int w = 0; w < wordCount; w++)
            {
                ulong word = bits[w];
                while (word != 0)
                {
                    int tz = System.Numerics.BitOperations.TrailingZeroCount(word);
                    stack.Push((w << 6) + tz);
                    word &= word - 1;
                }
            }

            while (stack.Count > 0)
            {
                int u = stack.Pop();
                int[] adj = epsAdj[u];
                for (int i = 0; i < adj.Length; i++)
                {
                    int v = adj[i];
                    int vw = v >> 6;
                    ulong vm = 1UL << (v & 63);
                    if ((bits[vw] & vm) == 0)
                    {
                        bits[vw] |= vm;
                        stack.Push(v);
                    }
                }
            }
        }

        var stateMap = new Dictionary<BitSetKey, int>(256);
        var dfaStates = new List<ulong[]>(256);
        var dfaTransitions = new List<int[]>(256);
        var dfaAccepting = new List<bool>(256);

        var startBits = new ulong[wordCount];
        startBits[startState >> 6] |= 1UL << (startState & 63);
        ComputeEpsilonClosure(startBits);

        var startKey = new BitSetKey(startBits);
        stateMap[startKey] = 0;
        dfaStates.Add(startBits);
        dfaAccepting.Add((startBits[acceptState >> 6] & (1UL << (acceptState & 63))) != 0);

        // Reuse byte-bucket arrays across iterations to avoid GC churn
        var bucketTouched = new int[256];
        var bucketLists = new List<int>[256];
        for (int b = 0; b < 256; b++) bucketLists[b] = new List<int>(8);

        int queueIdx = 0;
        while (queueIdx < dfaStates.Count)
        {
            CheckTimeout();
            ulong[] curBits = dfaStates[queueIdx++];
            int[] trans = new int[256];
            Array.Fill(trans, -1);

            int touchedCount = 0;
            for (int w = 0; w < wordCount; w++)
            {
                ulong word = curBits[w];
                while (word != 0)
                {
                    int tz = System.Numerics.BitOperations.TrailingZeroCount(word);
                    int u = (w << 6) + tz;
                    word &= word - 1;

                    var bEdges = byteAdj[u];
                    for (int i = 0; i < bEdges.Length; i++)
                    {
                        byte b = bEdges[i].B;
                        var bl = bucketLists[b];
                        if (bl.Count == 0)
                        {
                            bucketTouched[touchedCount++] = b;
                        }
                        bl.Add(bEdges[i].Target);
                    }
                }
            }

            for (int t = 0; t < touchedCount; t++)
            {
                int b = bucketTouched[t];
                var targets = bucketLists[b];
                var nextBits = new ulong[wordCount];
                for (int i = 0; i < targets.Count; i++)
                {
                    int v = targets[i];
                    nextBits[v >> 6] |= 1UL << (v & 63);
                }
                targets.Clear();

                ComputeEpsilonClosure(nextBits);
                var key = new BitSetKey(nextBits);
                if (!stateMap.TryGetValue(key, out int targetDfaId))
                {
                    if (dfaStates.Count >= maxDfaStates)
                    {
                        throw new GrammarCompilationException(
                            GrammarCompileErrorCode.CompileTimeoutExceeded,
                            $"Compiled grammar exceeded maximum DFA state budget ({maxDfaStates}).");
                    }

                    targetDfaId = dfaStates.Count;
                    stateMap[key] = targetDfaId;
                    dfaStates.Add(nextBits);
                    dfaAccepting.Add((nextBits[acceptState >> 6] & (1UL << (acceptState & 63))) != 0);
                }

                trans[b] = targetDfaId;
            }

            dfaTransitions.Add(trans);
        }

        // Compute reverse reachability to prune any state that cannot reach an accepting state
        int numDfa = dfaStates.Count;
        var revAdj = new List<int>[numDfa];
        for (int i = 0; i < numDfa; i++) revAdj[i] = new List<int>(4);
        for (int s = 0; s < numDfa; s++)
        {
            int[] tr = dfaTransitions[s];
            for (int b = 0; b < 256; b++)
            {
                int nxt = tr[b];
                if (nxt >= 0) revAdj[nxt].Add(s);
            }
        }

        var canReachAccept = new bool[numDfa];
        var bfs = new Queue<int>(numDfa);
        for (int s = 0; s < numDfa; s++)
        {
            if (dfaAccepting[s])
            {
                canReachAccept[s] = true;
                bfs.Enqueue(s);
            }
        }
        while (bfs.Count > 0)
        {
            int v = bfs.Dequeue();
            var preds = revAdj[v];
            for (int i = 0; i < preds.Count; i++)
            {
                int u = preds[i];
                if (!canReachAccept[u])
                {
                    canReachAccept[u] = true;
                    bfs.Enqueue(u);
                }
            }
        }

        // Compact live states (keeping state 0 at index 0)
        var oldToNew = new int[numDfa];
        Array.Fill(oldToNew, -1);
        int liveCount = 0;
        if (canReachAccept[0])
        {
            oldToNew[0] = liveCount++;
        }
        else
        {
            // Empty language: keep a single non-accepting dead root state
            return new ByteDfa(1, new int[256], new[] { false });
        }

        for (int s = 1; s < numDfa; s++)
        {
            if (canReachAccept[s])
                oldToNew[s] = liveCount++;
        }

        var flatTrans = new int[liveCount * 256];
        Array.Fill(flatTrans, -1);
        var accepting = new bool[liveCount];

        for (int s = 0; s < numDfa; s++)
        {
            int ns = oldToNew[s];
            if (ns < 0) continue;
            accepting[ns] = dfaAccepting[s];
            int[] oldTr = dfaTransitions[s];
            int rowOff = ns * 256;
            for (int b = 0; b < 256; b++)
            {
                int target = oldTr[b];
                if (target >= 0 && oldToNew[target] >= 0)
                {
                    flatTrans[rowOff + b] = oldToNew[target];
                }
            }
        }

        return new ByteDfa(liveCount, flatTrans, accepting);
    }

    private readonly struct BitSetKey : IEquatable<BitSetKey>
    {
        private readonly ulong[] _bits;
        private readonly int _hash;

        public BitSetKey(ulong[] bits)
        {
            _bits = bits;
            ulong h = 14695981039346656037UL;
            for (int i = 0; i < bits.Length; i++)
            {
                h ^= bits[i];
                h *= 1099511628211UL;
            }
            _hash = (int)(h ^ (h >> 32));
        }

        public bool Equals(BitSetKey other)
        {
            ulong[] a = _bits;
            ulong[] b = other._bits;
            if (a.Length != b.Length) return false;
            for (int i = 0; i < a.Length; i++)
            {
                if (a[i] != b[i]) return false;
            }
            return true;
        }

        public override bool Equals(object? obj) => obj is BitSetKey other && Equals(other);
        public override int GetHashCode() => _hash;
    }
}

/// <summary>
/// Immutable, cache-friendly byte-level DFA where every live state is guaranteed to have a path
/// to an accepting state. Supports O(token_len) byte-level token transitions and sub-millisecond
/// packed bitmask generation via <see cref="TokenByteTrie"/> traversal.
/// </summary>
internal sealed class ByteDfa
{
    public int StateCount { get; }
    private readonly int[] _transitions; // [StateCount * 256], -1 = dead
    private readonly bool[] _accepting;

    public ByteDfa(int stateCount, int[] transitions, bool[] accepting)
    {
        StateCount = stateCount;
        _transitions = transitions;
        _accepting = accepting;
        if (stateCount == 1 && !accepting[0])
        {
            Array.Fill(_transitions, -1);
        }
    }

    public bool IsAccepting(int state) => (uint)state < (uint)StateCount && _accepting[state];

    public int StepByte(int state, byte b)
    {
        if ((uint)state >= (uint)StateCount) return -1;
        return _transitions[(state << 8) | b];
    }

    public int StepBytes(int state, ReadOnlySpan<byte> bytes)
    {
        int cur = state;
        for (int i = 0; i < bytes.Length; i++)
        {
            if ((uint)cur >= (uint)StateCount) return -1;
            cur = _transitions[(cur << 8) | bytes[i]];
            if (cur < 0) return -1;
        }
        return cur;
    }

    /// <summary>
    /// Computes the exact packed <c>uint[(vocab + 31) / 32]</c> allowed-token bitmask for <paramref name="dfaState"/>
    /// by walking only live transitions in the vocabulary's <see cref="TokenByteTrie"/>.
    /// </summary>
    public uint[] ComputeTokenMask(int dfaState, GrammarVocabulary vocab)
    {
        var mask = new uint[vocab.MaskWordCount];
        if ((uint)dfaState >= (uint)StateCount)
            return mask;

        TokenByteTrie trie = vocab.ByteTrie;

        // Allow EOS / stop tokens iff this DFA state is accepting.
        if (_accepting[dfaState])
        {
            int[] stops = vocab.StopTokenIds;
            for (int i = 0; i < stops.Length; i++)
            {
                int sid = stops[i];
                mask[sid >> 5] |= 1u << (sid & 31);
            }
        }

        // Iterative DFS over (trieNode, dfaState) pairs — zero recursion stack overflow risk!
        var stack = new Stack<(int TrieNode, int DfaState)>(128);
        stack.Push((0, dfaState));

        int[] edgeStart = trie.EdgeStart;
        int[] edgeCount = trie.EdgeCount;
        TokenByteTrie.Edge[] edges = trie.Edges;
        int[] tokStart = trie.TokenStart;
        int[] tokCount = trie.TokenCount;
        int[] tokIds = trie.TokenIds;
        int[] transitions = _transitions;

        while (stack.Count > 0)
        {
            var (tNode, dState) = stack.Pop();
            int rowOff = dState << 8;
            int eStart = edgeStart[tNode];
            int eEnd = eStart + edgeCount[tNode];

            for (int e = eStart; e < eEnd; e++)
            {
                ref readonly TokenByteTrie.Edge edge = ref edges[e];
                int nextDfa = transitions[rowOff | edge.Byte];
                if (nextDfa < 0) continue;

                int childNode = edge.ChildNode;
                int tc = tokCount[childNode];
                if (tc > 0)
                {
                    int ts = tokStart[childNode];
                    for (int k = 0; k < tc; k++)
                    {
                        int tid = tokIds[ts + k];
                        mask[tid >> 5] |= 1u << (tid & 31);
                    }
                }

                if (edgeCount[childNode] > 0)
                {
                    stack.Push((childNode, nextDfa));
                }
            }
        }

        return mask;
    }
}
