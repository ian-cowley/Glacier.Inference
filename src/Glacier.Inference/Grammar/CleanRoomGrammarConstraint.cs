// <copyright file="CleanRoomGrammarConstraint.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Grammar;

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Text;

/// <summary>
/// Immutable compiled grammar blueprint stored inside <see cref="GrammarCache"/>.
/// Holds the compiled <see cref="ByteDfa"/>, vocabulary reference, dormancy-gate configuration,
/// and lazily/eagerly precomputed packed <c>uint[(vocab+31)/32]</c> token bitmasks per DFA state.
/// </summary>
internal sealed class CompiledGrammarBlueprint
{
    public ByteDfa Dfa { get; }
    public GrammarVocabulary Vocabulary { get; }
    public GrammarCompileOptions Options { get; }
    public uint[] AllOnesMask { get; }
    public uint[] InitialOrThinkMask { get; }
    private readonly uint[][] _thinkOpenProgressMasks;

    public int ThinkStartTokenId { get; }
    public int ThinkEndTokenId { get; }
    public byte[] ThinkOpenBytes { get; }
    public byte[] ThinkCloseBytes { get; }
    public byte[] ArmAfterTagBytes { get; }
    public bool HasArmAfterTag => ArmAfterTagBytes.Length > 0;

    // Precomputed packed uint32 bitmasks indexed by DFA state ID (thread-safe lazy population + eager root preload).
    private readonly uint[]?[] _dfaStateMasks;

    public CompiledGrammarBlueprint(ByteDfa dfa, GrammarVocabulary vocab, GrammarCompileOptions options)
    {
        Dfa = dfa;
        Vocabulary = vocab;
        Options = options;
        _dfaStateMasks = new uint[dfa.StateCount][];

        // Build exact all-ones mask (trailing bits beyond VocabSize cleared to 0)
        AllOnesMask = new uint[vocab.MaskWordCount];
        Array.Fill(AllOnesMask, uint.MaxValue);
        int remBits = vocab.VocabSize & 31;
        if (remBits != 0 && AllOnesMask.Length > 0)
        {
            AllOnesMask[^1] = (1u << remBits) - 1u;
        }

        bool isGemma = options.IsGemmaChannel || vocab.HasGemma4Turns;
        ThinkStartTokenId = options.ThinkStartTokenId >= 0
            ? options.ThinkStartTokenId
            : (isGemma ? vocab.GemmaChannelStartTokenId : vocab.ThinkStartTokenId);
        ThinkEndTokenId = options.ThinkEndTokenId >= 0
            ? options.ThinkEndTokenId
            : (isGemma ? vocab.GemmaChannelEndTokenId : vocab.ThinkEndTokenId);

        ThinkOpenBytes = Encoding.UTF8.GetBytes(isGemma ? "<|channel>thought" : "<think>");
        ThinkCloseBytes = Encoding.UTF8.GetBytes(isGemma ? "<channel|>" : "</think>");
        ArmAfterTagBytes = string.IsNullOrEmpty(options.ArmAfterTag)
            ? Array.Empty<byte>()
            : Encoding.UTF8.GetBytes(options.ArmAfterTag);

        // Eagerly precompute initial DFA states (up to 64 states) so first decode step is instant.
        int precomputeLimit = Math.Min(dfa.StateCount, 64);
        for (int s = 0; s < precomputeLimit; s++)
        {
            _dfaStateMasks[s] = dfa.ComputeTokenMask(s, vocab);
        }

        // Build combined initial mask for ReadyForThinkOrArmed: DFA state 0 | <think> open token(s)
        uint[] rootMask = GetOrComputeDfaMask(0);
        InitialOrThinkMask = (uint[])rootMask.Clone();
        _thinkOpenProgressMasks = new uint[ThinkOpenBytes.Length][];

        if (options.EnableThinkDormancyGate)
        {
            if ((uint)ThinkStartTokenId < (uint)vocab.VocabSize)
            {
                // Single-token <think> / <|channel>: allow ONLY that exact special token + root DFA tokens
                InitialOrThinkMask[ThinkStartTokenId >> 5] |= 1u << (ThinkStartTokenId & 31);
            }
            else if (ThinkOpenBytes.Length > 0)
            {
                // Multi-token BPE <think>: allow exact prefixes of ThinkOpenBytes at progress 0..len-1
                for (int progress = 0; progress < ThinkOpenBytes.Length; progress++)
                {
                    uint[] pMask = progress == 0 ? InitialOrThinkMask : new uint[vocab.MaskWordCount];
                    int rem = ThinkOpenBytes.Length - progress;
                    for (int tid = 0; tid < vocab.VocabSize; tid++)
                    {
                        if (vocab.IsStopToken[tid]) continue;
                        byte[] tb = vocab.TokenBytes[tid];
                        if (tb.Length == 0 || tb.Length > rem) continue;
                        bool match = true;
                        for (int k = 0; k < tb.Length; k++)
                        {
                            if (tb[k] != ThinkOpenBytes[progress + k]) { match = false; break; }
                        }
                        if (match)
                        {
                            pMask[tid >> 5] |= 1u << (tid & 31);
                        }
                    }
                    if (progress > 0)
                    {
                        _thinkOpenProgressMasks[progress] = pMask;
                    }
                }
            }
        }
    }

    public uint[] GetThinkOpenProgressMask(int progress)
    {
        if ((uint)progress < (uint)_thinkOpenProgressMasks.Length && _thinkOpenProgressMasks[progress] != null)
            return _thinkOpenProgressMasks[progress];
        return AllOnesMask;
    }

    public uint[] GetOrComputeDfaMask(int dfaState)
    {
        if ((uint)dfaState >= (uint)_dfaStateMasks.Length)
            return Array.Empty<uint>();

        uint[]? cached = Volatile.Read(ref _dfaStateMasks[dfaState]);
        if (cached != null)
            return cached;

        uint[] computed = Dfa.ComputeTokenMask(dfaState, Vocabulary);
        uint[]? existing = Interlocked.CompareExchange(ref _dfaStateMasks[dfaState], computed, null);
        return existing ?? computed;
    }

    public CleanRoomGrammarConstraint CreateSession() => new(this);
}

/// <summary>
/// Clean-room zero-dependency <see cref="IGrammarConstraint"/> backed by a byte-level <see cref="ByteDfa"/>,
/// persistent Copy-on-Write <see cref="GrammarStateHandle"/> table, <c>&lt;think&gt;...&lt;/think&gt;</c>
/// dormancy gate, and precomputed packed <c>uint32</c> bitmasks (<c>&lt;= 50 us</c> median <c>FillNextTokenMask</c>).
/// </summary>
public sealed class CleanRoomGrammarConstraint : IGrammarConstraint
{
    private enum GatePhase : byte
    {
        Armed = 0,
        DormantInThink = 1,
        WaitingForArmTag = 2,
        ReadyForThinkOrArmed = 3,
        MatchingThinkOpen = 4
    }

    private readonly struct StateNode
    {
        public readonly int DfaState;
        public readonly GatePhase Phase;
        public readonly ushort TagProgress;

        public StateNode(int dfaState, GatePhase phase, ushort tagProgress)
        {
            DfaState = dfaState;
            Phase = phase;
            TagProgress = tagProgress;
        }

        public ulong PackKey() =>
            ((ulong)(uint)DfaState << 24) | ((ulong)(byte)Phase << 16) | TagProgress;
    }

    private readonly CompiledGrammarBlueprint _bp;
    private readonly Lock _stateLock = new();
    private readonly List<StateNode> _nodes = new(64);
    private readonly Dictionary<ulong, int> _intern = new(64);
    private readonly uint[] _emptyMask;

    public string BackendName => "cleanroom-pda";
    public int VocabSize => _bp.Vocabulary.VocabSize;
    public int MaskWordCount => _bp.Vocabulary.MaskWordCount;
    public GrammarStateHandle InitialState { get; }

    internal CleanRoomGrammarConstraint(CompiledGrammarBlueprint blueprint)
    {
        _bp = blueprint;
        _emptyMask = new uint[blueprint.Vocabulary.MaskWordCount];

        GatePhase initPhase;
        if (blueprint.Options.EnableThinkDormancyGate && blueprint.Options.PromptStartsInThink)
        {
            initPhase = GatePhase.DormantInThink;
        }
        else if (blueprint.HasArmAfterTag)
        {
            initPhase = GatePhase.WaitingForArmTag;
        }
        else if (blueprint.Options.EnableThinkDormancyGate)
        {
            initPhase = GatePhase.ReadyForThinkOrArmed;
        }
        else
        {
            initPhase = GatePhase.Armed;
        }

        InitialState = InternState(new StateNode(0, initPhase, 0));
    }

    private GrammarStateHandle InternState(StateNode node)
    {
        ulong key = node.PackKey();
        lock (_stateLock)
        {
            if (_intern.TryGetValue(key, out int existing))
                return new GrammarStateHandle(existing);

            int id = _nodes.Count;
            _nodes.Add(node);
            _intern[key] = id;
            return new GrammarStateHandle(id);
        }
    }

    private bool TryGetNode(GrammarStateHandle handle, out StateNode node)
    {
        lock (_stateLock)
        {
            if ((uint)handle.Id < (uint)_nodes.Count)
            {
                node = _nodes[handle.Id];
                return true;
            }
        }
        node = default;
        return false;
    }

    public bool IsDormant(GrammarStateHandle state)
    {
        if (!TryGetNode(state, out StateNode node))
            return false;
        return node.Phase is GatePhase.DormantInThink or GatePhase.WaitingForArmTag or GatePhase.MatchingThinkOpen;
    }

    public bool IsAccepting(GrammarStateHandle state)
    {
        if (!TryGetNode(state, out StateNode node))
            return false;
        return node.Phase == GatePhase.Armed && _bp.Dfa.IsAccepting(node.DfaState);
    }

    public ReadOnlySpan<uint> GetPrecomputedMaskSpan(GrammarStateHandle state)
    {
        if (!TryGetNode(state, out StateNode node))
            return _emptyMask;

        return node.Phase switch
        {
            GatePhase.Armed => _bp.GetOrComputeDfaMask(node.DfaState),
            GatePhase.DormantInThink or GatePhase.WaitingForArmTag => _bp.AllOnesMask,
            GatePhase.MatchingThinkOpen => _bp.GetThinkOpenProgressMask(node.TagProgress),
            GatePhase.ReadyForThinkOrArmed => _bp.InitialOrThinkMask,
            _ => _emptyMask
        };
    }

    public void FillNextTokenMask(GrammarStateHandle state, Span<uint> bitmaskWords)
    {
        int words = MaskWordCount;
        if (bitmaskWords.Length < words)
            throw new ArgumentException($"bitmaskWords length ({bitmaskWords.Length}) < MaskWordCount ({words}).", nameof(bitmaskWords));

        ReadOnlySpan<uint> src = GetPrecomputedMaskSpan(state);
        src.CopyTo(bitmaskWords);
    }

    public bool IsTokenAllowed(GrammarStateHandle state, int tokenId)
    {
        if ((uint)tokenId >= (uint)VocabSize)
            return false;

        ReadOnlySpan<uint> mask = GetPrecomputedMaskSpan(state);
        int wordIdx = tokenId >> 5;
        return (uint)wordIdx < (uint)mask.Length && (mask[wordIdx] & (1u << (tokenId & 31))) != 0u;
    }

    public bool TryAdvance(GrammarStateHandle state, int tokenId, out GrammarStateHandle nextState)
    {
        nextState = GrammarStateHandle.Invalid;
        if ((uint)tokenId >= (uint)VocabSize || !TryGetNode(state, out StateNode node))
            return false;

        GrammarVocabulary vocab = _bp.Vocabulary;
        bool isStop = vocab.IsStopToken[tokenId];
        byte[] tokBytes = vocab.TokenBytes[tokenId];

        switch (node.Phase)
        {
            case GatePhase.Armed:
                if (isStop)
                {
                    if (!_bp.Dfa.IsAccepting(node.DfaState))
                        return false;
                    nextState = state;
                    return true;
                }
                {
                    int nextDfa = _bp.Dfa.StepBytes(node.DfaState, tokBytes);
                    if (nextDfa < 0)
                        return false;
                    nextState = InternState(new StateNode(nextDfa, GatePhase.Armed, 0));
                    return true;
                }

            case GatePhase.DormantInThink:
                if (tokenId == _bp.ThinkEndTokenId && _bp.ThinkEndTokenId >= 0)
                {
                    GatePhase postPhase = _bp.HasArmAfterTag ? GatePhase.WaitingForArmTag : GatePhase.Armed;
                    nextState = InternState(new StateNode(0, postPhase, 0));
                    return true;
                }
                if (isStop)
                {
                    nextState = state;
                    return true;
                }
                return AdvanceDormantUntilTag(tokBytes, node.TagProgress, _bp.ThinkCloseBytes, GatePhase.DormantInThink,
                    _bp.HasArmAfterTag ? GatePhase.WaitingForArmTag : GatePhase.Armed, out nextState);

            case GatePhase.WaitingForArmTag:
                if (_bp.Options.EnableThinkDormancyGate && tokenId == _bp.ThinkStartTokenId && _bp.ThinkStartTokenId >= 0)
                {
                    nextState = InternState(new StateNode(0, GatePhase.DormantInThink, 0));
                    return true;
                }
                if (isStop)
                {
                    nextState = state;
                    return true;
                }
                return AdvanceDormantUntilTag(tokBytes, node.TagProgress, _bp.ArmAfterTagBytes, GatePhase.WaitingForArmTag,
                    GatePhase.Armed, out nextState);

            case GatePhase.ReadyForThinkOrArmed:
                // 1. Single-token <think> / <|channel>
                if (_bp.ThinkStartTokenId >= 0 && tokenId == _bp.ThinkStartTokenId)
                {
                    nextState = InternState(new StateNode(0, GatePhase.DormantInThink, 0));
                    return true;
                }

                // 2. Multi-token <think> opening prefix (only when single-token ThinkStartTokenId is absent)
                if (_bp.ThinkStartTokenId < 0 && !isStop && tokBytes.Length > 0 && StartsWithPrefixOf(_bp.ThinkOpenBytes, 0, tokBytes, out int openMatched))
                {
                    if (openMatched >= _bp.ThinkOpenBytes.Length)
                    {
                        // Check if closing tag also appeared in the same token!
                        ReadOnlySpan<byte> rem = tokBytes.AsSpan(_bp.ThinkOpenBytes.Length);
                        if (rem.IsEmpty)
                        {
                            nextState = InternState(new StateNode(0, GatePhase.DormantInThink, 0));
                            return true;
                        }
                        return AdvanceDormantUntilTag(rem, 0, _bp.ThinkCloseBytes, GatePhase.DormantInThink,
                            _bp.HasArmAfterTag ? GatePhase.WaitingForArmTag : GatePhase.Armed, out nextState);
                    }
                    nextState = InternState(new StateNode(0, GatePhase.MatchingThinkOpen, (ushort)openMatched));
                    return true;
                }

                // 3. Otherwise immediately arm and advance the DFA from state 0
                if (isStop)
                {
                    if (!_bp.Dfa.IsAccepting(0))
                        return false;
                    nextState = InternState(new StateNode(0, GatePhase.Armed, 0));
                    return true;
                }
                {
                    int nextDfa = _bp.Dfa.StepBytes(0, tokBytes);
                    if (nextDfa < 0)
                        return false;
                    nextState = InternState(new StateNode(nextDfa, GatePhase.Armed, 0));
                    return true;
                }

            case GatePhase.MatchingThinkOpen:
                if (isStop || tokBytes.Length == 0)
                    return false;
                if (!StartsWithPrefixOf(_bp.ThinkOpenBytes, node.TagProgress, tokBytes, out int newOpenMatched))
                    return false;
                if (newOpenMatched >= _bp.ThinkOpenBytes.Length)
                {
                    int consumed = _bp.ThinkOpenBytes.Length - node.TagProgress;
                    ReadOnlySpan<byte> rem = tokBytes.AsSpan(consumed);
                    if (rem.IsEmpty)
                    {
                        nextState = InternState(new StateNode(0, GatePhase.DormantInThink, 0));
                        return true;
                    }
                    return AdvanceDormantUntilTag(rem, 0, _bp.ThinkCloseBytes, GatePhase.DormantInThink,
                        _bp.HasArmAfterTag ? GatePhase.WaitingForArmTag : GatePhase.Armed, out nextState);
                }
                nextState = InternState(new StateNode(0, GatePhase.MatchingThinkOpen, (ushort)newOpenMatched));
                return true;

            default:
                return false;
        }
    }

    private bool AdvanceDormantUntilTag(
        ReadOnlySpan<byte> bytes,
        ushort currentProgress,
        byte[] targetTag,
        GatePhase stayPhase,
        GatePhase afterTagPhase,
        out GrammarStateHandle nextState)
    {
        nextState = GrammarStateHandle.Invalid;
        if (targetTag.Length == 0)
        {
            nextState = InternState(new StateNode(0, afterTagPhase, 0));
            return true;
        }

        int progress = currentProgress;
        for (int i = 0; i < bytes.Length; i++)
        {
            byte b = bytes[i];
            if (b == targetTag[progress])
            {
                progress++;
                if (progress == targetTag.Length)
                {
                    ReadOnlySpan<byte> trailing = bytes.Slice(i + 1);
                    if (afterTagPhase == GatePhase.Armed)
                    {
                        int dfaState = trailing.IsEmpty ? 0 : _bp.Dfa.StepBytes(0, trailing);
                        if (dfaState < 0)
                            return false;
                        nextState = InternState(new StateNode(dfaState, GatePhase.Armed, 0));
                        return true;
                    }
                    else if (afterTagPhase == GatePhase.DormantInThink)
                    {
                        return AdvanceDormantUntilTag(trailing, 0, _bp.ThinkCloseBytes, GatePhase.DormantInThink,
                            _bp.HasArmAfterTag ? GatePhase.WaitingForArmTag : GatePhase.Armed, out nextState);
                    }
                    else
                    {
                        return AdvanceDormantUntilTag(trailing, 0, _bp.ArmAfterTagBytes, GatePhase.WaitingForArmTag,
                            GatePhase.Armed, out nextState);
                    }
                }
            }
            else
            {
                // Simple prefix fallback
                progress = b == targetTag[0] ? 1 : 0;
            }
        }

        nextState = InternState(new StateNode(0, stayPhase, (ushort)progress));
        return true;
    }

    private static bool StartsWithPrefixOf(byte[] target, int offset, ReadOnlySpan<byte> tokBytes, out int matched)
    {
        matched = offset;
        int i = 0;
        while (i < tokBytes.Length && matched < target.Length)
        {
            if (tokBytes[i] != target[matched])
                return false;
            i++;
            matched++;
        }
        return true;
    }

    public void Dispose()
    {
        // Blueprint bitmasks are owned by GrammarCache; session node list is pure managed memory.
    }
}
