// <copyright file="LlGuidanceNativeGrammar.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Grammar;

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;

/// <summary>
/// Optional Native AOT-safe dynamic C-ABI binding for <c>libllguidance</c> (guidance-ai LLGuidance)
/// or native <c>glacier_strix</c> grammar engine sidecars.
/// Uses strictly <see cref="NativeLibrary.TryLoad(string, out IntPtr)"/> and unmanaged function pointers (zero reflection).
/// Automatically falls back to <see cref="CleanRoomGrammarConstraint"/> when no native sidecar is installed.
/// </summary>
public sealed unsafe class LlGuidanceNativeGrammar : IGrammarConstraint
{
    // C-ABI mirror of strix_grammar_* / llguidance bridge entrypoints
    private readonly IntPtr _libHandle;
    private readonly bool _ownsLibrary;
    private IntPtr _nativeGrammar;
    private readonly int _vocabSize;
    private readonly int _maskWords;
    private readonly uint[] _scratchMask;
    private readonly Dictionary<int, ulong> _handleToNativeState = new();
    private readonly Dictionary<ulong, int> _nativeStateToHandle = new();
    private readonly Lock _lock = new();
    private bool _disposed;

    private readonly delegate* unmanaged[Cdecl]<IntPtr, void> _fnFree;
    private readonly delegate* unmanaged[Cdecl]<IntPtr, ulong> _fnInitialState;
    private readonly delegate* unmanaged[Cdecl]<IntPtr, ulong, int> _fnIsDormant;
    private readonly delegate* unmanaged[Cdecl]<IntPtr, ulong, int> _fnIsAccepting;
    private readonly delegate* unmanaged[Cdecl]<IntPtr, ulong, uint*, int, int> _fnNextMask;
    private readonly delegate* unmanaged[Cdecl]<IntPtr, ulong, int, ulong*, int> _fnAdvance;

    public string BackendName { get; }
    public int VocabSize => _vocabSize;
    public int MaskWordCount => _maskWords;
    public GrammarStateHandle InitialState { get; }

    private LlGuidanceNativeGrammar(
        IntPtr libHandle,
        bool ownsLibrary,
        IntPtr nativeGrammar,
        string backendName,
        int vocabSize,
        delegate* unmanaged[Cdecl]<IntPtr, void> fnFree,
        delegate* unmanaged[Cdecl]<IntPtr, ulong> fnInitialState,
        delegate* unmanaged[Cdecl]<IntPtr, ulong, int> fnIsDormant,
        delegate* unmanaged[Cdecl]<IntPtr, ulong, int> fnIsAccepting,
        delegate* unmanaged[Cdecl]<IntPtr, ulong, uint*, int, int> fnNextMask,
        delegate* unmanaged[Cdecl]<IntPtr, ulong, int, ulong*, int> fnAdvance)
    {
        _libHandle = libHandle;
        _ownsLibrary = ownsLibrary;
        _nativeGrammar = nativeGrammar;
        BackendName = backendName;
        _vocabSize = vocabSize;
        _maskWords = (vocabSize + 31) >> 5;
        _scratchMask = new uint[_maskWords];
        _fnFree = fnFree;
        _fnInitialState = fnInitialState;
        _fnIsDormant = fnIsDormant;
        _fnIsAccepting = fnIsAccepting;
        _fnNextMask = fnNextMask;
        _fnAdvance = fnAdvance;

        ulong initNative = _fnInitialState(_nativeGrammar);
        InitialState = RegisterNativeState(initNative);
    }

    /// <summary>
    /// Attempts to load an optional native <c>libllguidance</c> sidecar library and compile <paramref name="specUtf8"/>.
    /// Returns <c>false</c> cleanly if the optional native library is not installed on the host.
    /// </summary>
    public static bool TryCompile(
        GrammarVocabulary vocab,
        string specUtf8,
        GrammarCompileOptions options,
        out IGrammarConstraint? constraint)
    {
        constraint = null;
        if (!options.PreferNativeLlguidance)
            return false;

        if (!TryLoadNativeLibrary(options.NativeLlguidancePath, out IntPtr lib))
            return false;

        if (!NativeLibrary.TryGetExport(lib, "strix_grammar_compile", out IntPtr pCompile) ||
            !NativeLibrary.TryGetExport(lib, "strix_grammar_free", out IntPtr pFree) ||
            !NativeLibrary.TryGetExport(lib, "strix_grammar_initial_state", out IntPtr pInit) ||
            !NativeLibrary.TryGetExport(lib, "strix_grammar_is_dormant", out IntPtr pDormant) ||
            !NativeLibrary.TryGetExport(lib, "strix_grammar_is_accepting", out IntPtr pAccept) ||
            !NativeLibrary.TryGetExport(lib, "strix_grammar_next_mask", out IntPtr pNextMask) ||
            !NativeLibrary.TryGetExport(lib, "strix_grammar_advance", out IntPtr pAdvance))
        {
            NativeLibrary.Free(lib);
            return false;
        }

        // Exported symbols found: invoke native compile with pinned UTF-8 token table
        var fnCompile = (delegate* unmanaged[Cdecl]<byte*, int, byte**, uint*, int*, int, byte*, NativeGrammarOptions*, IntPtr*, byte*, nuint, int>)pCompile;
        var fnFree = (delegate* unmanaged[Cdecl]<IntPtr, void>)pFree;
        var fnInit = (delegate* unmanaged[Cdecl]<IntPtr, ulong>)pInit;
        var fnDormant = (delegate* unmanaged[Cdecl]<IntPtr, ulong, int>)pDormant;
        var fnAccept = (delegate* unmanaged[Cdecl]<IntPtr, ulong, int>)pAccept;
        var fnNextMask = (delegate* unmanaged[Cdecl]<IntPtr, ulong, uint*, int, int>)pNextMask;
        var fnAdvance = (delegate* unmanaged[Cdecl]<IntPtr, ulong, int, ulong*, int>)pAdvance;

        byte[] tokIdUtf8 = Encoding.UTF8.GetBytes(vocab.TokenizerId + "\0");
        byte[] specBytes = Encoding.UTF8.GetBytes(specUtf8 + "\0");
        byte[]? armBytes = string.IsNullOrEmpty(options.ArmAfterTag) ? null : Encoding.UTF8.GetBytes(options.ArmAfterTag + "\0");
        byte[] errBuf = new byte[512];

        int v = vocab.VocabSize;
        var handles = new GCHandle[v];
        var ptrs = new byte*[v];
        var lens = new uint[v];
        try
        {
            for (int i = 0; i < v; i++)
            {
                byte[] tb = vocab.TokenBytes[i];
                handles[i] = GCHandle.Alloc(tb, GCHandleType.Pinned);
                ptrs[i] = tb.Length > 0 ? (byte*)handles[i].AddrOfPinnedObject() : null;
                lens[i] = (uint)tb.Length;
            }

            IntPtr nativeGrammar = IntPtr.Zero;
            fixed (byte* pTokId = tokIdUtf8)
            fixed (byte* pSpec = specBytes)
            fixed (byte* pArm = armBytes)
            fixed (byte** ppTokens = ptrs)
            fixed (uint* pLens = lens)
            fixed (int* pStops = vocab.StopTokenIds)
            fixed (byte* pErr = errBuf)
            {
                var nativeOpts = new NativeGrammarOptions
                {
                    StructSize = (uint)sizeof(NativeGrammarOptions),
                    Kind = (int)options.Kind,
                    StrictMode = options.Strict ? 1 : 0,
                    MaxRecursionDepth = options.MaxRecursionDepth,
                    CompileTimeoutMs = options.CompileTimeoutMs,
                    EnableThinkGate = options.EnableThinkDormancyGate ? 1 : 0,
                    ThinkStartTokenId = options.ThinkStartTokenId,
                    ThinkEndTokenId = options.ThinkEndTokenId,
                    ArmAfterTag = pArm,
                    PreferLlguidance = 1,
                    LlguidanceLibPath = null
                };

                int rc = fnCompile(pTokId, v, ppTokens, pLens, pStops, vocab.StopTokenIds.Length, pSpec, &nativeOpts, &nativeGrammar, pErr, (nuint)errBuf.Length);
                if (rc != 0 || nativeGrammar == IntPtr.Zero)
                {
                    NativeLibrary.Free(lib);
                    if (rc == -2)
                    {
                        string msg = ReadNullTerminatedUtf8(errBuf);
                        throw new GrammarCompilationException(GrammarCompileErrorCode.UnsupportedKeyword, msg);
                    }
                    if (rc == -3)
                    {
                        string msg = ReadNullTerminatedUtf8(errBuf);
                        throw new GrammarCompilationException(GrammarCompileErrorCode.RecursionDepthExceeded, msg);
                    }
                    if (rc == -4)
                    {
                        string msg = ReadNullTerminatedUtf8(errBuf);
                        throw new GrammarCompilationException(GrammarCompileErrorCode.CompileTimeoutExceeded, msg);
                    }
                    return false;
                }
            }

            constraint = new LlGuidanceNativeGrammar(
                lib,
                ownsLibrary: true,
                nativeGrammar,
                "llguidance",
                v,
                fnFree,
                fnInit,
                fnDormant,
                fnAccept,
                fnNextMask,
                fnAdvance);
            return true;
        }
        finally
        {
            for (int i = 0; i < handles.Length; i++)
            {
                if (handles[i].IsAllocated) handles[i].Free();
            }
        }
    }

    private static bool TryLoadNativeLibrary(string? explicitPath, out IntPtr handle)
    {
        handle = IntPtr.Zero;
        if (!string.IsNullOrWhiteSpace(explicitPath))
        {
            return NativeLibrary.TryLoad(explicitPath, out handle);
        }

        string? envPath = Environment.GetEnvironmentVariable("GLACIER_LLGUIDANCE_PATH");
        if (!string.IsNullOrWhiteSpace(envPath) && NativeLibrary.TryLoad(envPath, out handle))
        {
            return true;
        }

        ReadOnlySpan<string> candidates = OperatingSystem.IsWindows()
            ? ["llguidance.dll", "libllguidance.dll"]
            : OperatingSystem.IsMacOS()
                ? ["libllguidance.dylib"]
                : ["libllguidance.so"];

        for (int i = 0; i < candidates.Length; i++)
        {
            if (NativeLibrary.TryLoad(candidates[i], out handle))
                return true;
        }
        return false;
    }

    private static string ReadNullTerminatedUtf8(byte[] buf)
    {
        int len = Array.IndexOf(buf, (byte)0);
        if (len < 0) len = buf.Length;
        return Encoding.UTF8.GetString(buf, 0, len);
    }

    private GrammarStateHandle RegisterNativeState(ulong nativeState)
    {
        lock (_lock)
        {
            if (_nativeStateToHandle.TryGetValue(nativeState, out int id))
                return new GrammarStateHandle(id);
            id = _handleToNativeState.Count;
            _handleToNativeState[id] = nativeState;
            _nativeStateToHandle[nativeState] = id;
            return new GrammarStateHandle(id);
        }
    }

    private bool TryGetNativeState(GrammarStateHandle state, out ulong nativeState)
    {
        lock (_lock)
        {
            return _handleToNativeState.TryGetValue(state.Id, out nativeState);
        }
    }

    public bool IsDormant(GrammarStateHandle state)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return TryGetNativeState(state, out ulong ns) && _fnIsDormant(_nativeGrammar, ns) != 0;
    }

    public bool IsAccepting(GrammarStateHandle state)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return TryGetNativeState(state, out ulong ns) && _fnIsAccepting(_nativeGrammar, ns) != 0;
    }

    public void FillNextTokenMask(GrammarStateHandle state, Span<uint> bitmaskWords)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (bitmaskWords.Length < _maskWords)
            throw new ArgumentException($"bitmaskWords too small ({bitmaskWords.Length} < {_maskWords}).", nameof(bitmaskWords));
        if (!TryGetNativeState(state, out ulong ns))
        {
            bitmaskWords.Slice(0, _maskWords).Clear();
            return;
        }
        fixed (uint* pMask = bitmaskWords)
        {
            _fnNextMask(_nativeGrammar, ns, pMask, _maskWords);
        }
    }

    public ReadOnlySpan<uint> GetPrecomputedMaskSpan(GrammarStateHandle state)
    {
        FillNextTokenMask(state, _scratchMask);
        return _scratchMask;
    }

    public bool TryAdvance(GrammarStateHandle state, int tokenId, out GrammarStateHandle nextState)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        nextState = GrammarStateHandle.Invalid;
        if (!TryGetNativeState(state, out ulong ns))
            return false;

        ulong nextNative = 0;
        if (_fnAdvance(_nativeGrammar, ns, tokenId, &nextNative) != 0 || nextNative == 0)
            return false;

        nextState = RegisterNativeState(nextNative);
        return true;
    }

    public bool IsTokenAllowed(GrammarStateHandle state, int tokenId)
    {
        if ((uint)tokenId >= (uint)_vocabSize) return false;
        ReadOnlySpan<uint> mask = GetPrecomputedMaskSpan(state);
        return (mask[tokenId >> 5] & (1u << (tokenId & 31))) != 0u;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_nativeGrammar != IntPtr.Zero)
        {
            _fnFree(_nativeGrammar);
            _nativeGrammar = IntPtr.Zero;
        }
        if (_ownsLibrary && _libHandle != IntPtr.Zero)
        {
            NativeLibrary.Free(_libHandle);
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct NativeGrammarOptions
    {
        public uint StructSize;
        public int Kind;
        public int StrictMode;
        public int MaxRecursionDepth;
        public int CompileTimeoutMs;
        public int EnableThinkGate;
        public int ThinkStartTokenId;
        public int ThinkEndTokenId;
        public byte* ArmAfterTag;
        public int PreferLlguidance;
        public byte* LlguidanceLibPath;
    }
}
