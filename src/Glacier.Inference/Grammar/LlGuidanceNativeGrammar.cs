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
/// or native <c>glacier_strix</c> grammar engine sidecars (<c>strix_api.h</c> Pillar 25 C-ABI).
/// Uses strictly <see cref="NativeLibrary.TryLoad(string, out IntPtr)"/> and unmanaged function pointers (zero reflection).
/// Automatically falls back to <see cref="CleanRoomGrammarConstraint"/> when no native sidecar is installed.
/// </summary>
public sealed unsafe class LlGuidanceNativeGrammar : IGrammarConstraint
{
    /// <summary>Exact sentinel matching <c>STRIX_GRAMMAR_INVALID_STATE ((uint64_t)UINT64_MAX)</c> in <c>strix_api.h</c>.</summary>
    internal const ulong InvalidNativeState = ulong.MaxValue;

    // strix_grammar_backend_t
    private const int StrixBackendAuto = 0;

    // strix_grammar_err_t
    private const int StrixErrSyntax = -2;
    private const int StrixErrUnsupportedKeyword = -3;
    private const int StrixErrRecursionDepth = -4;
    private const int StrixErrCompileTimeout = -5;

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
    private readonly delegate* unmanaged[Cdecl]<IntPtr, ulong, int, ulong> _fnAdvance;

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
        delegate* unmanaged[Cdecl]<IntPtr, ulong, int, ulong> fnAdvance)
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
        if (initNative == InvalidNativeState)
            throw new InvalidOperationException("Native grammar returned STRIX_GRAMMAR_INVALID_STATE for initial state.");
        InitialState = RegisterNativeState(initNative);
    }

    internal static int MapGrammarKindToStrix(GrammarKind kind) => kind switch
    {
        GrammarKind.JsonSchema => 0, // STRIX_GRAMMAR_JSON_SCHEMA
        GrammarKind.ToolCall => 1,   // STRIX_GRAMMAR_TOOL_CALL
        GrammarKind.Regex => 2,      // STRIX_GRAMMAR_REGEX
        GrammarKind.Cfg => 3,        // STRIX_GRAMMAR_CFG
        _ => 0
    };

    internal static GrammarCompileErrorCode MapStrixErrorCode(int errCode) => errCode switch
    {
        StrixErrSyntax => GrammarCompileErrorCode.SyntaxError,
        StrixErrUnsupportedKeyword => GrammarCompileErrorCode.UnsupportedKeyword,
        StrixErrRecursionDepth => GrammarCompileErrorCode.RecursionDepthExceeded,
        StrixErrCompileTimeout => GrammarCompileErrorCode.CompileTimeoutExceeded,
        _ => GrammarCompileErrorCode.InvalidArgument
    };

    /// <summary>
    /// Attempts to load an optional native <c>libllguidance</c> / <c>glacier_strix</c> sidecar library and compile <paramref name="specUtf8"/>.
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

        if (!NativeLibrary.TryGetExport(lib, "strix_grammar_default_options", out IntPtr pDefaultOpts) ||
            !NativeLibrary.TryGetExport(lib, "strix_grammar_compile", out IntPtr pCompile) ||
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

        NativeLibrary.TryGetExport(lib, "strix_grammar_backend_name", out IntPtr pBackendName);

        // Exact 1:1 C-ABI signatures from Glacier.Engine/include/strix/strix_api.h
        var fnDefaultOpts = (delegate* unmanaged[Cdecl]<NativeGrammarOptions*, void>)pDefaultOpts;
        var fnCompile = (delegate* unmanaged[Cdecl]<byte*, nuint, byte**, uint*, int, NativeGrammarOptions*, int*, byte*, nuint, IntPtr>)pCompile;
        var fnFree = (delegate* unmanaged[Cdecl]<IntPtr, void>)pFree;
        var fnBackendName = pBackendName != IntPtr.Zero ? (delegate* unmanaged[Cdecl]<IntPtr, byte*>)pBackendName : null;
        var fnInit = (delegate* unmanaged[Cdecl]<IntPtr, ulong>)pInit;
        var fnDormant = (delegate* unmanaged[Cdecl]<IntPtr, ulong, int>)pDormant;
        var fnAccept = (delegate* unmanaged[Cdecl]<IntPtr, ulong, int>)pAccept;
        var fnNextMask = (delegate* unmanaged[Cdecl]<IntPtr, ulong, uint*, int, int>)pNextMask;
        var fnAdvance = (delegate* unmanaged[Cdecl]<IntPtr, ulong, int, ulong>)pAdvance;

        byte[] tokIdUtf8 = Encoding.UTF8.GetBytes(vocab.TokenizerId + "\0");
        byte[] specBytes = Encoding.UTF8.GetBytes(specUtf8 ?? string.Empty);
        byte[]? libPathBytes = string.IsNullOrWhiteSpace(options.NativeLlguidancePath)
            ? null
            : Encoding.UTF8.GetBytes(options.NativeLlguidancePath + "\0");
        byte[]? armBytes = string.IsNullOrEmpty(options.ArmAfterTag)
            ? null
            : Encoding.UTF8.GetBytes(options.ArmAfterTag + "\0");
        byte[]? thinkOpenBytes = options.IsGemmaChannel
            ? Encoding.UTF8.GetBytes("<|channel>thought\0")
            : null;
        byte[]? thinkCloseBytes = options.IsGemmaChannel
            ? Encoding.UTF8.GetBytes("<channel|>\0")
            : null;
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
            int outErrCode = 0;
            fixed (byte* pTokId = tokIdUtf8)
            fixed (byte* pSpec = specBytes)
            fixed (byte* pLibPath = libPathBytes)
            fixed (byte* pArm = armBytes)
            fixed (byte* pThinkOpen = thinkOpenBytes)
            fixed (byte* pThinkClose = thinkCloseBytes)
            fixed (byte** ppTokens = ptrs)
            fixed (uint* pLens = lens)
            fixed (byte* pErr = errBuf)
            {
                NativeGrammarOptions nativeOpts = default;
                fnDefaultOpts(&nativeOpts);
                nativeOpts.StructSize = (uint)sizeof(NativeGrammarOptions);
                nativeOpts.Kind = MapGrammarKindToStrix(options.Kind);
                nativeOpts.Backend = StrixBackendAuto;
                nativeOpts.CompileTimeoutMs = options.CompileTimeoutMs;
                nativeOpts.MaxRecursionDepth = options.MaxRecursionDepth;
                nativeOpts.EnableThinkGate = options.EnableThinkDormancyGate ? 1 : 0;
                nativeOpts.StartDormant = options.PromptStartsInThink ? 1 : 0;
                nativeOpts.AllowWhitespaceBefore = 1;
                nativeOpts.StrictJson = options.Strict ? 1 : 0;
                nativeOpts.EosTokenId = vocab.StopTokenIds.Length > 0 ? vocab.StopTokenIds[0] : -1;
                nativeOpts.TokenizerId = pTokId;
                nativeOpts.LlguidanceLibPath = pLibPath;
                nativeOpts.ThinkOpenTag = pThinkOpen;
                nativeOpts.ThinkCloseTag = pThinkClose;
                nativeOpts.TriggerOpenTag = pArm;
                nativeOpts.TriggerCloseTag = null;

                nativeGrammar = fnCompile(
                    pSpec,
                    (nuint)specBytes.Length,
                    ppTokens,
                    pLens,
                    v,
                    &nativeOpts,
                    &outErrCode,
                    pErr,
                    (nuint)errBuf.Length);

                if (nativeGrammar == IntPtr.Zero || outErrCode != 0)
                {
                    if (nativeGrammar != IntPtr.Zero) fnFree(nativeGrammar);
                    NativeLibrary.Free(lib);
                    if (outErrCode is StrixErrUnsupportedKeyword or StrixErrRecursionDepth or StrixErrCompileTimeout or StrixErrSyntax)
                    {
                        string msg = ReadNullTerminatedUtf8(errBuf);
                        throw new GrammarCompilationException(MapStrixErrorCode(outErrCode), msg);
                    }
                    return false;
                }
            }

            string backendName = "llguidance";
            if (fnBackendName != null)
            {
                byte* pName = fnBackendName(nativeGrammar);
                if (pName != null)
                {
                    string? resolved = Marshal.PtrToStringUTF8((IntPtr)pName);
                    if (!string.IsNullOrEmpty(resolved)) backendName = resolved;
                }
            }

            constraint = new LlGuidanceNativeGrammar(
                lib,
                ownsLibrary: true,
                nativeGrammar,
                backendName,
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

        ulong nextNative = _fnAdvance(_nativeGrammar, ns, tokenId);
        if (nextNative == InvalidNativeState)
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

    /// <summary>
    /// Exact 1:1 sequential mirror of <c>strix_grammar_options_t</c> (16 fields, 88 bytes on 64-bit)
    /// in <c>Glacier.Engine/include/strix/strix_api.h</c>.
    /// </summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct NativeGrammarOptions
    {
        public uint StructSize;
        public int Kind;
        public int Backend;
        public int CompileTimeoutMs;
        public int MaxRecursionDepth;
        public int EnableThinkGate;
        public int StartDormant;
        public int AllowWhitespaceBefore;
        public int StrictJson;
        public int EosTokenId;
        public byte* TokenizerId;
        public byte* LlguidanceLibPath;
        public byte* ThinkOpenTag;
        public byte* ThinkCloseTag;
        public byte* TriggerOpenTag;
        public byte* TriggerCloseTag;
    }
}
