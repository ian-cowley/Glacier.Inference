// <copyright file="RegexToDfaCompiler.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Grammar;

using System;
using System.Collections.Generic;
using System.Text;

/// <summary>
/// Clean-room byte-level regular expression parser and Thompson NFA emitter.
/// Supports UTF-8 literals (including multi-byte Unicode like <c>«</c>/<c>»</c>),
/// character classes (<c>[a-z0-9]</c>, <c>[^...]</c>), shorthand classes (<c>\d \w \s \D \W \S</c>),
/// hex escapes (<c>\xHH</c>, <c>\uHHHH</c>), alternation (<c>|</c>), grouping (<c>(...)</c>, <c>(?:...)</c>),
/// and quantifiers (<c>* + ? {m} {m,n} {m,}</c>).
/// </summary>
internal sealed class RegexToDfaCompiler
{
    private const int MaxRepetitionUnroll = 64;

    private readonly string _pattern;
    private readonly ByteNfaBuilder _nfa;
    private readonly int _maxDepth;
    private int _pos;

    private RegexToDfaCompiler(string pattern, ByteNfaBuilder nfa, int maxDepth)
    {
        _pattern = pattern;
        _nfa = nfa;
        _maxDepth = maxDepth;
    }

    public static ByteDfa Compile(string pattern, int timeoutMs = 250, int maxDepth = 16)
    {
        if (pattern is null)
            throw new GrammarCompilationException(GrammarCompileErrorCode.InvalidArgument, "Regex pattern must not be null.");

        var nfa = new ByteNfaBuilder(timeoutMs);
        var frag = EmitIntoNfa(pattern, nfa, maxDepth);
        return nfa.CompileToDfa(frag.Start, frag.End);
    }

    public static (int Start, int End) EmitIntoNfa(string pattern, ByteNfaBuilder nfa, int maxDepth = 16)
    {
        string normalized = pattern;
        if (normalized.StartsWith('^')) normalized = normalized[1..];
        if (normalized.EndsWith('$') && (normalized.Length < 2 || normalized[^2] != '\\'))
            normalized = normalized[..^1];

        var parser = new RegexToDfaCompiler(normalized, nfa, maxDepth);
        var frag = parser.ParseAlternation(0);
        if (parser._pos != parser._pattern.Length)
        {
            throw new GrammarCompilationException(
                GrammarCompileErrorCode.SyntaxError,
                $"Unexpected character '{parser._pattern[parser._pos]}' at position {parser._pos} in regex '{pattern}'.");
        }
        return frag;
    }

    private (int Start, int End) ParseAlternation(int depth)
    {
        if (depth > _maxDepth)
        {
            throw new GrammarCompilationException(
                GrammarCompileErrorCode.RecursionDepthExceeded,
                $"Regex nesting depth exceeded maximum cap ({_maxDepth}).");
        }

        var branches = new List<(int Start, int End)>(4) { ParseConcat(depth) };
        while (_pos < _pattern.Length && _pattern[_pos] == '|')
        {
            _pos++;
            branches.Add(ParseConcat(depth));
        }

        return branches.Count == 1 ? branches[0] : _nfa.EmitUnion(branches.ToArray());
    }

    private (int Start, int End) ParseConcat(int depth)
    {
        bool hasAny = false;
        (int Start, int End) acc = default;

        while (_pos < _pattern.Length)
        {
            char c = _pattern[_pos];
            if (c == '|' || c == ')')
                break;

            var atom = ParseQuantifiedAtom(depth);
            if (!hasAny)
            {
                acc = atom;
                hasAny = true;
            }
            else
            {
                acc = _nfa.EmitConcat(acc, atom);
            }
        }

        if (!hasAny)
        {
            int s = _nfa.NewState();
            return (s, s);
        }
        return acc;
    }

    private (int Start, int End) ParseQuantifiedAtom(int depth)
    {
        int atomStartPos = _pos;
        var atom = ParseAtom(depth);
        int atomEndPos = _pos;

        if (_pos >= _pattern.Length)
            return atom;

        char q = _pattern[_pos];
        if (q == '*')
        {
            _pos++;
            SkipLazyModifier();
            return _nfa.EmitStar(atom);
        }
        if (q == '+')
        {
            _pos++;
            SkipLazyModifier();
            return _nfa.EmitPlus(atom);
        }
        if (q == '?')
        {
            _pos++;
            SkipLazyModifier();
            return _nfa.EmitOptional(atom);
        }
        if (q == '{')
        {
            int saved = _pos;
            if (TryParseRangeQuantifier(out int minRep, out int? maxRep))
            {
                SkipLazyModifier();
                if (maxRep.HasValue && maxRep.Value < minRep)
                {
                    throw new GrammarCompilationException(
                        GrammarCompileErrorCode.SyntaxError,
                        $"Invalid regex quantifier {{{minRep},{maxRep.Value}}}: max < min.");
                }
                if (minRep > MaxRepetitionUnroll || (maxRep.HasValue && maxRep.Value > MaxRepetitionUnroll))
                {
                    throw new GrammarCompilationException(
                        GrammarCompileErrorCode.SyntaxError,
                        $"Regex quantifier exceeds safety unroll cap ({MaxRepetitionUnroll}).");
                }

                string atomSlice = _pattern[atomStartPos..atomEndPos];
                return BuildRepeatedAtom(atom, atomSlice, minRep, maxRep, depth);
            }
            _pos = saved;
        }

        return atom;
    }

    private (int Start, int End) BuildRepeatedAtom((int Start, int End) first, string atomSlice, int minRep, int? maxRep, int depth)
    {
        var pieces = new List<(int Start, int End)>();

        for (int i = 0; i < minRep; i++)
        {
            pieces.Add(i == 0 ? first : ReParseAtom(atomSlice, depth));
        }

        if (!maxRep.HasValue)
        {
            // {min,}
            var tail = minRep == 0 ? first : ReParseAtom(atomSlice, depth);
            pieces.Add(_nfa.EmitStar(tail));
        }
        else
        {
            int optCount = maxRep.Value - minRep;
            for (int i = 0; i < optCount; i++)
            {
                var optAtom = (minRep == 0 && i == 0) ? first : ReParseAtom(atomSlice, depth);
                pieces.Add(_nfa.EmitOptional(optAtom));
            }
        }

        if (pieces.Count == 0)
        {
            int s = _nfa.NewState();
            return (s, s);
        }

        var acc = pieces[0];
        for (int i = 1; i < pieces.Count; i++)
        {
            acc = _nfa.EmitConcat(acc, pieces[i]);
        }
        return acc;
    }

    private (int Start, int End) ReParseAtom(string atomSlice, int depth)
    {
        var sub = new RegexToDfaCompiler(atomSlice, _nfa, _maxDepth);
        return sub.ParseAtom(depth);
    }

    private void SkipLazyModifier()
    {
        if (_pos < _pattern.Length && _pattern[_pos] == '?')
            _pos++;
    }

    private bool TryParseRangeQuantifier(out int minRep, out int? maxRep)
    {
        minRep = 0;
        maxRep = null;
        if (_pos >= _pattern.Length || _pattern[_pos] != '{') return false;
        _pos++;

        int startNum = _pos;
        while (_pos < _pattern.Length && char.IsAsciiDigit(_pattern[_pos])) _pos++;
        if (_pos == startNum || !int.TryParse(_pattern.AsSpan(startNum, _pos - startNum), out minRep))
            return false;

        if (_pos < _pattern.Length && _pattern[_pos] == '}')
        {
            _pos++;
            maxRep = minRep;
            return true;
        }

        if (_pos >= _pattern.Length || _pattern[_pos] != ',')
            return false;
        _pos++;

        if (_pos < _pattern.Length && _pattern[_pos] == '}')
        {
            _pos++;
            maxRep = null;
            return true;
        }

        int maxStart = _pos;
        while (_pos < _pattern.Length && char.IsAsciiDigit(_pattern[_pos])) _pos++;
        if (_pos == maxStart || _pos >= _pattern.Length || _pattern[_pos] != '}' ||
            !int.TryParse(_pattern.AsSpan(maxStart, _pos - maxStart), out int parsedMax))
            return false;

        _pos++;
        maxRep = parsedMax;
        return true;
    }

    private (int Start, int End) ParseAtom(int depth)
    {
        char c = _pattern[_pos];
        if (c == '(')
        {
            _pos++;
            if (_pos + 1 < _pattern.Length && _pattern[_pos] == '?' && _pattern[_pos + 1] == ':')
            {
                _pos += 2;
            }
            else if (_pos < _pattern.Length && _pattern[_pos] == '?')
            {
                throw new GrammarCompilationException(
                    GrammarCompileErrorCode.UnsupportedKeyword,
                    "Unsupported regex group construct (lookahead/lookbehind/backreference is not supported in DFA mode).");
            }
            var inner = ParseAlternation(depth + 1);
            if (_pos >= _pattern.Length || _pattern[_pos] != ')')
            {
                throw new GrammarCompilationException(
                    GrammarCompileErrorCode.SyntaxError,
                    $"Unclosed '(' in regex '{_pattern}'.");
            }
            _pos++;
            return inner;
        }

        if (c == '[')
        {
            return ParseCharClass();
        }

        if (c == '.')
        {
            _pos++;
            Span<bool> ascii = stackalloc bool[128];
            for (int b = 0x20; b <= 0x7E; b++) ascii[b] = true;
            ascii['\t'] = true;
            return _nfa.EmitUtf8Char(ascii, allowMultiByteUtf8: true);
        }

        if (c == '\\')
        {
            return ParseEscapeAtom();
        }

        if (c == '^' || c == '$')
        {
            _pos++;
            int s = _nfa.NewState();
            return (s, s);
        }

        // Literal UTF-8 codepoint (handles surrogate pairs as well)
        if (char.IsHighSurrogate(c) && _pos + 1 < _pattern.Length && char.IsLowSurrogate(_pattern[_pos + 1]))
        {
            string pair = _pattern.Substring(_pos, 2);
            _pos += 2;
            return _nfa.EmitLiteralUtf8(pair);
        }

        _pos++;
        return _nfa.EmitLiteralUtf8(c.ToString());
    }

    private (int Start, int End) ParseEscapeAtom()
    {
        _pos++; // skip '\'
        if (_pos >= _pattern.Length)
        {
            throw new GrammarCompilationException(GrammarCompileErrorCode.SyntaxError, "Trailing backslash in regex.");
        }

        char e = _pattern[_pos++];
        Span<bool> ascii = stackalloc bool[128];
        switch (e)
        {
            case 'd':
                for (int b = '0'; b <= '9'; b++) ascii[b] = true;
                return _nfa.EmitUtf8Char(ascii, allowMultiByteUtf8: false);
            case 'D':
                for (int b = 0x20; b <= 0x7E; b++) if (b < '0' || b > '9') ascii[b] = true;
                return _nfa.EmitUtf8Char(ascii, allowMultiByteUtf8: true);
            case 'w':
                for (int b = '0'; b <= '9'; b++) ascii[b] = true;
                for (int b = 'A'; b <= 'Z'; b++) ascii[b] = true;
                for (int b = 'a'; b <= 'z'; b++) ascii[b] = true;
                ascii['_'] = true;
                return _nfa.EmitUtf8Char(ascii, allowMultiByteUtf8: false);
            case 'W':
                for (int b = 0x20; b <= 0x7E; b++)
                {
                    bool isW = (b >= '0' && b <= '9') || (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z') || b == '_';
                    if (!isW) ascii[b] = true;
                }
                return _nfa.EmitUtf8Char(ascii, allowMultiByteUtf8: true);
            case 's':
                ascii[' '] = ascii['\t'] = ascii['\r'] = ascii['\n'] = true;
                return _nfa.EmitUtf8Char(ascii, allowMultiByteUtf8: false);
            case 'S':
                for (int b = 0x21; b <= 0x7E; b++) ascii[b] = true;
                return _nfa.EmitUtf8Char(ascii, allowMultiByteUtf8: true);
            case 'n': return _nfa.EmitLiteralBytes([(byte)'\n']);
            case 'r': return _nfa.EmitLiteralBytes([(byte)'\r']);
            case 't': return _nfa.EmitLiteralBytes([(byte)'\t']);
            case 'x':
            {
                int val = ParseHexDigits(2);
                return _nfa.EmitLiteralBytes([(byte)val]);
            }
            case 'u':
            {
                int val = ParseHexDigits(4);
                return _nfa.EmitLiteralUtf8(((char)val).ToString());
            }
            default:
                return _nfa.EmitLiteralUtf8(e.ToString());
        }
    }

    private (int Start, int End) ParseCharClass()
    {
        _pos++; // skip '['
        bool negated = false;
        if (_pos < _pattern.Length && _pattern[_pos] == '^')
        {
            negated = true;
            _pos++;
        }

        Span<bool> ascii = stackalloc bool[128];
        var excludedUnicode = new HashSet<int>();
        var includedUnicode = new List<int>();
        bool first = true;

        while (_pos < _pattern.Length)
        {
            if (_pattern[_pos] == ']' && !first)
            {
                _pos++;
                if (negated)
                {
                    // Invert ASCII 0x00..0x7F and allow non-excluded multi-byte UTF-8
                    Span<bool> invAscii = stackalloc bool[128];
                    for (int b = 0; b < 128; b++) invAscii[b] = !ascii[b];
                    if (excludedUnicode.Count == 0)
                    {
                        return _nfa.EmitUtf8Char(invAscii, allowMultiByteUtf8: true);
                    }
                    return EmitNegatedClassWithUnicodeExclusions(invAscii, excludedUnicode);
                }

                var branches = new List<(int Start, int End)>(4);
                bool anyAscii = false;
                for (int b = 0; b < 128; b++)
                {
                    if (ascii[b]) { anyAscii = true; break; }
                }
                if (anyAscii)
                {
                    branches.Add(_nfa.EmitUtf8Char(ascii, allowMultiByteUtf8: false));
                }
                for (int i = 0; i < includedUnicode.Count; i++)
                {
                    branches.Add(_nfa.EmitLiteralUtf8(char.ConvertFromUtf32(includedUnicode[i])));
                }
                return _nfa.EmitUnion(branches.ToArray());
            }

            first = false;
            int cp = ReadClassElement(ref ascii, out bool wasShorthand);
            if (wasShorthand) continue;

            if (_pos + 1 < _pattern.Length && _pattern[_pos] == '-' && _pattern[_pos + 1] != ']')
            {
                _pos++; // skip '-'
                int endCp = ReadClassElement(ref ascii, out _);
                if (endCp < cp)
                {
                    throw new GrammarCompilationException(
                        GrammarCompileErrorCode.SyntaxError,
                        $"Invalid character range in regex class.");
                }
                for (int v = cp; v <= endCp && v < 128; v++) ascii[v] = true;
                for (int v = Math.Max(128, cp); v <= endCp && v <= 0xFFFF; v++)
                {
                    if (negated) excludedUnicode.Add(v);
                    else includedUnicode.Add(v);
                }
            }
            else if (cp >= 0)
            {
                if (cp < 128) ascii[cp] = true;
                else if (negated) excludedUnicode.Add(cp);
                else includedUnicode.Add(cp);
            }
        }

        throw new GrammarCompilationException(GrammarCompileErrorCode.SyntaxError, $"Unclosed '[' in regex '{_pattern}'.");
    }

    private (int Start, int End) EmitNegatedClassWithUnicodeExclusions(ReadOnlySpan<bool> invAscii, HashSet<int> excludedUnicode)
    {
        // Fast exact UTF-8 byte DFA for negated class excluding specific 2-byte UTF-8 codepoints (e.g. « U+00AB = C2 AB, » U+00BB = C2 BB)
        int s = _nfa.NewState();
        int e = _nfa.NewState();
        for (int b = 0; b < 128; b++)
        {
            if (invAscii[b]) _nfa.AddByte(s, (byte)b, e);
        }

        // Handle 2-byte UTF-8 codepoints (U+0080..U+07FF): lead = 0xC2..0xDF, cont = 0x80..0xBF
        for (int lead = 0xC2; lead <= 0xDF; lead++)
        {
            int leadState = -1;
            for (int cont = 0x80; cont <= 0xBF; cont++)
            {
                int cp = ((lead & 0x1F) << 6) | (cont & 0x3F);
                if (excludedUnicode.Contains(cp)) continue;
                if (leadState < 0)
                {
                    leadState = _nfa.NewState();
                    _nfa.AddByte(s, (byte)lead, leadState);
                }
                _nfa.AddByte(leadState, (byte)cont, e);
            }
        }

        // Allow 3-byte UTF-8 sequences (excluding any explicitly listed BMP codepoints > U+07FF)
        int e0a = _nfa.NewState();
        int e0b = _nfa.NewState();
        _nfa.AddByte(s, 0xE0, e0a);
        _nfa.AddByteRange(e0a, 0xA0, 0xBF, e0b);
        _nfa.AddByteRange(e0b, 0x80, 0xBF, e);

        int e1a = _nfa.NewState();
        int e1b = _nfa.NewState();
        _nfa.AddByteRange(s, 0xE1, 0xEC, e1a);
        _nfa.AddByteRange(s, 0xEE, 0xEF, e1a);
        _nfa.AddByteRange(e1a, 0x80, 0xBF, e1b);
        _nfa.AddByteRange(e1b, 0x80, 0xBF, e);

        return (s, e);
    }

    private int ReadClassElement(ref Span<bool> ascii, out bool wasShorthand)
    {
        wasShorthand = false;
        char c = _pattern[_pos++];
        if (c != '\\') return c;
        if (_pos >= _pattern.Length)
            throw new GrammarCompilationException(GrammarCompileErrorCode.SyntaxError, "Trailing backslash in character class.");

        char e = _pattern[_pos++];
        switch (e)
        {
            case 'd':
                for (int b = '0'; b <= '9'; b++) ascii[b] = true;
                wasShorthand = true;
                return -1;
            case 'w':
                for (int b = '0'; b <= '9'; b++) ascii[b] = true;
                for (int b = 'A'; b <= 'Z'; b++) ascii[b] = true;
                for (int b = 'a'; b <= 'z'; b++) ascii[b] = true;
                ascii['_'] = true;
                wasShorthand = true;
                return -1;
            case 's':
                ascii[' '] = ascii['\t'] = ascii['\r'] = ascii['\n'] = true;
                wasShorthand = true;
                return -1;
            case 'n': return '\n';
            case 'r': return '\r';
            case 't': return '\t';
            case 'x': return ParseHexDigits(2);
            case 'u': return ParseHexDigits(4);
            default: return e;
        }
    }

    private int ParseHexDigits(int count)
    {
        if (_pos + count > _pattern.Length)
            throw new GrammarCompilationException(GrammarCompileErrorCode.SyntaxError, $"Truncated hex escape in regex.");

        int val = 0;
        for (int i = 0; i < count; i++)
        {
            char h = _pattern[_pos++];
            int digit = h switch
            {
                >= '0' and <= '9' => h - '0',
                >= 'a' and <= 'f' => h - 'a' + 10,
                >= 'A' and <= 'F' => h - 'A' + 10,
                _ => throw new GrammarCompilationException(GrammarCompileErrorCode.SyntaxError, $"Invalid hex digit '{h}' in regex.")
            };
            val = (val << 4) | digit;
        }
        return val;
    }
}
