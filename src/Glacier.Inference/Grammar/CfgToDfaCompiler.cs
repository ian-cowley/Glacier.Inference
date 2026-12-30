// <copyright file="CfgToDfaCompiler.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Inference.Grammar;

using System;
using System.Collections.Generic;
using System.Text;

/// <summary>
/// Compiles compact EBNF/GBNF Context-Free Grammars (including FlashCUA RIL <c>«click!x,y»</c>
/// and unified-diff headers) into exact byte-level <see cref="ByteDfa"/> instances with strict
/// recursion-depth enforcement (<c>&lt;= MaxRecursionDepth</c>) and compile timeout checks.
/// </summary>
internal static class CfgToDfaCompiler
{
    public static ByteDfa Compile(string cfgText, GrammarCompileOptions options)
    {
        if (string.IsNullOrWhiteSpace(cfgText))
        {
            throw new GrammarCompilationException(
                GrammarCompileErrorCode.InvalidArgument,
                "CFG grammar text must not be empty.");
        }

        var rules = ParseRules(cfgText);
        if (rules.Count == 0)
        {
            throw new GrammarCompilationException(
                GrammarCompileErrorCode.SyntaxError,
                "CFG grammar contains no production rules.");
        }

        string rootName = rules.ContainsKey("root") ? "root" : FirstRuleName(cfgText);
        if (!rules.ContainsKey(rootName))
        {
            throw new GrammarCompilationException(
                GrammarCompileErrorCode.SyntaxError,
                $"CFG root rule '{rootName}' not found.");
        }

        var nfa = new ByteNfaBuilder(options.CompileTimeoutMs);
        var frag = EmitRule(rootName, rules, nfa, options.MaxRecursionDepth, depth: 0);
        return nfa.CompileToDfa(frag.Start, frag.End);
    }

    private static string FirstRuleName(string cfgText)
    {
        foreach (string rawLine in cfgText.Split('\n'))
        {
            string line = rawLine.Trim();
            if (line.Length == 0 || line.StartsWith('#')) continue;
            int idx = line.IndexOf("::=", StringComparison.Ordinal);
            if (idx > 0) return line[..idx].Trim();
        }
        return "root";
    }

    private static Dictionary<string, string> ParseRules(string cfgText)
    {
        var rules = new Dictionary<string, string>(StringComparer.Ordinal);
        string? currentName = null;
        var currentBody = new StringBuilder();

        void Flush()
        {
            if (currentName != null)
            {
                rules[currentName] = currentBody.ToString().Trim();
                currentName = null;
                currentBody.Clear();
            }
        }

        foreach (string rawLine in cfgText.Split('\n'))
        {
            string line = rawLine.Trim();
            if (line.Length == 0 || line.StartsWith('#')) continue;

            int sep = FindRuleSeparatorOutsideQuotes(line);
            if (sep > 0)
            {
                Flush();
                currentName = line[..sep].Trim();
                currentBody.Append(line[(sep + 3)..].Trim());
            }
            else if (currentName != null)
            {
                currentBody.Append(' ').Append(line);
            }
            else
            {
                throw new GrammarCompilationException(
                    GrammarCompileErrorCode.SyntaxError,
                    $"Invalid CFG rule line: '{line}'. Expected 'name ::= expression'.");
            }
        }

        Flush();
        return rules;
    }

    private static int FindRuleSeparatorOutsideQuotes(string line)
    {
        bool inQuote = false;
        bool inRegex = false;
        for (int i = 0; i + 2 < line.Length; i++)
        {
            char c = line[i];
            if (c == '\\' && (inQuote || inRegex)) { i++; continue; }
            if (c == '"' && !inRegex) { inQuote = !inQuote; continue; }
            if (c == '/' && !inQuote) { inRegex = !inRegex; continue; }
            if (!inQuote && !inRegex && c == ':' && line[i + 1] == ':' && line[i + 2] == '=')
                return i;
        }
        return -1;
    }

    private static (int Start, int End) EmitRule(
        string name,
        Dictionary<string, string> rules,
        ByteNfaBuilder nfa,
        int maxDepth,
        int depth)
    {
        nfa.CheckTimeout();
        if (depth > maxDepth)
        {
            throw new GrammarCompilationException(
                GrammarCompileErrorCode.RecursionDepthExceeded,
                $"CFG recursion depth exceeded maximum allowed cap ({maxDepth}) while expanding rule '{name}'.");
        }

        if (!rules.TryGetValue(name, out string? expr))
        {
            throw new GrammarCompilationException(
                GrammarCompileErrorCode.SyntaxError,
                $"CFG references undefined non-terminal '{name}'.");
        }

        var parser = new ExprParser(expr, rules, nfa, maxDepth, depth);
        var frag = parser.ParseAlternation();
        parser.SkipWs();
        if (!parser.IsAtEnd)
        {
            throw new GrammarCompilationException(
                GrammarCompileErrorCode.SyntaxError,
                $"Unexpected token in CFG rule '{name}' near '{expr[parser.Pos..]}'.");
        }
        return frag;
    }

    private sealed class ExprParser
    {
        private readonly string _src;
        private readonly Dictionary<string, string> _rules;
        private readonly ByteNfaBuilder _nfa;
        private readonly int _maxDepth;
        private readonly int _depth;
        private int _pos;

        public int Pos => _pos;
        public bool IsAtEnd => _pos >= _src.Length;

        public ExprParser(string src, Dictionary<string, string> rules, ByteNfaBuilder nfa, int maxDepth, int depth)
        {
            _src = src;
            _rules = rules;
            _nfa = nfa;
            _maxDepth = maxDepth;
            _depth = depth;
        }

        public void SkipWs()
        {
            while (_pos < _src.Length && char.IsWhiteSpace(_src[_pos])) _pos++;
        }

        public (int Start, int End) ParseAlternation()
        {
            var branches = new List<(int Start, int End)>(4) { ParseSequence() };
            while (true)
            {
                SkipWs();
                if (_pos < _src.Length && _src[_pos] == '|')
                {
                    _pos++;
                    branches.Add(ParseSequence());
                }
                else
                {
                    break;
                }
            }
            return branches.Count == 1 ? branches[0] : _nfa.EmitUnion(branches.ToArray());
        }

        private (int Start, int End) ParseSequence()
        {
            bool hasAny = false;
            (int Start, int End) acc = default;

            while (true)
            {
                SkipWs();
                if (_pos >= _src.Length || _src[_pos] == '|' || _src[_pos] == ')')
                    break;

                var item = ParseQuantifiedTerm();
                if (!hasAny)
                {
                    acc = item;
                    hasAny = true;
                }
                else
                {
                    acc = _nfa.EmitConcat(acc, item);
                }
            }

            if (!hasAny)
            {
                int s = _nfa.NewState();
                return (s, s);
            }
            return acc;
        }

        private (int Start, int End) ParseQuantifiedTerm()
        {
            var term = ParseTerm();
            if (_pos < _src.Length)
            {
                char q = _src[_pos];
                if (q == '*') { _pos++; return _nfa.EmitStar(term); }
                if (q == '+') { _pos++; return _nfa.EmitPlus(term); }
                if (q == '?') { _pos++; return _nfa.EmitOptional(term); }
            }
            return term;
        }

        private (int Start, int End) ParseTerm()
        {
            SkipWs();
            if (_pos >= _src.Length)
                throw new GrammarCompilationException(GrammarCompileErrorCode.SyntaxError, "Unexpected end of CFG expression.");

            char c = _src[_pos];
            if (c == '(')
            {
                _pos++;
                var inner = ParseAlternation();
                SkipWs();
                if (_pos >= _src.Length || _src[_pos] != ')')
                    throw new GrammarCompilationException(GrammarCompileErrorCode.SyntaxError, "Unclosed '(' in CFG rule.");
                _pos++;
                return inner;
            }

            if (c == '"')
            {
                return ParseStringLiteral();
            }

            if (c == '/')
            {
                return ParseRegexLiteral();
            }

            if (c == '[')
            {
                int start = _pos;
                _pos++;
                while (_pos < _src.Length)
                {
                    if (_src[_pos] == '\\' && _pos + 1 < _src.Length) { _pos += 2; continue; }
                    if (_src[_pos] == ']') { _pos++; break; }
                    _pos++;
                }
                string charClass = _src[start.._pos];
                return RegexToDfaCompiler.EmitIntoNfa(charClass, _nfa, _maxDepth);
            }

            if (char.IsLetter(c) || c == '_')
            {
                int start = _pos;
                while (_pos < _src.Length && (char.IsLetterOrDigit(_src[_pos]) || _src[_pos] == '_' || _src[_pos] == '-'))
                    _pos++;
                string ident = _src[start.._pos];
                return EmitRule(ident, _rules, _nfa, _maxDepth, _depth + 1);
            }

            throw new GrammarCompilationException(
                GrammarCompileErrorCode.SyntaxError,
                $"Unexpected character '{c}' in CFG expression '{_src}'.");
        }

        private (int Start, int End) ParseStringLiteral()
        {
            _pos++; // skip '"'
            var sb = new StringBuilder();
            while (_pos < _src.Length)
            {
                char c = _src[_pos++];
                if (c == '"')
                {
                    return _nfa.EmitLiteralUtf8(sb.ToString());
                }
                if (c == '\\')
                {
                    if (_pos >= _src.Length)
                        throw new GrammarCompilationException(GrammarCompileErrorCode.SyntaxError, "Unterminated escape in CFG literal.");
                    char e = _src[_pos++];
                    sb.Append(e switch
                    {
                        'n' => '\n',
                        'r' => '\r',
                        't' => '\t',
                        '"' => '"',
                        '\\' => '\\',
                        _ => e
                    });
                }
                else
                {
                    sb.Append(c);
                }
            }
            throw new GrammarCompilationException(GrammarCompileErrorCode.SyntaxError, "Unterminated string literal in CFG.");
        }

        private (int Start, int End) ParseRegexLiteral()
        {
            _pos++; // skip '/'
            var sb = new StringBuilder();
            while (_pos < _src.Length)
            {
                char c = _src[_pos++];
                if (c == '/')
                {
                    return RegexToDfaCompiler.EmitIntoNfa(sb.ToString(), _nfa, _maxDepth);
                }
                if (c == '\\' && _pos < _src.Length)
                {
                    char next = _src[_pos++];
                    if (next == '/')
                        sb.Append('/');
                    else
                    {
                        sb.Append('\\');
                        sb.Append(next);
                    }
                }
                else
                {
                    sb.Append(c);
                }
            }
            throw new GrammarCompilationException(GrammarCompileErrorCode.SyntaxError, "Unterminated regex literal '/.../' in CFG.");
        }
    }
}
