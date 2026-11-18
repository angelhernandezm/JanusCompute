// ============================================================================
// JanusCompute
// File: FormulaKernel.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Turns a user-typed formula in x into a CUDA kernel string and a matching CPU evaluator
//     Only a whitelisted grammar is accepted, so user input can never inject arbitrary CUDA code
//
// License: MIT
// ============================================================================
//
// MIT License
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
// ============================================================================
using System.Globalization;

namespace Janus.Compute.Samples.Formula;

/// <summary>
/// Turns a formula in <c>x</c> (for example <c>sin(x) * exp(-x / 10) + x ^ 2</c>) into a CUDA kernel and an
/// OpenCL kernel that are compiled at runtime, plus a C# evaluator used as the CPU fallback and verification reference.
/// </summary>
/// <remarks>
/// The formula is parsed against a small whitelisted grammar and the kernel source is generated from the
/// parse tree, never by pasting user text into the kernel. That keeps runtime compilation safe to expose
/// to end users. Grammar:
/// <code>
/// expr   := term (('+' | '-') term)*
/// term   := unary (('*' | '/') unary)*
/// unary  := '-' unary | power
/// power  := atom ('^' unary)?
/// atom   := number | 'x' | 'pi' | function '(' expr ')' | '(' expr ')'
/// </code>
/// </remarks>
public sealed class FormulaKernel {
    /// <summary>
    /// Supported functions: name, CUDA single-precision equivalent, OpenCL C equivalent and C# implementation.
    /// </summary>
    private static readonly Dictionary<string, (string Cuda, string OpenCl, Func<float, float> Cpu)> Functions = new(StringComparer.Ordinal) {
        ["sin"] = ("sinf", "sin", MathF.Sin),
        ["cos"] = ("cosf", "cos", MathF.Cos),
        ["tan"] = ("tanf", "tan", MathF.Tan),
        ["exp"] = ("expf", "exp", MathF.Exp),
        ["log"] = ("logf", "log", MathF.Log),
        ["sqrt"] = ("sqrtf", "sqrt", MathF.Sqrt),
        ["abs"] = ("fabsf", "fabs", MathF.Abs),
        ["tanh"] = ("tanhf", "tanh", MathF.Tanh)
    };

    /// <summary>
    /// The parsed expression.
    /// </summary>
    private readonly Node _root;

    /// <summary>
    /// Initializes a new instance of the <see cref="FormulaKernel" /> class.
    /// </summary>
    /// <param name="formula">The formula in <c>x</c>.</param>
    /// <exception cref="System.FormatException">The formula is not valid.</exception>
    public FormulaKernel(string formula) {
        ArgumentException.ThrowIfNullOrWhiteSpace(formula);
        Formula = formula;
        _root = new Parser(formula).ParseFormula();
        CudaExpression = _root.ToSource(openCl: false);
        OpenClExpression = _root.ToSource(openCl: true);
        CudaSource = $$"""
            extern "C" __global__ void formula(const float* input, float* output, int n) {
                int i = blockIdx.x * blockDim.x + threadIdx.x;
                if (i >= n) return;
                float x = input[i];
                output[i] = {{CudaExpression}};
            }
            """;
        OpenClSource = $$"""
            __kernel void formula(__global const float* input, __global float* output, int n) {
                int i = get_global_id(0);
                if (i >= n) return;
                float x = input[i];
                output[i] = {{OpenClExpression}};
            }
            """;
        Descriptor = new KernelDescriptor($"Formula[{formula}]", "formula", CudaSource, openClSource: OpenClSource);
    }

    /// <summary>
    /// Gets the formula as typed.
    /// </summary>
    /// <value>The formula.</value>
    public string Formula { get; }

    /// <summary>
    /// Gets the CUDA C++ expression generated from the formula.
    /// </summary>
    /// <value>The CUDA expression.</value>
    public string CudaExpression { get; }

    /// <summary>
    /// Gets the OpenCL C expression generated from the formula.
    /// </summary>
    /// <value>The OpenCL expression.</value>
    public string OpenClExpression { get; }

    /// <summary>
    /// Gets the complete CUDA C++ kernel source.
    /// </summary>
    /// <value>The CUDA source.</value>
    public string CudaSource { get; }

    /// <summary>
    /// Gets the complete OpenCL C kernel source.
    /// </summary>
    /// <value>The OpenCL source.</value>
    public string OpenClSource { get; }

    /// <summary>
    /// Gets the kernel descriptor used to compile the sources.
    /// </summary>
    /// <value>The descriptor.</value>
    public KernelDescriptor Descriptor { get; }

    /// <summary>
    /// Evaluates the formula for every input on the GPU when available, otherwise on the CPU.
    /// In <see cref="ExecutionMode.Verify" /> both run and the results are compared.
    /// </summary>
    /// <param name="input">The values of <c>x</c>.</param>
    /// <param name="requested">The requested execution mode.</param>
    /// <returns>The results, and the mode that was used.</returns>
    public (float[] Results, ExecutionMode Mode) Run(float[] input, ExecutionMode requested = ExecutionMode.Auto) {
        ArgumentNullException.ThrowIfNull(input);
        var output = new float[input.Length];
        var mode = JanusRuntime.ResolveMode(Descriptor, requested, input.Length, 0);

        if (mode == ExecutionMode.Cpu) {
            EvaluateCpu(input, output);
            return (output, mode);
        }

        var kernel = JanusRuntime.GetKernel(Descriptor);
        kernel.Launch(input.Length, new KernelArguments(3).AddInput(input).AddOutput(output).AddScalar(input.Length));

        if (mode == ExecutionMode.Verify) {
            var reference = new float[input.Length];
            EvaluateCpu(input, reference);
            ResultVerifier.ThrowIfMismatch(ResultVerifier.Compare(Descriptor.Name, "output", output, reference, 1e-4));
        }

        return (output, mode);
    }

    /// <summary>
    /// Evaluates the formula on the CPU.
    /// </summary>
    /// <param name="input">The values of <c>x</c>.</param>
    /// <param name="output">Receives the results.</param>
    public void EvaluateCpu(float[] input, float[] output) {
        Parallel.For(0, input.Length, i => output[i] = _root.Evaluate(input[i]));
    }

    /// <summary>
    /// Evaluates the formula for a single value of <c>x</c> on the CPU.
    /// </summary>
    /// <param name="x">The value of <c>x</c>.</param>
    /// <returns>System.Single.</returns>
    public float Evaluate(float x) => _root.Evaluate(x);

    /// <summary>
    /// A node of the parsed expression.
    /// </summary>
    private abstract class Node {
        /// <summary>
        /// Evaluates the node on the CPU.
        /// </summary>
        /// <param name="x">The value of <c>x</c>.</param>
        /// <returns>System.Single.</returns>
        public abstract float Evaluate(float x);

        /// <summary>
        /// Converts the node to a CUDA C++ or OpenCL C expression.
        /// </summary>
        /// <param name="openCl"><c>true</c> for OpenCL C; <c>false</c> for CUDA C++.</param>
        /// <returns>System.String.</returns>
        public abstract string ToSource(bool openCl);
    }

    /// <summary>
    /// A numeric literal.
    /// </summary>
    /// <param name="value">The value.</param>
    private sealed class NumberNode(float value) : Node {
        /// <inheritdoc />
        public override float Evaluate(float x) => value;

        /// <inheritdoc />
        public override string ToSource(bool openCl) => value.ToString("R", CultureInfo.InvariantCulture) switch {
            var s when s.Contains('E') || s.Contains('.') => s + "f",
            var s => s + ".0f"
        };
    }

    /// <summary>
    /// The variable <c>x</c>.
    /// </summary>
    private sealed class VariableNode : Node {
        /// <inheritdoc />
        public override float Evaluate(float x) => x;

        /// <inheritdoc />
        public override string ToSource(bool openCl) => "x";
    }

    /// <summary>
    /// Unary negation.
    /// </summary>
    /// <param name="operand">The operand.</param>
    private sealed class NegateNode(Node operand) : Node {
        /// <inheritdoc />
        public override float Evaluate(float x) => -operand.Evaluate(x);

        /// <inheritdoc />
        public override string ToSource(bool openCl) => $"(-{operand.ToSource(openCl)})";
    }

    /// <summary>
    /// A binary operator.
    /// </summary>
    /// <param name="op">The operator character.</param>
    /// <param name="left">The left operand.</param>
    /// <param name="right">The right operand.</param>
    private sealed class BinaryNode(char op, Node left, Node right) : Node {
        /// <inheritdoc />
        public override float Evaluate(float x) {
            float l = left.Evaluate(x), r = right.Evaluate(x);
            return op switch {
                '+' => l + r,
                '-' => l - r,
                '*' => l * r,
                '/' => l / r,
                _ => MathF.Pow(l, r)
            };
        }

        /// <inheritdoc />
        public override string ToSource(bool openCl) => op == '^'
            ? $"{(openCl ? "pow" : "powf")}({left.ToSource(openCl)}, {right.ToSource(openCl)})"
            : $"({left.ToSource(openCl)} {op} {right.ToSource(openCl)})";
    }

    /// <summary>
    /// A call to a whitelisted function.
    /// </summary>
    /// <param name="name">The function name.</param>
    /// <param name="argument">The argument.</param>
    private sealed class CallNode(string name, Node argument) : Node {
        /// <inheritdoc />
        public override float Evaluate(float x) => Functions[name].Cpu(argument.Evaluate(x));

        /// <inheritdoc />
        public override string ToSource(bool openCl) => $"{(openCl ? Functions[name].OpenCl : Functions[name].Cuda)}({argument.ToSource(openCl)})";
    }

    /// <summary>
    /// Recursive-descent parser for the formula grammar.
    /// </summary>
    /// <param name="text">The formula text.</param>
    private sealed class Parser(string text) {
        /// <summary>
        /// The current position in <c>text</c>.
        /// </summary>
        private int _position;

        /// <summary>
        /// Parses the whole formula.
        /// </summary>
        /// <returns>The root <see cref="Node" />.</returns>
        /// <exception cref="System.FormatException">The formula is not valid.</exception>
        public Node ParseFormula() {
            var node = ParseExpression();
            SkipWhitespace();
            if (_position != text.Length)
                throw Error($"unexpected '{text[_position]}'");
            return node;
        }

        /// <summary>
        /// Parses <c>term (('+' | '-') term)*</c>.
        /// </summary>
        /// <returns>The <see cref="Node" />.</returns>
        private Node ParseExpression() {
            var node = ParseTerm();
            while (TryConsume('+', '-', out var op))
                node = new BinaryNode(op, node, ParseTerm());
            return node;
        }

        /// <summary>
        /// Parses <c>unary (('*' | '/') unary)*</c>.
        /// </summary>
        /// <returns>The <see cref="Node" />.</returns>
        private Node ParseTerm() {
            var node = ParseUnary();
            while (TryConsume('*', '/', out var op))
                node = new BinaryNode(op, node, ParseUnary());
            return node;
        }

        /// <summary>
        /// Parses <c>'-' unary | power</c>. Negation binds looser than <c>^</c>, so <c>-x ^ 2</c> is <c>-(x ^ 2)</c>.
        /// </summary>
        /// <returns>The <see cref="Node" />.</returns>
        private Node ParseUnary() {
            return TryConsume('-', '-', out _) ? new NegateNode(ParseUnary()) : ParsePower();
        }

        /// <summary>
        /// Parses <c>atom ('^' unary)?</c>. Right-associative, so <c>2 ^ 3 ^ 2</c> is <c>2 ^ (3 ^ 2)</c>.
        /// </summary>
        /// <returns>The <see cref="Node" />.</returns>
        private Node ParsePower() {
            var node = ParseAtom();
            return TryConsume('^', '^', out _) ? new BinaryNode('^', node, ParseUnary()) : node;
        }

        /// <summary>
        /// Parses a number, <c>x</c>, <c>pi</c>, a function call or a parenthesized expression.
        /// </summary>
        /// <returns>The <see cref="Node" />.</returns>
        /// <exception cref="System.FormatException">The input is not a valid atom.</exception>
        private Node ParseAtom() {
            SkipWhitespace();
            if (_position >= text.Length)
                throw Error("unexpected end of formula");

            var c = text[_position];

            if (c == '(') {
                _position++;
                var inner = ParseExpression();
                Expect(')');
                return inner;
            }

            if (char.IsDigit(c) || c == '.') {
                var start = _position;
                while (_position < text.Length && (char.IsDigit(text[_position]) || text[_position] == '.'))
                    _position++;
                if (!float.TryParse(text.AsSpan(start, _position - start), NumberStyles.Float, CultureInfo.InvariantCulture, out var value))
                    throw Error($"invalid number '{text[start.._position]}'");
                return new NumberNode(value);
            }

            if (char.IsLetter(c)) {
                var start = _position;
                while (_position < text.Length && char.IsLetter(text[_position]))
                    _position++;
                var name = text[start.._position];

                if (name == "x")
                    return new VariableNode();
                if (name == "pi")
                    return new NumberNode(MathF.PI);
                if (!Functions.ContainsKey(name))
                    throw Error($"unknown identifier '{name}' (allowed: x, pi, {string.Join(", ", Functions.Keys)})");

                Expect('(');
                var argument = ParseExpression();
                Expect(')');
                return new CallNode(name, argument);
            }

            throw Error($"unexpected '{c}'");
        }

        /// <summary>
        /// Consumes one of two operator characters if it is next.
        /// </summary>
        /// <param name="first">The first accepted character.</param>
        /// <param name="second">The second accepted character.</param>
        /// <param name="op">The consumed character.</param>
        /// <returns><c>true</c> if a character was consumed; otherwise, <c>false</c>.</returns>
        private bool TryConsume(char first, char second, out char op) {
            SkipWhitespace();
            if (_position < text.Length && (text[_position] == first || text[_position] == second)) {
                op = text[_position++];
                return true;
            }

            op = '\0';
            return false;
        }

        /// <summary>
        /// Consumes an expected character.
        /// </summary>
        /// <param name="expected">The expected character.</param>
        /// <exception cref="System.FormatException">The character is not next.</exception>
        private void Expect(char expected) {
            SkipWhitespace();
            if (_position >= text.Length || text[_position] != expected)
                throw Error($"expected '{expected}'");
            _position++;
        }

        /// <summary>
        /// Skips whitespace.
        /// </summary>
        private void SkipWhitespace() {
            while (_position < text.Length && char.IsWhiteSpace(text[_position]))
                _position++;
        }

        /// <summary>
        /// Creates a parse error.
        /// </summary>
        /// <param name="message">The message.</param>
        /// <returns>The <see cref="FormatException" />.</returns>
        private FormatException Error(string message) => new($"Invalid formula at position {_position}: {message}.");
    }
}
