// ============================================================================
// JanusCompute
// File: FormulaKernelTests.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Tests for the runtime formula-to-kernel translator, including rejection of unsafe input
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
using Janus.Compute.Samples.Formula;

namespace Janus.Compute.Testing.Samples;

/// <summary>
/// Tests for <see cref="FormulaKernel" />, including rejection of input that could inject CUDA code.
/// </summary>
[TestClass]
public class FormulaKernelTests {
    /// <summary>
    /// Formulas must evaluate with the usual precedence and right-associative powers.
    /// </summary>
    /// <param name="formula">The formula.</param>
    /// <param name="x">The value of x.</param>
    /// <param name="expected">The expected result.</param>
    [TestMethod]
    [DataRow("1 + 2 * x", 3f, 7f)]
    [DataRow("(1 + 2) * x", 3f, 9f)]
    [DataRow("2 ^ 3 ^ 2", 0f, 512f)]
    [DataRow("-x ^ 2", 3f, -9f)]
    [DataRow("(-x) ^ 2", 3f, 9f)]
    [DataRow("2 ^ -1", 0f, 0.5f)]
    [DataRow("2 * -x", 3f, -6f)]
    [DataRow("sqrt(abs(x)) + exp(0)", -16f, 5f)]
    [DataRow("x / 4 - 0.5", 6f, 1f)]
    public void Evaluate_Formula_ReturnsExpectedValue(string formula, float x, float expected) {
        // Act
        var value = new FormulaKernel(formula).Evaluate(x);

        // Assert
        Assert.AreEqual(expected, value, 1e-5f);
    }

    /// <summary>
    /// The CUDA expression must use single-precision functions and float literals.
    /// </summary>
    [TestMethod]
    public void CudaExpression_Formula_UsesSinglePrecisionFunctions() {
        // Act
        var kernel = new FormulaKernel("sin(x) ^ 2 + 3");

        // Assert
        Assert.AreEqual("(powf(sinf(x), 2.0f) + 3.0f)", kernel.CudaExpression);
        StringAssert.Contains(kernel.CudaSource, "extern \"C\" __global__ void formula(");
    }

    /// <summary>
    /// Anything outside the grammar must be rejected before CUDA source is generated.
    /// </summary>
    /// <param name="formula">The malicious or invalid formula.</param>
    [TestMethod]
    [DataRow("x); asm(\"trap;\"); (x")]
    [DataRow("system(x)")]
    [DataRow("x; output[0] = 1")]
    [DataRow("x +")]
    [DataRow("sin x")]
    [DataRow("1.2.3")]
    [DataRow("y * 2")]
    public void Constructor_InvalidOrUnsafeFormula_ThrowsFormatException(string formula) {
        // Act & Assert
        Assert.ThrowsExactly<FormatException>(() => new FormulaKernel(formula));
    }

    /// <summary>
    /// The generated kernel must compile with NVRTC.
    /// </summary>
    [TestMethod]
    public void Source_Formula_CompilesWithNvrtc() {
        if (!KernelCompiler.IsAvailable)
            Assert.Inconclusive(KernelCompiler.UnavailableReason ?? string.Empty);

        // Act
        var ptx = KernelCompiler.CompileToPtxText(new FormulaKernel("tanh(x * pi) + log(1 + x ^ 2)").Descriptor);

        // Assert
        StringAssert.Contains(ptx, ".entry formula(");
    }
}
