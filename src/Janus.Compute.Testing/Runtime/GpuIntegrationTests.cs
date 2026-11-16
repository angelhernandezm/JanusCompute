// ============================================================================
// JanusCompute
// File: GpuIntegrationTests.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     End-to-end tests that launch kernels on a real GPU (inconclusive when none is present)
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
using Janus.Compute.Samples.Kernels;
using Janus.Compute.Testing.Helpers;

namespace Janus.Compute.Testing.Runtime;

/// <summary>
/// End-to-end tests that launch kernels on a real GPU in <see cref="ExecutionMode.Verify" />, so every GPU
/// result is checked against the C# reference. Reported as inconclusive when no GPU is present.
/// </summary>
[TestClass]
[DoNotParallelize]
[TestCategory("Gpu")]
public class GpuIntegrationTests {
    /// <summary>
    /// Skips the test when no GPU is present and switches to Verify mode.
    /// </summary>
    [TestInitialize]
    public void Initialize() {
        if (!JanusRuntime.IsGpuAvailable)
            Assert.Inconclusive(JanusRuntime.GpuUnavailableReason ?? string.Empty);
        JanusRuntime.ModeOverride = ExecutionMode.Verify;
    }

    /// <summary>
    /// Resets the global mode override.
    /// </summary>
    [TestCleanup]
    public void Cleanup() => JanusRuntime.ModeOverride = null;

    /// <summary>
    /// Integer kernel results must match exactly.
    /// </summary>
    [TestMethod]
    public void AddOne_OnGpu_MatchesCpu() {
        // Arrange
        var values = Enumerable.Range(0, 100_000).ToArray();
        var result = new int[values.Length];

        // Act
        TestKernels.AddOne(values, result, values.Length);

        // Assert
        Assert.AreEqual(100_000, result[^1]);
    }

    /// <summary>
    /// Black-Scholes on the GPU must match the CPU reference.
    /// </summary>
    [TestMethod]
    public void BlackScholes_OnGpu_MatchesCpu() {
        // Arrange
        const int n = 200_000;
        var random = new Random(3);
        var spot = Enumerable.Range(0, n).Select(_ => 50f + 100f * random.NextSingle()).ToArray();
        var strike = Enumerable.Range(0, n).Select(_ => 50f + 100f * random.NextSingle()).ToArray();
        var maturity = Enumerable.Range(0, n).Select(_ => 0.25f + 2f * random.NextSingle()).ToArray();
        float[] call = new float[n], put = new float[n];

        // Act (Verify mode throws on mismatch)
        OptionPricing.BlackScholes(spot, strike, maturity, call, put, 0.05f, 0.2f, n);

        // Assert
        Assert.IsTrue(call.All(float.IsFinite));
    }

    /// <summary>
    /// Monte Carlo, SAXPY and matrix multiply on the GPU must match the CPU reference.
    /// </summary>
    [TestMethod]
    public void OtherSampleKernels_OnGpu_MatchCpu() {
        // Arrange
        const int n = 100_000;
        var x = Enumerable.Range(0, n).Select(i => (float)i).ToArray();
        var y = Enumerable.Repeat(1f, n).ToArray();
        var a = Enumerable.Range(0, 64 * 32).Select(i => (i % 7) / 7f).ToArray();
        var b = Enumerable.Range(0, 32 * 48).Select(i => (i % 5) / 5f).ToArray();

        // Act & Assert (Verify mode throws on mismatch)
        OptionPricing.MonteCarloCall(new float[n], 100f, 100f, 0.05f, 0.2f, 1f, 7u, n);
        LinearAlgebra.Saxpy(2f, x, y, n);
        LinearAlgebra.MatrixMultiply(a, b, new float[64 * 48], 64, 48, 32);
        Assert.AreEqual(2f * (n - 1) + 1f, y[^1]);
    }

    /// <summary>
    /// A formula compiled at runtime must match its CPU evaluation.
    /// </summary>
    [TestMethod]
    public void Formula_OnGpu_MatchesCpu() {
        // Arrange
        var input = Enumerable.Range(0, 50_000).Select(i => i / 100f).ToArray();

        // Act
        var (results, mode) = new FormulaKernel("sin(x) * exp(-x / 10) + 0.5 * x ^ 2").Run(input);

        // Assert
        Assert.AreEqual(ExecutionMode.Verify, mode);
        Assert.AreEqual(input.Length, results.Length);
    }
}
