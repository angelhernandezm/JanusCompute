// ============================================================================
// JanusCompute
// File: SampleKernelTests.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Tests for the CPU reference implementations of the sample kernels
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
using Janus.Compute.Samples.Kernels;

namespace Janus.Compute.Testing.Samples;

/// <summary>
/// Tests for the CPU reference implementations of the sample kernels. These are the "CPU face" that the
/// GPU results are verified against, so they are checked against known values.
/// </summary>
[TestClass]
public class SampleKernelTests {
    /// <summary>
    /// The textbook Black-Scholes case must match published values.
    /// </summary>
    [TestMethod]
    public void BlackScholesCpu_TextbookCase_MatchesKnownPrices() {
        // Arrange
        float[] call = new float[1], put = new float[1];

        // Act
        OptionPricing.BlackScholesCpu([100f], [100f], [1f], call, put, 0.05f, 0.2f, 1);

        // Assert
        Assert.AreEqual(10.4506, call[0], 1e-3);
        Assert.AreEqual(5.5735, put[0], 1e-3);
    }

    /// <summary>
    /// Call and put prices must satisfy put-call parity: C - P = S - K e^(-rT).
    /// </summary>
    [TestMethod]
    public void BlackScholesCpu_RandomOptions_SatisfyPutCallParity() {
        // Arrange
        const int n = 1000;
        const float rate = 0.03f;
        var random = new Random(1);
        var spot = Enumerable.Range(0, n).Select(_ => 50f + 100f * random.NextSingle()).ToArray();
        var strike = Enumerable.Range(0, n).Select(_ => 50f + 100f * random.NextSingle()).ToArray();
        var maturity = Enumerable.Range(0, n).Select(_ => 0.1f + 3f * random.NextSingle()).ToArray();
        float[] call = new float[n], put = new float[n];

        // Act
        OptionPricing.BlackScholesCpu(spot, strike, maturity, call, put, rate, 0.25f, n);

        // Assert
        for (var i = 0; i < n; i++) {
            var parity = spot[i] - strike[i] * Math.Exp(-rate * maturity[i]);
            Assert.AreEqual(parity, call[i] - put[i], 1e-3, $"option {i}");
        }
    }

    /// <summary>
    /// The Monte Carlo price must converge to the closed-form price within four standard errors.
    /// </summary>
    [TestMethod]
    public void MonteCarloCallCpu_ManyPaths_ConvergesToBlackScholes() {
        // Arrange
        const int paths = 400_000;
        var payoffs = new float[paths];

        // Act
        OptionPricing.MonteCarloCallCpu(payoffs, 100f, 100f, 0.05f, 0.2f, 1f, 99u, paths);
        var mean = payoffs.Average(p => (double)p);
        var variance = payoffs.Sum(p => (p - mean) * (p - mean)) / (paths - 1);
        var standardError = Math.Sqrt(variance / paths);

        // Assert
        Assert.AreEqual(10.4506, mean, 4 * standardError);
    }

    /// <summary>
    /// The counter-based random numbers must be deterministic and inside (0, 1].
    /// </summary>
    [TestMethod]
    public void Uniform01_Counters_AreDeterministicAndInRange() {
        for (var i = 0u; i < 100_000u; i++) {
            var u = MathUtilities.Uniform01(i);
            Assert.IsTrue(u > 0f && u <= 1f, $"u({i}) = {u}");
        }

        Assert.AreEqual(MathUtilities.PcgHash(12345u), MathUtilities.PcgHash(12345u));
        Assert.AreNotEqual(MathUtilities.PcgHash(1u), MathUtilities.PcgHash(2u));
    }

    /// <summary>
    /// The normal CDF must match known values.
    /// </summary>
    /// <param name="x">The value.</param>
    /// <param name="expected">The expected N(x).</param>
    [TestMethod]
    [DataRow(0.0, 0.5)]
    [DataRow(1.0, 0.8413447460685429)]
    [DataRow(-1.96, 0.024997895148220435)]
    [DataRow(3.0, 0.9986501019683699)]
    public void NormalCdf_KnownValues_Match(double x, double expected) {
        // Act & Assert
        Assert.AreEqual(expected, MathUtilities.NormalCdf(x), 1e-7);
    }

    /// <summary>
    /// The matrix product must match a hand-computed result.
    /// </summary>
    [TestMethod]
    public void MatrixMultiplyCpu_SmallMatrices_MatchesHandComputation() {
        // Arrange: [1 2 3; 4 5 6] * [7 8; 9 10; 11 12] = [58 64; 139 154]
        float[] a = [1, 2, 3, 4, 5, 6];
        float[] b = [7, 8, 9, 10, 11, 12];
        var c = new float[4];

        // Act
        LinearAlgebra.MatrixMultiplyCpu(a, b, c, 2, 2, 3);

        // Assert
        CollectionAssert.AreEqual(new float[] { 58, 64, 139, 154 }, c);
    }

    /// <summary>
    /// SAXPY must update the vector in place.
    /// </summary>
    [TestMethod]
    public void SaxpyCpu_Vector_UpdatesInPlace() {
        // Arrange
        float[] y = [1, 1, 1];

        // Act
        LinearAlgebra.SaxpyCpu(2f, [0, 1, 2], y, 3);

        // Assert
        CollectionAssert.AreEqual(new float[] { 1, 3, 5 }, y);
    }
}
