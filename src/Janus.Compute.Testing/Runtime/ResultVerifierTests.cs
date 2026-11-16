// ============================================================================
// JanusCompute
// File: ResultVerifierTests.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Tests for GPU/CPU result verification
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
namespace Janus.Compute.Testing.Runtime;

/// <summary>
/// Tests for <see cref="ResultVerifier" />.
/// </summary>
[TestClass]
public class ResultVerifierTests {
    /// <summary>
    /// Values within the relative tolerance must match.
    /// </summary>
    /// <param name="gpu">The GPU value.</param>
    /// <param name="cpu">The CPU value.</param>
    /// <param name="expected">Whether the values should match.</param>
    [TestMethod]
    [DataRow(1000.0, 1000.05, true)]
    [DataRow(1000.0, 1000.2, false)]
    [DataRow(0.0, 0.00005, true)]
    [DataRow(0.0, 0.001, false)]
    [DataRow(double.NaN, double.NaN, true)]
    [DataRow(double.NaN, 1.0, false)]
    [DataRow(double.PositiveInfinity, double.PositiveInfinity, true)]
    public void WithinTolerance_Values_MatchAsExpected(double gpu, double cpu, bool expected) {
        // Act
        var result = ResultVerifier.WithinTolerance(gpu, cpu, 1e-4);

        // Assert
        Assert.AreEqual(expected, result);
    }

    /// <summary>
    /// A mismatch must be reported with its first index and throw.
    /// </summary>
    [TestMethod]
    public void Compare_Mismatch_ReportsFirstIndexAndThrows() {
        // Arrange
        float[] gpu = [1f, 2f, 3.5f, 4f];
        float[] cpu = [1f, 2f, 3f, 5f];

        // Act
        var report = ResultVerifier.Compare("K", "out", gpu, cpu, 1e-4);

        // Assert
        Assert.IsFalse(report.Passed);
        Assert.AreEqual(2, report.Mismatches);
        Assert.AreEqual(2, report.FirstMismatchIndex);
        Assert.AreEqual(1.0, report.MaxAbsoluteError, 1e-9);
        Assert.ThrowsExactly<JanusVerificationException>(() => ResultVerifier.ThrowIfMismatch(report));
    }

    /// <summary>
    /// Matching arrays must pass.
    /// </summary>
    [TestMethod]
    public void Compare_Matching_Passes() {
        // Arrange
        double[] values = [1.0, -2.0, 1e10];

        // Act
        var report = ResultVerifier.Compare("K", "out", values, (double[])values.Clone(), 1e-6);

        // Assert
        Assert.IsTrue(report.Passed);
        ResultVerifier.ThrowIfMismatch(report);
    }

    /// <summary>
    /// Arrays of different lengths must fail.
    /// </summary>
    [TestMethod]
    public void Compare_DifferentLengths_Fails() {
        // Act
        var report = ResultVerifier.Compare("K", "out", new float[3], new float[4], 1e-4);

        // Assert
        Assert.IsFalse(report.Passed);
    }

    /// <summary>
    /// Integer outputs must match exactly.
    /// </summary>
    [TestMethod]
    public void CompareExact_OffByOne_Fails() {
        // Act
        var report = ResultVerifier.CompareExact("K", "out", new[] { 1, 2, 3 }, new[] { 1, 2, 4 });

        // Assert
        Assert.AreEqual(1, report.Mismatches);
        Assert.AreEqual(2, report.FirstMismatchIndex);
    }
}
