// ============================================================================
// JanusCompute
// File: VerificationReport.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Result of comparing one GPU output with its CPU reference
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
namespace Janus.Compute;

/// <summary>
/// Result of comparing one GPU output with its CPU reference.
/// </summary>
/// <param name="KernelName">Name of the kernel.</param>
/// <param name="ParameterName">Name of the output parameter.</param>
/// <param name="Length">Number of elements compared.</param>
/// <param name="Mismatches">Number of elements outside the tolerance.</param>
/// <param name="FirstMismatchIndex">Index of the first mismatch, or -1.</param>
/// <param name="FirstGpuValue">GPU value at the first mismatch.</param>
/// <param name="FirstCpuValue">CPU value at the first mismatch.</param>
/// <param name="MaxAbsoluteError">Largest absolute difference.</param>
/// <param name="MaxRelativeError">Largest relative difference.</param>
public sealed record VerificationReport(
    string KernelName,
    string ParameterName,
    int Length,
    int Mismatches,
    int FirstMismatchIndex,
    string? FirstGpuValue,
    string? FirstCpuValue,
    double MaxAbsoluteError,
    double MaxRelativeError) {
    /// <summary>
    /// Gets a value indicating whether every element matched.
    /// </summary>
    /// <value><c>true</c> if verification passed; otherwise, <c>false</c>.</value>
    public bool Passed => Mismatches == 0;

    /// <summary>
    /// Creates a report for outputs of different lengths.
    /// </summary>
    /// <param name="kernelName">Name of the kernel.</param>
    /// <param name="parameterName">Name of the output parameter.</param>
    /// <param name="gpuLength">Length of the GPU output.</param>
    /// <param name="cpuLength">Length of the CPU output.</param>
    /// <returns>The <see cref="VerificationReport" />.</returns>
    internal static VerificationReport LengthMismatch(string kernelName, string parameterName, int gpuLength, int cpuLength) {
        return new VerificationReport(kernelName, parameterName, Math.Max(gpuLength, cpuLength), Math.Max(gpuLength, cpuLength), 0,
            $"length {gpuLength}", $"length {cpuLength}", double.PositiveInfinity, double.PositiveInfinity);
    }

    /// <summary>
    /// Returns a <see cref="string" /> that represents this instance.
    /// </summary>
    /// <returns>A <see cref="string" /> that represents this instance.</returns>
    public override string ToString() {
        return Passed
            ? $"Verify {KernelName}.{ParameterName}: {Length} elements match (max abs error {MaxAbsoluteError:G3}, max rel error {MaxRelativeError:G3})."
            : $"Verify {KernelName}.{ParameterName}: {Mismatches} of {Length} elements differ; first at [{FirstMismatchIndex}] GPU={FirstGpuValue} CPU={FirstCpuValue} (max abs error {MaxAbsoluteError:G3}, max rel error {MaxRelativeError:G3}).";
    }
}
