// ============================================================================
// JanusCompute
// File: ResultVerifier.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Compares GPU and CPU outputs element by element for the Verify execution mode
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
/// Compares GPU and CPU outputs element by element for <see cref="ExecutionMode.Verify" />.
/// </summary>
public static class ResultVerifier {
    /// <summary>
    /// Compares two single-precision arrays.
    /// </summary>
    /// <param name="kernelName">Name of the kernel.</param>
    /// <param name="parameterName">Name of the output parameter.</param>
    /// <param name="gpu">The GPU results.</param>
    /// <param name="cpu">The CPU results.</param>
    /// <param name="tolerance">The relative tolerance.</param>
    /// <returns>The <see cref="VerificationReport" />.</returns>
    public static VerificationReport Compare(string kernelName, string parameterName, float[] gpu, float[] cpu, double tolerance) {
        return CompareCore(kernelName, parameterName, gpu.Length, cpu.Length, i => gpu[i], i => cpu[i], tolerance);
    }

    /// <summary>
    /// Compares two double-precision arrays.
    /// </summary>
    /// <param name="kernelName">Name of the kernel.</param>
    /// <param name="parameterName">Name of the output parameter.</param>
    /// <param name="gpu">The GPU results.</param>
    /// <param name="cpu">The CPU results.</param>
    /// <param name="tolerance">The relative tolerance.</param>
    /// <returns>The <see cref="VerificationReport" />.</returns>
    public static VerificationReport Compare(string kernelName, string parameterName, double[] gpu, double[] cpu, double tolerance) {
        return CompareCore(kernelName, parameterName, gpu.Length, cpu.Length, i => gpu[i], i => cpu[i], tolerance);
    }

    /// <summary>
    /// Compares two arrays of an integral type. Integers must match exactly.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="kernelName">Name of the kernel.</param>
    /// <param name="parameterName">Name of the output parameter.</param>
    /// <param name="gpu">The GPU results.</param>
    /// <param name="cpu">The CPU results.</param>
    /// <returns>The <see cref="VerificationReport" />.</returns>
    public static VerificationReport CompareExact<T>(string kernelName, string parameterName, T[] gpu, T[] cpu) where T : unmanaged, IEquatable<T> {
        if (gpu.Length != cpu.Length)
            return VerificationReport.LengthMismatch(kernelName, parameterName, gpu.Length, cpu.Length);

        var mismatches = 0;
        var first = -1;
        for (var i = 0; i < gpu.Length; i++) {
            if (!gpu[i].Equals(cpu[i])) {
                mismatches++;
                if (first < 0)
                    first = i;
            }
        }

        return new VerificationReport(kernelName, parameterName, gpu.Length, mismatches, first,
            first >= 0 ? gpu[first].ToString() : null, first >= 0 ? cpu[first].ToString() : null, 0, 0);
    }

    /// <summary>
    /// Throws a <see cref="JanusVerificationException" /> when a report contains mismatches.
    /// </summary>
    /// <param name="report">The report.</param>
    /// <exception cref="JanusVerificationException">The report contains mismatches.</exception>
    public static void ThrowIfMismatch(VerificationReport report) {
        ArgumentNullException.ThrowIfNull(report);
        JanusRuntime.WriteLog($"[Janus] {report}");
        if (!report.Passed)
            throw new JanusVerificationException(report);
    }

    /// <summary>
    /// Returns <c>true</c> when two values match within a relative tolerance. NaNs match each other.
    /// </summary>
    /// <param name="gpu">The GPU value.</param>
    /// <param name="cpu">The CPU value.</param>
    /// <param name="tolerance">The relative tolerance.</param>
    /// <returns><c>true</c> if the values match; otherwise, <c>false</c>.</returns>
    public static bool WithinTolerance(double gpu, double cpu, double tolerance) {
        if (double.IsNaN(gpu) || double.IsNaN(cpu))
            return double.IsNaN(gpu) && double.IsNaN(cpu);
        if (gpu == cpu)
            return true;

        var scale = Math.Max(1.0, Math.Max(Math.Abs(gpu), Math.Abs(cpu)));
        return Math.Abs(gpu - cpu) <= tolerance * scale;
    }

    /// <summary>
    /// Compares two floating-point sequences.
    /// </summary>
    /// <param name="kernelName">Name of the kernel.</param>
    /// <param name="parameterName">Name of the output parameter.</param>
    /// <param name="gpuLength">Length of the GPU results.</param>
    /// <param name="cpuLength">Length of the CPU results.</param>
    /// <param name="gpu">Accessor for GPU values.</param>
    /// <param name="cpu">Accessor for CPU values.</param>
    /// <param name="tolerance">The relative tolerance.</param>
    /// <returns>The <see cref="VerificationReport" />.</returns>
    private static VerificationReport CompareCore(string kernelName, string parameterName, int gpuLength, int cpuLength,
                                                  Func<int, double> gpu, Func<int, double> cpu, double tolerance) {
        if (gpuLength != cpuLength)
            return VerificationReport.LengthMismatch(kernelName, parameterName, gpuLength, cpuLength);

        var mismatches = 0;
        var first = -1;
        var maxAbsolute = 0.0;
        var maxRelative = 0.0;

        for (var i = 0; i < gpuLength; i++) {
            double g = gpu(i), c = cpu(i);
            if (!double.IsNaN(g) && !double.IsNaN(c)) {
                var absolute = Math.Abs(g - c);
                maxAbsolute = Math.Max(maxAbsolute, absolute);
                maxRelative = Math.Max(maxRelative, absolute / Math.Max(1.0, Math.Max(Math.Abs(g), Math.Abs(c))));
            }

            if (!WithinTolerance(g, c, tolerance)) {
                mismatches++;
                if (first < 0)
                    first = i;
            }
        }

        return new VerificationReport(kernelName, parameterName, gpuLength, mismatches, first,
            first >= 0 ? gpu(first).ToString("R") : null, first >= 0 ? cpu(first).ToString("R") : null, maxAbsolute, maxRelative);
    }
}
