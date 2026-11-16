// ============================================================================
// JanusCompute
// File: MathUtilities.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Math helpers shared by the CPU reference implementations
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
namespace Janus.Compute.Samples.Kernels;

/// <summary>
/// Math helpers shared by the CPU reference implementations.
/// </summary>
public static class MathUtilities {
    /// <summary>
    /// Computes the standard normal cumulative distribution function, <c>N(x) = erfc(-x / sqrt(2)) / 2</c>.
    /// </summary>
    /// <param name="x">The value.</param>
    /// <returns>System.Double.</returns>
    public static double NormalCdf(double x) => 0.5 * Erfc(-x / Math.Sqrt(2.0));

    /// <summary>
    /// Computes the complementary error function with a fractional error below 1.2e-7
    /// (Chebyshev approximation, Numerical Recipes <c>erfcc</c>).
    /// </summary>
    /// <param name="x">The value.</param>
    /// <returns>System.Double.</returns>
    public static double Erfc(double x) {
        var z = Math.Abs(x);
        var t = 1.0 / (1.0 + 0.5 * z);
        var r = t * Math.Exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
                t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
                t * (-0.82215223 + t * 0.17087277)))))))));
        return x >= 0 ? r : 2.0 - r;
    }

    /// <summary>
    /// Counter-based PCG hash; identical to the <c>pcg_hash</c> device function used by the CUDA kernels.
    /// </summary>
    /// <param name="value">The counter.</param>
    /// <returns>System.UInt32.</returns>
    public static uint PcgHash(uint value) {
        unchecked {
            var state = value * 747796405u + 2891336453u;
            var word = ((state >> (int)((state >> 28) + 4u)) ^ state) * 277803737u;
            return (word >> 22) ^ word;
        }
    }

    /// <summary>
    /// Maps a counter to a uniform random number in (0, 1]; identical to the <c>uniform01</c> device function.
    /// </summary>
    /// <param name="value">The counter.</param>
    /// <returns>System.Single.</returns>
    public static float Uniform01(uint value) => unchecked((PcgHash(value) >> 8) + 1u) * (1.0f / 16777216.0f);
}
