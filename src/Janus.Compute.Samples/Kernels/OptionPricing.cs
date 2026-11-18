// ============================================================================
// JanusCompute
// File: OptionPricing.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Option pricing kernels: Black-Scholes (from a .cu file) and Monte Carlo (inline source)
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
/// Option pricing kernels. Each kernel has GPU faces (CUDA C++ for NVIDIA, OpenCL C for Intel and other GPUs)
/// and a CPU face (the C# reference method).
/// </summary>
public static partial class OptionPricing {
    /// <summary>
    /// Prices European call and put options with the Black-Scholes formula, one option per GPU thread.
    /// The CUDA and OpenCL sources live in <c>Kernels/BlackScholes.cu</c> and <c>Kernels/BlackScholes.cl</c>
    /// and are embedded at compile time.
    /// </summary>
    /// <param name="spot">The spot (underlying) prices.</param>
    /// <param name="strike">The strike (exercise) prices.</param>
    /// <param name="maturity">The times to maturity, in years.</param>
    /// <param name="call">Receives the call prices.</param>
    /// <param name="put">Receives the put prices.</param>
    /// <param name="rate">The continuously compounded risk-free rate.</param>
    /// <param name="volatility">The annualized volatility.</param>
    /// <param name="count">The number of options.</param>
    [JanusKernel(EntryPoint = "black_scholes", SourceFile = "Kernels/BlackScholes.cu", OpenClSourceFile = "Kernels/BlackScholes.cl",
                 LaunchSize = nameof(count), MinimumGpuWorkItems = 10_000)]
    public static partial void BlackScholes(float[] spot, float[] strike, float[] maturity,
                                            [Output] float[] call, [Output] float[] put,
                                            float rate, float volatility, int count);

    /// <summary>
    /// CPU reference implementation of <see cref="BlackScholes" />.
    /// </summary>
    /// <param name="spot">The spot (underlying) prices.</param>
    /// <param name="strike">The strike (exercise) prices.</param>
    /// <param name="maturity">The times to maturity, in years.</param>
    /// <param name="call">Receives the call prices.</param>
    /// <param name="put">Receives the put prices.</param>
    /// <param name="rate">The continuously compounded risk-free rate.</param>
    /// <param name="volatility">The annualized volatility.</param>
    /// <param name="count">The number of options.</param>
    internal static void BlackScholesCpu(float[] spot, float[] strike, float[] maturity,
                                         float[] call, float[] put,
                                         float rate, float volatility, int count) {
        Parallel.For(0, count, i => {
            double s = spot[i], k = strike[i], t = maturity[i];
            var sqrtT = Math.Sqrt(t);
            var d1 = (Math.Log(s / k) + (rate + 0.5 * volatility * volatility) * t) / (volatility * sqrtT);
            var d2 = d1 - volatility * sqrtT;
            var discountedStrike = k * Math.Exp(-rate * t);

            call[i] = (float)(s * MathUtilities.NormalCdf(d1) - discountedStrike * MathUtilities.NormalCdf(d2));
            put[i] = (float)(discountedStrike * MathUtilities.NormalCdf(-d2) - s * MathUtilities.NormalCdf(-d1));
        });
    }

    /// <summary>
    /// Simulates one terminal price per GPU thread under geometric Brownian motion and returns each
    /// discounted European call payoff. The average of the payoffs is the Monte Carlo option price.
    /// </summary>
    /// <param name="payoffs">Receives the discounted payoff of each simulated path.</param>
    /// <param name="spot">The spot price.</param>
    /// <param name="strike">The strike price.</param>
    /// <param name="rate">The continuously compounded risk-free rate.</param>
    /// <param name="volatility">The annualized volatility.</param>
    /// <param name="maturity">The time to maturity, in years.</param>
    /// <param name="seed">The random seed.</param>
    /// <param name="paths">The number of paths.</param>
    [JanusKernel(EntryPoint = "monte_carlo_call", Tolerance = 1e-3, Source = """
        // Counter-based PCG hash: every thread derives its random numbers from its own index,
        // so the GPU and the C# reference produce the same paths and can be verified.
        __device__ unsigned int pcg_hash(unsigned int v) {
            unsigned int state = v * 747796405u + 2891336453u;
            unsigned int word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
            return (word >> 22u) ^ word;
        }

        __device__ float uniform01(unsigned int v) {
            return ((pcg_hash(v) >> 8) + 1u) * (1.0f / 16777216.0f);   // (0, 1]
        }

        extern "C" __global__ void monte_carlo_call(float* payoffs, float spot, float strike, float rate,
                                                    float volatility, float maturity, unsigned int seed, int paths) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= paths) return;

            unsigned int counter = seed ^ (2u * (unsigned int)i);
            float u1 = uniform01(counter);
            float u2 = uniform01(counter + 1u);
            float z = sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);   // Box-Muller

            float drift = (rate - 0.5f * volatility * volatility) * maturity;
            float terminal = spot * expf(drift + volatility * sqrtf(maturity) * z);
            payoffs[i] = expf(-rate * maturity) * fmaxf(terminal - strike, 0.0f);
        }
        """, OpenClSource = """
        uint pcg_hash(uint v) {
            uint state = v * 747796405u + 2891336453u;
            uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
            return (word >> 22u) ^ word;
        }

        float uniform01(uint v) {
            return ((pcg_hash(v) >> 8) + 1u) * (1.0f / 16777216.0f);   // (0, 1]
        }

        __kernel void monte_carlo_call(__global float* payoffs, float spot, float strike, float rate,
                                       float volatility, float maturity, uint seed, int paths) {
            int i = get_global_id(0);
            if (i >= paths) return;

            uint counter = seed ^ (2u * (uint)i);
            float u1 = uniform01(counter);
            float u2 = uniform01(counter + 1u);
            float z = sqrt(-2.0f * log(u1)) * cos(6.28318530718f * u2);   // Box-Muller

            float drift = (rate - 0.5f * volatility * volatility) * maturity;
            float terminal = spot * exp(drift + volatility * sqrt(maturity) * z);
            payoffs[i] = exp(-rate * maturity) * fmax(terminal - strike, 0.0f);
        }
        """)]
    public static partial void MonteCarloCall([Output] float[] payoffs, float spot, float strike, float rate,
                                              float volatility, float maturity, uint seed, int paths);

    /// <summary>
    /// CPU reference implementation of <see cref="MonteCarloCall" />. Uses the same counter-based random
    /// numbers as the CUDA kernel.
    /// </summary>
    /// <param name="payoffs">Receives the discounted payoff of each simulated path.</param>
    /// <param name="spot">The spot price.</param>
    /// <param name="strike">The strike price.</param>
    /// <param name="rate">The continuously compounded risk-free rate.</param>
    /// <param name="volatility">The annualized volatility.</param>
    /// <param name="maturity">The time to maturity, in years.</param>
    /// <param name="seed">The random seed.</param>
    /// <param name="paths">The number of paths.</param>
    internal static void MonteCarloCallCpu(float[] payoffs, float spot, float strike, float rate,
                                           float volatility, float maturity, uint seed, int paths) {
        var drift = (rate - 0.5f * volatility * volatility) * maturity;
        var diffusion = volatility * MathF.Sqrt(maturity);
        var discount = MathF.Exp(-rate * maturity);

        Parallel.For(0, paths, i => {
            var counter = seed ^ unchecked(2u * (uint)i);
            var u1 = MathUtilities.Uniform01(counter);
            var u2 = MathUtilities.Uniform01(unchecked(counter + 1u));
            var z = MathF.Sqrt(-2.0f * MathF.Log(u1)) * MathF.Cos(6.28318530718f * u2);
            var terminal = spot * MathF.Exp(drift + diffusion * z);
            payoffs[i] = discount * MathF.Max(terminal - strike, 0.0f);
        });
    }
}
