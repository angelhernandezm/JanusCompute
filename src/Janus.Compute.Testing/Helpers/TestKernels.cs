// ============================================================================
// JanusCompute
// File: TestKernels.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Kernels compiled by the Janus source generator inside the test project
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
namespace Janus.Compute.Testing.Helpers;

/// <summary>
/// Kernels compiled by the Janus source generator inside the test project.
/// </summary>
public static partial class TestKernels {
    /// <summary>
    /// Gets the number of times <see cref="AddOneCpu" /> ran.
    /// </summary>
    /// <value>The CPU call count.</value>
    public static int CpuCalls => _cpuCalls;

    /// <summary>
    /// Backing field of <see cref="CpuCalls" />.
    /// </summary>
    private static int _cpuCalls;

    /// <summary>
    /// Adds one to every element of <paramref name="values" />, writing to <paramref name="result" />.
    /// </summary>
    /// <param name="values">The input values.</param>
    /// <param name="result">Receives the results.</param>
    /// <param name="n">The number of elements.</param>
    [JanusKernel(EntryPoint = "add_one", LaunchSize = nameof(n), Source = """
        extern "C" __global__ void add_one(const int* values, int* result, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) result[i] = values[i] + 1;
        }
        """)]
    public static partial void AddOne(int[] values, [Output] int[] result, int n);

    /// <summary>
    /// CPU reference implementation of <see cref="AddOne" />.
    /// </summary>
    /// <param name="values">The input values.</param>
    /// <param name="result">Receives the results.</param>
    /// <param name="n">The number of elements.</param>
    private static void AddOneCpu(int[] values, int[] result, int n) {
        Interlocked.Increment(ref _cpuCalls);
        for (var i = 0; i < n; i++)
            result[i] = values[i] + 1;
    }

#pragma warning disable JNS007 // Intentionally has no CPU reference implementation.
    /// <summary>
    /// A kernel with no CPU reference implementation.
    /// </summary>
    /// <param name="data">The data.</param>
    [JanusKernel(EntryPoint = "noop", Source = """extern "C" __global__ void noop(float* data) { }""")]
    public static partial void GpuOnly([InOut] float[] data);
#pragma warning restore JNS007
}
