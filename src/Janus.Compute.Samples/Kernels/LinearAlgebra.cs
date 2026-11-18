// ============================================================================
// JanusCompute
// File: LinearAlgebra.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Linear algebra kernels: SAXPY (in/out array) and dense matrix multiplication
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
/// Linear algebra kernels.
/// </summary>
public static partial class LinearAlgebra {
    /// <summary>
    /// Computes <c>y = a * x + y</c> (SAXPY). <paramref name="y" /> is both read and written.
    /// </summary>
    /// <param name="a">The scale factor.</param>
    /// <param name="x">The input vector.</param>
    /// <param name="y">The vector that is updated in place.</param>
    /// <param name="n">The number of elements.</param>
    [JanusKernel(EntryPoint = "saxpy", Source = """
        extern "C" __global__ void saxpy(float a, const float* x, float* y, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) y[i] = a * x[i] + y[i];
        }
        """, OpenClSource = """
        __kernel void saxpy(float a, __global const float* x, __global float* y, int n) {
            int i = get_global_id(0);
            if (i < n) y[i] = a * x[i] + y[i];
        }
        """)]
    public static partial void Saxpy(float a, float[] x, [InOut] float[] y, int n);

    /// <summary>
    /// CPU reference implementation of <see cref="Saxpy" />.
    /// </summary>
    /// <param name="a">The scale factor.</param>
    /// <param name="x">The input vector.</param>
    /// <param name="y">The vector that is updated in place.</param>
    /// <param name="n">The number of elements.</param>
    internal static void SaxpyCpu(float a, float[] x, float[] y, int n) {
        for (var i = 0; i < n; i++)
            y[i] = a * x[i] + y[i];
    }

    /// <summary>
    /// Multiplies an <c>m x k</c> matrix by a <c>k x n</c> matrix (row-major), one output element per thread.
    /// </summary>
    /// <param name="a">The left matrix, <c>m x k</c>.</param>
    /// <param name="b">The right matrix, <c>k x n</c>.</param>
    /// <param name="c">Receives the product, <c>m x n</c>.</param>
    /// <param name="m">The number of rows of <paramref name="a" />.</param>
    /// <param name="n">The number of columns of <paramref name="b" />.</param>
    /// <param name="k">The shared dimension.</param>
    [JanusKernel(EntryPoint = "matmul", Source = """
        extern "C" __global__ void matmul(const float* a, const float* b, float* c, int m, int n, int k) {
            int index = blockIdx.x * blockDim.x + threadIdx.x;
            if (index >= m * n) return;

            int row = index / n;
            int col = index % n;
            float sum = 0.0f;
            for (int i = 0; i < k; i++)
                sum += a[row * k + i] * b[i * n + col];
            c[index] = sum;
        }
        """, OpenClSource = """
        __kernel void matmul(__global const float* a, __global const float* b, __global float* c, int m, int n, int k) {
            int index = get_global_id(0);
            if (index >= m * n) return;

            int row = index / n;
            int col = index % n;
            float sum = 0.0f;
            for (int i = 0; i < k; i++)
                sum += a[row * k + i] * b[i * n + col];
            c[index] = sum;
        }
        """)]
    public static partial void MatrixMultiply(float[] a, float[] b, [Output] float[] c, int m, int n, int k);

    /// <summary>
    /// CPU reference implementation of <see cref="MatrixMultiply" />.
    /// </summary>
    /// <param name="a">The left matrix, <c>m x k</c>.</param>
    /// <param name="b">The right matrix, <c>k x n</c>.</param>
    /// <param name="c">Receives the product, <c>m x n</c>.</param>
    /// <param name="m">The number of rows of <paramref name="a" />.</param>
    /// <param name="n">The number of columns of <paramref name="b" />.</param>
    /// <param name="k">The shared dimension.</param>
    internal static void MatrixMultiplyCpu(float[] a, float[] b, float[] c, int m, int n, int k) {
        Parallel.For(0, m, row => {
            for (var col = 0; col < n; col++) {
                var sum = 0.0f;
                for (var i = 0; i < k; i++)
                    sum += a[row * k + i] * b[i * n + col];
                c[row * n + col] = sum;
            }
        });
    }
}
