// ============================================================================
// JanusCompute
// File: KernelDescriptor.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Immutable description of a kernel: its source, entry point and compiler options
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
/// Immutable description of a GPU kernel: its entry point, its source for each backend (CUDA C++ and/or
/// OpenCL C) and the compiler options for each. The source generator creates one per
/// <see cref="JanusKernelAttribute" /> method; you can also create descriptors at runtime to compile kernel
/// source that is built dynamically.
/// </summary>
/// <remarks>
/// A kernel runs on a backend only when it has source for that backend. Kernels with both sources can run
/// on NVIDIA GPUs through CUDA and on Intel (and other) GPUs through OpenCL.
/// </remarks>
public sealed class KernelDescriptor {
    /// <summary>
    /// Initializes a new instance of the <see cref="KernelDescriptor" /> class.
    /// </summary>
    /// <param name="name">A display name used in diagnostics, for example <c>MyKernels.Scale</c>.</param>
    /// <param name="entryPoint">The kernel function name: <c>extern "C" __global__</c> in CUDA, <c>__kernel</c> in OpenCL.</param>
    /// <param name="cudaSource">The CUDA C++ source, or <c>null</c> when the kernel has no CUDA version.</param>
    /// <param name="cudaCompilerOptions">Additional NVRTC compiler options.</param>
    /// <param name="threadsPerBlock">The number of threads per block (CUDA) or work-items per work-group (OpenCL).</param>
    /// <param name="openClSource">The OpenCL C source, or <c>null</c> when the kernel has no OpenCL version.</param>
    /// <param name="openClCompilerOptions">Additional OpenCL build options.</param>
    /// <exception cref="System.ArgumentException">A required argument is empty, no source is given, or <paramref name="threadsPerBlock" /> is out of range.</exception>
    public KernelDescriptor(string name, string entryPoint, string? cudaSource, IReadOnlyList<string>? cudaCompilerOptions = null, int threadsPerBlock = 256,
                            string? openClSource = null, IReadOnlyList<string>? openClCompilerOptions = null) {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentException.ThrowIfNullOrWhiteSpace(entryPoint);
        ArgumentOutOfRangeException.ThrowIfLessThan(threadsPerBlock, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(threadsPerBlock, 1024);

        if (string.IsNullOrWhiteSpace(cudaSource) && string.IsNullOrWhiteSpace(openClSource))
            throw new ArgumentException("A kernel needs CUDA source, OpenCL source, or both.", nameof(cudaSource));

        Name = name;
        EntryPoint = entryPoint;
        CudaSource = string.IsNullOrWhiteSpace(cudaSource) ? null : cudaSource;
        CudaCompilerOptions = cudaCompilerOptions ?? [];
        ThreadsPerBlock = threadsPerBlock;
        OpenClSource = string.IsNullOrWhiteSpace(openClSource) ? null : openClSource;
        OpenClCompilerOptions = openClCompilerOptions ?? [];
    }

    /// <summary>
    /// Gets the display name used in diagnostics.
    /// </summary>
    /// <value>The name.</value>
    public string Name { get; }

    /// <summary>
    /// Gets the kernel function name.
    /// </summary>
    /// <value>The entry point.</value>
    public string EntryPoint { get; }

    /// <summary>
    /// Gets the CUDA C++ source.
    /// </summary>
    /// <value>The CUDA source, or <c>null</c> when the kernel has no CUDA version.</value>
    public string? CudaSource { get; }

    /// <summary>
    /// Gets the additional NVRTC compiler options.
    /// </summary>
    /// <value>The CUDA compiler options.</value>
    public IReadOnlyList<string> CudaCompilerOptions { get; }

    /// <summary>
    /// Gets the OpenCL C source.
    /// </summary>
    /// <value>The OpenCL source, or <c>null</c> when the kernel has no OpenCL version.</value>
    public string? OpenClSource { get; }

    /// <summary>
    /// Gets the additional OpenCL build options.
    /// </summary>
    /// <value>The OpenCL compiler options.</value>
    public IReadOnlyList<string> OpenClCompilerOptions { get; }

    /// <summary>
    /// Gets the number of threads per block (CUDA) or work-items per work-group (OpenCL).
    /// </summary>
    /// <value>The threads per block.</value>
    public int ThreadsPerBlock { get; }

    /// <summary>
    /// Creates a descriptor for a kernel that only has OpenCL C source.
    /// </summary>
    /// <param name="name">A display name used in diagnostics.</param>
    /// <param name="entryPoint">The name of the <c>__kernel</c> function.</param>
    /// <param name="openClSource">The OpenCL C source.</param>
    /// <param name="openClCompilerOptions">Additional OpenCL build options.</param>
    /// <param name="workGroupSize">The number of work-items per work-group.</param>
    /// <returns>The <see cref="KernelDescriptor" />.</returns>
    public static KernelDescriptor ForOpenCl(string name, string entryPoint, string openClSource, IReadOnlyList<string>? openClCompilerOptions = null, int workGroupSize = 256) {
        ArgumentException.ThrowIfNullOrWhiteSpace(openClSource);
        return new KernelDescriptor(name, entryPoint, null, null, workGroupSize, openClSource, openClCompilerOptions);
    }

    /// <summary>
    /// Determines whether the kernel has source for a backend.
    /// </summary>
    /// <param name="backend">The backend.</param>
    /// <returns><c>true</c> if the kernel can run on <paramref name="backend" />; otherwise, <c>false</c>.</returns>
    public bool HasSourceFor(ComputeBackend backend) => backend switch {
        ComputeBackend.Cuda => CudaSource is not null,
        ComputeBackend.OpenCl => OpenClSource is not null,
        _ => false
    };

    /// <summary>
    /// Splits a space-separated option string into individual compiler options.
    /// </summary>
    /// <param name="options">The space-separated options, or <c>null</c>.</param>
    /// <returns>The individual options.</returns>
    public static IReadOnlyList<string> ParseOptions(string? options) {
        return string.IsNullOrWhiteSpace(options) ? [] : options.Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
    }

    /// <summary>
    /// Returns a <see cref="string" /> that represents this instance.
    /// </summary>
    /// <returns>A <see cref="string" /> that represents this instance.</returns>
    public override string ToString() => $"{Name} ({EntryPoint})";
}
