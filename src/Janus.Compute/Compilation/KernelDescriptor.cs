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
/// Immutable description of a GPU kernel: its CUDA C++ source, entry point and compiler options.
/// The source generator creates one per <see cref="JanusKernelAttribute" /> method; you can also create
/// descriptors at runtime to compile kernel source that is built dynamically.
/// </summary>
public sealed class KernelDescriptor {
    /// <summary>
    /// Initializes a new instance of the <see cref="KernelDescriptor" /> class.
    /// </summary>
    /// <param name="name">A display name used in diagnostics, for example <c>MyKernels.Scale</c>.</param>
    /// <param name="entryPoint">The name of the <c>extern "C" __global__</c> function.</param>
    /// <param name="source">The CUDA C++ source.</param>
    /// <param name="compilerOptions">Additional NVRTC compiler options.</param>
    /// <param name="threadsPerBlock">The number of threads per block.</param>
    /// <exception cref="System.ArgumentException">A required argument is empty or <paramref name="threadsPerBlock" /> is not positive.</exception>
    public KernelDescriptor(string name, string entryPoint, string source, IReadOnlyList<string>? compilerOptions = null, int threadsPerBlock = 256) {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentException.ThrowIfNullOrWhiteSpace(entryPoint);
        ArgumentException.ThrowIfNullOrWhiteSpace(source);
        ArgumentOutOfRangeException.ThrowIfLessThan(threadsPerBlock, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(threadsPerBlock, 1024);

        Name = name;
        EntryPoint = entryPoint;
        Source = source;
        CompilerOptions = compilerOptions ?? [];
        ThreadsPerBlock = threadsPerBlock;
    }

    /// <summary>
    /// Gets the display name used in diagnostics.
    /// </summary>
    /// <value>The name.</value>
    public string Name { get; }

    /// <summary>
    /// Gets the name of the <c>extern "C" __global__</c> function.
    /// </summary>
    /// <value>The entry point.</value>
    public string EntryPoint { get; }

    /// <summary>
    /// Gets the CUDA C++ source.
    /// </summary>
    /// <value>The source.</value>
    public string Source { get; }

    /// <summary>
    /// Gets the additional NVRTC compiler options.
    /// </summary>
    /// <value>The compiler options.</value>
    public IReadOnlyList<string> CompilerOptions { get; }

    /// <summary>
    /// Gets the number of threads per block.
    /// </summary>
    /// <value>The threads per block.</value>
    public int ThreadsPerBlock { get; }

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
