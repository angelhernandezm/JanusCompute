// ============================================================================
// JanusCompute
// File: ExecutionMode.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Execution modes that decide where a Janus kernel runs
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
/// Specifies where a <see cref="JanusKernelAttribute" /> decorated method is executed.
/// </summary>
public enum ExecutionMode {
    /// <summary>
    /// Run on the GPU when one is available (and the work size is above the configured
    /// threshold); otherwise run the C# reference implementation on the CPU.
    /// </summary>
    Auto = 0,

    /// <summary>
    /// Always run on the GPU. A <see cref="JanusGpuUnavailableException" /> is thrown when no
    /// usable GPU, CUDA driver or NVRTC library is found.
    /// </summary>
    Gpu,

    /// <summary>
    /// Always run the C# reference implementation on the CPU.
    /// </summary>
    Cpu,

    /// <summary>
    /// Run on the GPU, run the C# reference implementation on the CPU, and compare every output.
    /// A <see cref="JanusVerificationException" /> is thrown when the results differ by more than the
    /// kernel tolerance.
    /// </summary>
    Verify
}
