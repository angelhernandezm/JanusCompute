// ============================================================================
// JanusCompute
// File: KernelDebugInfo.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Levels of debug information compiled into kernels for Nsight tools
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
/// Controls the debug information NVRTC compiles into kernels, so that NVIDIA Nsight tools can map
/// GPU code back to the kernel source.
/// </summary>
/// <remarks>
/// When enabled, the source of every kernel is also written to <see cref="JanusRuntime.KernelSourceDirectory" />
/// and that file path is recorded in the debug information, because kernel source normally exists only
/// as a string in memory.
/// </remarks>
public enum KernelDebugInfo {
    /// <summary>
    /// No debug information. Fully optimized kernels (default).
    /// </summary>
    None = 0,

    /// <summary>
    /// Line information only (<c>-lineinfo</c>). Kernels stay optimized; Nsight Compute and Nsight Systems
    /// can correlate GPU instructions and hot spots with source lines.
    /// </summary>
    LineInfo,

    /// <summary>
    /// Full device debug information (<c>-G</c>). Optimizations are disabled so the Nsight CUDA debugger can
    /// set breakpoints, step through kernels and inspect variables. Kernels run much slower.
    /// </summary>
    Full
}
