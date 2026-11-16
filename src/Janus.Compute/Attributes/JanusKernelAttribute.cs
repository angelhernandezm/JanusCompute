// ============================================================================
// JanusCompute
// File: JanusKernelAttribute.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Attribute that turns a partial C# method into a GPU kernel launch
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
/// Marks a <c>partial void</c> method as a GPU kernel. The Janus source generator writes the method
/// implementation: it compiles the CUDA C++ source at runtime with NVRTC, copies the arguments to the
/// GPU, launches the kernel, copies the outputs back, and falls back to (or verifies against) a C#
/// reference implementation on the CPU.
/// </summary>
/// <remarks>
/// <para>
/// Kernel parameters map one-to-one, in order, to the C# method parameters. Arrays of primitive
/// numeric types become device pointers (<c>const T*</c> for inputs, <c>T*</c> for outputs); primitive
/// scalars are passed by value. Use <see cref="OutputAttribute" /> and <see cref="InOutAttribute" />
/// to mark arrays that must be copied back to the host.
/// </para>
/// <para>
/// The CPU reference implementation is the method named by <see cref="CpuFallback" />, or by
/// convention a method called <c>{MethodName}Cpu</c> with the same parameter list.
/// </para>
/// </remarks>
/// <example>
/// <code language="csharp"><![CDATA[
/// public static partial class VectorKernels {
///     [JanusKernel(EntryPoint = "scale", Source = """
///         extern "C" __global__ void scale(const float* a, float* c, float k, int n) {
///             int i = blockIdx.x * blockDim.x + threadIdx.x;
///             if (i < n) c[i] = a[i] * k;
///         }
///         """)]
///     public static partial void Scale(float[] a, [Output] float[] c, float k, int n);
///
///     private static void ScaleCpu(float[] a, float[] c, float k, int n) {
///         for (var i = 0; i < n; i++) c[i] = a[i] * k;
///     }
/// }
/// ]]></code>
/// </example>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
public sealed class JanusKernelAttribute : Attribute {
    /// <summary>
    /// Gets or sets the name of the <c>extern "C" __global__</c> function to launch.
    /// </summary>
    /// <value>The kernel entry point.</value>
    public string EntryPoint { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets the inline CUDA C++ source of the kernel.
    /// </summary>
    /// <value>The CUDA C++ source code.</value>
    /// <remarks>Exactly one of <see cref="Source" /> or <see cref="SourceFile" /> must be set.</remarks>
    public string? Source { get; set; }

    /// <summary>
    /// Gets or sets the path of a <c>.cu</c> file, added to the project as an <c>AdditionalFiles</c> item,
    /// that contains the kernel source. The file is embedded at compile time.
    /// </summary>
    /// <value>The relative path (or file name) of the CUDA C++ source file.</value>
    public string? SourceFile { get; set; }

    /// <summary>
    /// Gets or sets the name of the C# method used as the CPU fallback and verification reference.
    /// </summary>
    /// <value>The CPU reference method name. Defaults to <c>{MethodName}Cpu</c>.</value>
    public string? CpuFallback { get; set; }

    /// <summary>
    /// Gets or sets the name of the parameter that determines how many GPU threads are launched.
    /// If it names an array parameter, its length is used; if it names an integer parameter, its value is used.
    /// </summary>
    /// <value>The launch size parameter name. Defaults to the first output array, or the first array.</value>
    public string? LaunchSize { get; set; }

    /// <summary>
    /// Gets or sets the number of threads per block.
    /// </summary>
    /// <value>The threads per block. Defaults to 256.</value>
    public int ThreadsPerBlock { get; set; } = 256;

    /// <summary>
    /// Gets or sets the execution mode requested by this kernel.
    /// </summary>
    /// <value>The execution mode. Defaults to <see cref="ExecutionMode.Auto" />.</value>
    /// <remarks><see cref="JanusRuntime.ModeOverride" /> and the <c>JANUS_MODE</c> environment variable take precedence.</remarks>
    public ExecutionMode Mode { get; set; } = ExecutionMode.Auto;

    /// <summary>
    /// Gets or sets the minimum number of work items for which <see cref="ExecutionMode.Auto" /> chooses the GPU.
    /// Smaller workloads run on the CPU, where they are usually faster because no data has to be transferred.
    /// </summary>
    /// <value>The minimum number of GPU work items. Defaults to 0.</value>
    public long MinimumGpuWorkItems { get; set; }

    /// <summary>
    /// Gets or sets the tolerance used by <see cref="ExecutionMode.Verify" /> when comparing floating-point outputs.
    /// Two values match when <c>|gpu - cpu| &lt;= Tolerance * max(1, |gpu|, |cpu|)</c>.
    /// </summary>
    /// <value>The verification tolerance. Defaults to 1e-4.</value>
    public double Tolerance { get; set; } = 1e-4;

    /// <summary>
    /// Gets or sets extra NVRTC compiler options, separated by spaces (for example <c>-use_fast_math</c>).
    /// </summary>
    /// <value>The additional compiler options.</value>
    public string? CompilerOptions { get; set; }
}
