// ============================================================================
// JanusCompute
// File: CompiledKernel.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     A kernel compiled to PTX and loaded into the device as a CUDA module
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
using Janus.Compute.Interop;

namespace Janus.Compute;

/// <summary>
/// A kernel that has been compiled to PTX and loaded on the device as a CUDA module.
/// Instances are cached by <see cref="JanusRuntime" /> and live for the lifetime of the process.
/// </summary>
public sealed class CompiledKernel {
    /// <summary>
    /// Initializes a new instance of the <see cref="CompiledKernel" /> class.
    /// </summary>
    /// <param name="descriptor">The kernel descriptor.</param>
    /// <param name="device">The device the module was loaded on.</param>
    /// <param name="image">The CUBIN or null-terminated PTX image.</param>
    /// <param name="format">The format of <paramref name="image" />.</param>
    internal CompiledKernel(KernelDescriptor descriptor, GpuDevice device, byte[] image, ModuleFormat format) {
        Descriptor = descriptor;
        Device = device;
        Image = image;
        Format = format;

        device.MakeCurrent();
        Module = device.Driver.ModuleLoadData(image,
            $"NVRTC {KernelCompiler.NvrtcVersion} produced PTX that the installed NVIDIA driver (CUDA {device.DriverVersion}) cannot load. " +
            $"Update the NVIDIA driver, or set {Interop.NativeLibraryLocator.NvrtcPathVariable} to an NVRTC no newer than CUDA {device.DriverVersion}.");
        Function = device.Driver.ModuleGetFunction(Module, descriptor.EntryPoint);
    }

    /// <summary>
    /// Gets the kernel descriptor.
    /// </summary>
    /// <value>The descriptor.</value>
    public KernelDescriptor Descriptor { get; }

    /// <summary>
    /// Gets the format the kernel was loaded in.
    /// </summary>
    /// <value>The module format.</value>
    public ModuleFormat Format { get; }

    /// <summary>
    /// Gets the PTX assembly text of the kernel.
    /// </summary>
    /// <value>The PTX text, or <c>null</c> when the kernel was loaded as CUBIN.</value>
    public string? PtxText => Format == ModuleFormat.Ptx ? Utf8.Decode(Image) : null;

    /// <summary>
    /// Gets the device the module was loaded on.
    /// </summary>
    /// <value>The device.</value>
    internal GpuDevice Device { get; }

    /// <summary>
    /// Gets the CUBIN or null-terminated PTX image.
    /// </summary>
    /// <value>The module image.</value>
    internal byte[] Image { get; }

    /// <summary>
    /// Gets the CUDA module handle.
    /// </summary>
    /// <value>The module.</value>
    internal IntPtr Module { get; }

    /// <summary>
    /// Gets the CUDA function handle.
    /// </summary>
    /// <value>The function.</value>
    internal IntPtr Function { get; }

    /// <summary>
    /// Launches the kernel with one thread per work item, waits for completion and copies outputs back.
    /// </summary>
    /// <param name="workItems">The number of threads to launch.</param>
    /// <param name="arguments">The kernel arguments, in parameter order.</param>
    public void Launch(long workItems, KernelArguments arguments) {
        ArgumentNullException.ThrowIfNull(arguments);
        ArgumentOutOfRangeException.ThrowIfNegative(workItems);
        arguments.Launch(this, workItems);
    }
}
