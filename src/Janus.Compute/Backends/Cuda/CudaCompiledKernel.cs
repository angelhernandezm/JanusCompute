// ============================================================================
// JanusCompute
// File: CudaCompiledKernel.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     A CUDA kernel loaded as a module on an NVIDIA GPU, and its launch path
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
using System.Runtime.InteropServices;
using Janus.Compute.Interop;

namespace Janus.Compute;

/// <summary>
/// A kernel compiled by NVRTC and loaded on an NVIDIA GPU as a CUDA module.
/// </summary>
public sealed class CudaCompiledKernel : CompiledKernel {
    /// <summary>
    /// Initializes a new instance of the <see cref="CudaCompiledKernel" /> class.
    /// </summary>
    /// <param name="descriptor">The kernel descriptor.</param>
    /// <param name="device">The device the module was loaded on.</param>
    /// <param name="image">The CUBIN or null-terminated PTX image.</param>
    /// <param name="format">The format of <paramref name="image" />.</param>
    internal CudaCompiledKernel(KernelDescriptor descriptor, GpuDevice device, byte[] image, ModuleFormat format)
        : base(descriptor, ComputeBackend.Cuda, device.Name) {
        Device = device;
        Image = image;
        Format = format;

        device.MakeCurrent();
        Module = device.Driver.ModuleLoadData(image,
            $"NVRTC {KernelCompiler.NvrtcVersion} produced PTX that the installed NVIDIA driver (CUDA {device.DriverVersion}) cannot load. " +
            $"Update the NVIDIA driver, or set {NativeLibraryLocator.NvrtcPathVariable} to an NVRTC no newer than CUDA {device.DriverVersion}.");
        Function = device.Driver.ModuleGetFunction(Module, descriptor.EntryPoint);
    }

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
    /// Copies arrays to the device, launches the kernel, waits, copies outputs back and frees device memory.
    /// </summary>
    /// <param name="workItems">The number of threads to launch (greater than zero).</param>
    /// <param name="arguments">The kernel arguments, in parameter order.</param>
    private protected override unsafe void LaunchCore(long workItems, IReadOnlyList<KernelArgument> arguments) {
        var driver = Device.Driver;
        var threadsPerBlock = (uint)Descriptor.ThreadsPerBlock;
        var blocks = (workItems + threadsPerBlock - 1) / threadsPerBlock;
        if (blocks > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(workItems), $"{workItems} work items exceed the maximum grid size.");

        var count = arguments.Count;
        var devicePointers = new ulong[count];
        var values = (ulong*)NativeMemory.AllocZeroed((nuint)Math.Max(count, 1), sizeof(ulong));
        var parameters = (void**)NativeMemory.AllocZeroed((nuint)Math.Max(count, 1), (nuint)sizeof(void*));

        Device.MakeCurrent();

        try {
            for (var i = 0; i < count; i++) {
                var argument = arguments[i];

                if (argument.Direction == ArgumentDirection.Scalar) {
                    values[i] = argument.ScalarBits;
                } else {
                    var array = argument.Array!;
                    var bytes = (nuint)Buffer.ByteLength(array);

                    if (bytes > 0) {
                        devicePointers[i] = driver.MemAlloc(bytes);

                        if (argument.CopiesIn) {
                            fixed (byte* host = &MemoryMarshal.GetArrayDataReference(array))
                                driver.MemcpyHtoD(devicePointers[i], host, bytes);
                        } else {
                            driver.MemsetD8(devicePointers[i], 0, bytes);
                        }
                    }

                    values[i] = devicePointers[i];
                }

                parameters[i] = values + i;
            }

            driver.LaunchKernel(Function, (uint)blocks, threadsPerBlock, parameters);
            driver.CtxSynchronize();

            for (var i = 0; i < count; i++) {
                var argument = arguments[i];
                if (argument.CopiesOut && devicePointers[i] != 0) {
                    var array = argument.Array!;
                    fixed (byte* host = &MemoryMarshal.GetArrayDataReference(array))
                        driver.MemcpyDtoH(host, devicePointers[i], (nuint)Buffer.ByteLength(array));
                }
            }
        } finally {
            foreach (var pointer in devicePointers) {
                if (pointer != 0)
                    driver.MemFree(pointer);
            }

            NativeMemory.Free(values);
            NativeMemory.Free(parameters);
        }
    }
}
