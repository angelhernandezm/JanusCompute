// ============================================================================
// JanusCompute
// File: OpenClCompiledKernel.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     An OpenCL kernel built for a device, and its launch path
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
/// A kernel built from OpenCL C source by the device driver and ready to launch on an OpenCL device.
/// </summary>
public sealed class OpenClCompiledKernel : CompiledKernel {
    /// <summary>
    /// The bound OpenCL API.
    /// </summary>
    private readonly OpenClApi _api;

    /// <summary>
    /// The context the kernel belongs to.
    /// </summary>
    private readonly IntPtr _context;

    /// <summary>
    /// The command queue launches are enqueued on.
    /// </summary>
    private readonly IntPtr _queue;

    /// <summary>
    /// The OpenCL kernel object.
    /// </summary>
    private readonly IntPtr _kernel;

    /// <summary>
    /// Serializes launches: OpenCL kernel arguments are state on the kernel object, so two threads must not
    /// set arguments and launch the same kernel at the same time.
    /// </summary>
    private readonly Lock _launchLock = new();

    /// <summary>
    /// Initializes a new instance of the <see cref="OpenClCompiledKernel" /> class.
    /// </summary>
    /// <param name="descriptor">The kernel descriptor.</param>
    /// <param name="api">The bound OpenCL API.</param>
    /// <param name="device">The device.</param>
    /// <param name="context">The context.</param>
    /// <param name="queue">The command queue.</param>
    /// <param name="program">The built program.</param>
    /// <param name="kernel">The kernel object.</param>
    /// <param name="buildOptions">The options the kernel was built with.</param>
    internal OpenClCompiledKernel(KernelDescriptor descriptor, OpenClApi api, OpenClDevice device, IntPtr context, IntPtr queue,
                                  IntPtr program, IntPtr kernel, string buildOptions)
        : base(descriptor, ComputeBackend.OpenCl, device.Name) {
        _api = api;
        _context = context;
        _queue = queue;
        _kernel = kernel;
        Program = program;
        Device = device;
        BuildOptions = buildOptions;
        WorkGroupSize = (int)Math.Min((ulong)descriptor.ThreadsPerBlock, api.GetKernelWorkGroupSize(kernel, device.Handle));
    }

    /// <summary>
    /// Gets the device the kernel was built for.
    /// </summary>
    /// <value>The device.</value>
    public OpenClDevice Device { get; }

    /// <summary>
    /// Gets the options the kernel was built with.
    /// </summary>
    /// <value>The build options.</value>
    public string BuildOptions { get; }

    /// <summary>
    /// Gets the work-group size used for launches: <see cref="KernelDescriptor.ThreadsPerBlock" />, reduced
    /// when the device cannot run work-groups that large for this kernel.
    /// </summary>
    /// <value>The work-group size.</value>
    public int WorkGroupSize { get; }

    /// <summary>
    /// Gets the built program handle.
    /// </summary>
    /// <value>The program.</value>
    internal IntPtr Program { get; }

    /// <summary>
    /// Copies arrays to the device, launches the kernel, waits, copies outputs back and releases device memory.
    /// </summary>
    /// <param name="workItems">The number of work-items to launch (greater than zero).</param>
    /// <param name="arguments">The kernel arguments, in parameter order.</param>
    private protected override unsafe void LaunchCore(long workItems, IReadOnlyList<KernelArgument> arguments) {
        var local = (nuint)WorkGroupSize;
        var global = (nuint)((workItems + WorkGroupSize - 1) / WorkGroupSize) * local;
        var buffers = new IntPtr[arguments.Count];

        lock (_launchLock) {
            try {
                for (var i = 0; i < arguments.Count; i++) {
                    var argument = arguments[i];

                    if (argument.Direction == ArgumentDirection.Scalar) {
                        var bits = argument.ScalarBits;
                        _api.SetKernelArg(_kernel, (uint)i, (nuint)argument.ScalarSize, &bits);
                        continue;
                    }

                    var array = argument.Array!;
                    var bytes = (nuint)Buffer.ByteLength(array);

                    if (bytes > 0) {
                        if (argument.CopiesIn) {
                            var flags = (argument.CopiesOut ? OpenClApi.MemReadWrite : OpenClApi.MemReadOnly) | OpenClApi.MemCopyHostPtr;
                            fixed (byte* host = &MemoryMarshal.GetArrayDataReference(array))
                                buffers[i] = _api.CreateBuffer(_context, flags, bytes, host);
                        } else {
                            buffers[i] = _api.CreateBuffer(_context, OpenClApi.MemWriteOnly, bytes, null);
                            _api.ZeroBuffer(_queue, buffers[i], bytes);
                        }
                    }

                    var handle = buffers[i];
                    _api.SetKernelArg(_kernel, (uint)i, (nuint)sizeof(IntPtr), &handle);
                }

                _api.EnqueueKernel(_queue, _kernel, global, local);

                for (var i = 0; i < arguments.Count; i++) {
                    var argument = arguments[i];
                    if (argument.CopiesOut && buffers[i] != IntPtr.Zero) {
                        var array = argument.Array!;
                        fixed (byte* host = &MemoryMarshal.GetArrayDataReference(array))
                            _api.ReadBuffer(_queue, buffers[i], (nuint)Buffer.ByteLength(array), host);
                    }
                }

                _api.Finish(_queue);
            } finally {
                foreach (var buffer in buffers) {
                    if (buffer != IntPtr.Zero)
                        _api.ReleaseMemObject(buffer);
                }
            }
        }
    }
}
