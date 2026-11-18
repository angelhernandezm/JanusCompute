// ============================================================================
// JanusCompute
// File: CompiledKernel.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     A kernel compiled and loaded on a device, ready to launch on any backend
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
/// A kernel that has been compiled and loaded on a device, ready to launch. Instances are cached by
/// <see cref="JanusRuntime" /> and live for the lifetime of the process.
/// </summary>
/// <remarks>
/// Backend-specific details are available on the derived types <see cref="CudaCompiledKernel" /> and
/// <see cref="OpenClCompiledKernel" />.
/// </remarks>
public abstract class CompiledKernel {
    /// <summary>
    /// Initializes a new instance of the <see cref="CompiledKernel" /> class.
    /// </summary>
    /// <param name="descriptor">The kernel descriptor.</param>
    /// <param name="backend">The backend the kernel runs on.</param>
    /// <param name="deviceName">The name of the device the kernel was loaded on.</param>
    private protected CompiledKernel(KernelDescriptor descriptor, ComputeBackend backend, string deviceName) {
        Descriptor = descriptor;
        Backend = backend;
        DeviceName = deviceName;
    }

    /// <summary>
    /// Gets the kernel descriptor.
    /// </summary>
    /// <value>The descriptor.</value>
    public KernelDescriptor Descriptor { get; }

    /// <summary>
    /// Gets the backend the kernel runs on.
    /// </summary>
    /// <value>The backend.</value>
    public ComputeBackend Backend { get; }

    /// <summary>
    /// Gets the name of the device the kernel was loaded on.
    /// </summary>
    /// <value>The device name.</value>
    public string DeviceName { get; }

    /// <summary>
    /// Launches the kernel with one thread per work item, waits for completion and copies outputs back.
    /// </summary>
    /// <param name="workItems">The number of threads to launch.</param>
    /// <param name="arguments">The kernel arguments, in parameter order.</param>
    public void Launch(long workItems, KernelArguments arguments) {
        ArgumentNullException.ThrowIfNull(arguments);
        ArgumentOutOfRangeException.ThrowIfNegative(workItems);
        if (workItems > 0)
            LaunchCore(workItems, arguments.Items);
    }

    /// <summary>
    /// Copies arrays to the device, launches the kernel, waits, copies outputs back and frees device memory.
    /// </summary>
    /// <param name="workItems">The number of threads to launch (greater than zero).</param>
    /// <param name="arguments">The kernel arguments, in parameter order.</param>
    private protected abstract void LaunchCore(long workItems, IReadOnlyList<KernelArgument> arguments);

    /// <summary>
    /// Returns a <see cref="string" /> that represents this instance.
    /// </summary>
    /// <returns>A <see cref="string" /> that represents this instance.</returns>
    public override string ToString() => $"{Descriptor.Name} on {Backend} ({DeviceName})";
}
