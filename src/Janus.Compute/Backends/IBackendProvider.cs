// ============================================================================
// JanusCompute
// File: IBackendProvider.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Internal contract every compute backend (CUDA, OpenCL) implements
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
/// The contract every compute backend implements: availability, device information and kernel loading.
/// </summary>
internal interface IBackendProvider {
    /// <summary>
    /// Gets the backend kind.
    /// </summary>
    /// <value>The backend.</value>
    ComputeBackend Kind { get; }

    /// <summary>
    /// Gets a value indicating whether the backend found a usable device and compiler.
    /// </summary>
    /// <value><c>true</c> if kernels can run on this backend; otherwise, <c>false</c>.</value>
    bool IsAvailable { get; }

    /// <summary>
    /// Gets the reason the backend is not available.
    /// </summary>
    /// <value>The reason, or <c>null</c> when <see cref="IsAvailable" /> is <c>true</c>.</value>
    string? UnavailableReason { get; }

    /// <summary>
    /// Gets a description of the device kernels run on.
    /// </summary>
    /// <value>The device description, or <c>null</c> when the backend is not available.</value>
    string? DeviceDescription { get; }

    /// <summary>
    /// Compiles (or fetches from cache) a kernel and loads it on the backend's device.
    /// </summary>
    /// <param name="descriptor">The kernel descriptor; it must have source for this backend.</param>
    /// <returns>The loaded <see cref="CompiledKernel" />.</returns>
    CompiledKernel GetKernel(KernelDescriptor descriptor);
}
