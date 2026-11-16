// ============================================================================
// JanusCompute
// File: GpuDevice.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Describes the CUDA device used by Janus Compute and owns its primary context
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
/// Describes the CUDA device used by Janus Compute and owns its primary context.
/// </summary>
public sealed class GpuDevice {
    /// <summary>
    /// Initializes a new instance of the <see cref="GpuDevice" /> class.
    /// </summary>
    /// <param name="driver">The bound CUDA driver.</param>
    /// <param name="ordinal">The device ordinal.</param>
    internal GpuDevice(CudaDriver driver, int ordinal) {
        Driver = driver;
        Ordinal = ordinal;

        driver.Check(driver.DeviceGet(out var handle, ordinal), "cuDeviceGet");
        Handle = handle;
        Name = driver.DeviceGetName(handle);
        ComputeCapability = new Version(
            driver.DeviceGetAttribute(CudaDriver.AttributeComputeCapabilityMajor, handle),
            driver.DeviceGetAttribute(CudaDriver.AttributeComputeCapabilityMinor, handle));
        MultiprocessorCount = driver.DeviceGetAttribute(CudaDriver.AttributeMultiprocessorCount, handle);
        TotalMemoryBytes = driver.DeviceTotalMemory(handle);
        driver.Check(driver.DriverGetVersion(out var driverVersion), "cuDriverGetVersion");
        DriverVersion = new Version(driverVersion / 1000, driverVersion % 1000 / 10);
        Context = driver.DevicePrimaryCtxRetain(handle);
    }

    /// <summary>
    /// Gets the device ordinal.
    /// </summary>
    /// <value>The ordinal.</value>
    public int Ordinal { get; }

    /// <summary>
    /// Gets the device name, for example <c>NVIDIA GeForce RTX 4090</c>.
    /// </summary>
    /// <value>The name.</value>
    public string Name { get; }

    /// <summary>
    /// Gets the compute capability, for example 8.9.
    /// </summary>
    /// <value>The compute capability.</value>
    public Version ComputeCapability { get; }

    /// <summary>
    /// Gets the number of streaming multiprocessors.
    /// </summary>
    /// <value>The multiprocessor count.</value>
    public int MultiprocessorCount { get; }

    /// <summary>
    /// Gets the total device memory in bytes.
    /// </summary>
    /// <value>The total memory in bytes.</value>
    public ulong TotalMemoryBytes { get; }

    /// <summary>
    /// Gets the CUDA version supported by the installed driver.
    /// </summary>
    /// <value>The driver CUDA version.</value>
    public Version DriverVersion { get; }

    /// <summary>
    /// Gets the NVRTC virtual architecture that matches this device, for example <c>compute_89</c>. Used for PTX.
    /// </summary>
    /// <value>The virtual architecture.</value>
    public string Architecture => $"compute_{ComputeCapability.Major}{ComputeCapability.Minor}";

    /// <summary>
    /// Gets the NVRTC real architecture of this device, for example <c>sm_89</c>. Used for CUBIN.
    /// </summary>
    /// <value>The real architecture.</value>
    public string CubinArchitecture => $"sm_{ComputeCapability.Major}{ComputeCapability.Minor}";

    /// <summary>
    /// Gets the bound CUDA driver.
    /// </summary>
    /// <value>The driver.</value>
    internal CudaDriver Driver { get; }

    /// <summary>
    /// Gets the CUDA device handle.
    /// </summary>
    /// <value>The handle.</value>
    internal int Handle { get; }

    /// <summary>
    /// Gets the primary context of the device.
    /// </summary>
    /// <value>The context.</value>
    internal IntPtr Context { get; }

    /// <summary>
    /// Binds the primary context to the calling thread.
    /// </summary>
    internal void MakeCurrent() => Driver.CtxSetCurrent(Context);

    /// <summary>
    /// Returns a <see cref="string" /> that represents this instance.
    /// </summary>
    /// <returns>A <see cref="string" /> that represents this instance.</returns>
    public override string ToString() {
        return $"{Name} (compute {ComputeCapability}, {MultiprocessorCount} SMs, {TotalMemoryBytes / (1024 * 1024)} MiB, driver CUDA {DriverVersion})";
    }

    /// <summary>
    /// Tries to initialize the CUDA driver and open the first device.
    /// </summary>
    /// <param name="device">The device when successful.</param>
    /// <param name="failureReason">The reason for the failure, when unsuccessful.</param>
    /// <returns><c>true</c> if a device was opened; otherwise, <c>false</c>.</returns>
    internal static bool TryOpenDefault(out GpuDevice? device, out string? failureReason) {
        device = null;

        if (!CudaDriver.TryCreate(out var driver, out failureReason))
            return false;

        try {
            var result = driver!.Init(0);
            if (result != CudaDriver.Success) {
                failureReason = $"cuInit failed with {driver.GetErrorName(result)} ({result}).";
                return false;
            }

            driver.Check(driver.DeviceGetCount(out var count), "cuDeviceGetCount");
            if (count == 0) {
                failureReason = "No CUDA-capable device was found.";
                return false;
            }

            device = new GpuDevice(driver, 0);
            return true;
        } catch (JanusCudaException ex) {
            failureReason = ex.Message;
            return false;
        }
    }
}
