// ============================================================================
// JanusCompute
// File: OpenClDevice.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Describes an OpenCL device (Intel GPU, NVIDIA GPU, CPU runtime) found on the machine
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
/// Describes an OpenCL device found on the machine, such as an Intel Arc GPU, an NVIDIA GPU, or a CPU
/// exposed by an OpenCL CPU runtime.
/// </summary>
public sealed class OpenClDevice {
    /// <summary>
    /// Initializes a new instance of the <see cref="OpenClDevice" /> class.
    /// </summary>
    /// <param name="api">The bound OpenCL API.</param>
    /// <param name="platform">The platform handle.</param>
    /// <param name="device">The device handle.</param>
    internal OpenClDevice(OpenClApi api, IntPtr platform, IntPtr device) {
        PlatformHandle = platform;
        Handle = device;
        PlatformName = api.GetPlatformString(platform, OpenClApi.PlatformName);
        PlatformVendor = api.GetPlatformString(platform, OpenClApi.PlatformVendor);
        Name = api.GetDeviceString(device, OpenClApi.DeviceName);
        Vendor = api.GetDeviceString(device, OpenClApi.DeviceVendor);
        Version = api.GetDeviceString(device, OpenClApi.DeviceVersion);
        OpenClCVersion = api.GetDeviceString(device, OpenClApi.DeviceOpenClCVersion);
        DriverVersion = api.GetDeviceString(device, OpenClApi.DriverVersion);
        var type = api.GetDeviceValue<ulong>(device, OpenClApi.DeviceType);
        IsGpu = (type & OpenClApi.DeviceTypeGpu) != 0;
        IsCpu = (type & OpenClApi.DeviceTypeCpu) != 0;
        ComputeUnits = (int)api.GetDeviceValue<uint>(device, OpenClApi.DeviceMaxComputeUnits);
        MaxWorkGroupSize = (long)api.GetDeviceValue<nuint>(device, OpenClApi.DeviceMaxWorkGroupSize);
        GlobalMemoryBytes = api.GetDeviceValue<ulong>(device, OpenClApi.DeviceGlobalMemSize);
        SharesHostMemory = TryGetBool(api, device, OpenClApi.DeviceHostUnifiedMemory);
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="OpenClDevice" /> class from known values, without a real device.
    /// Used by tests of device ranking.
    /// </summary>
    /// <param name="name">The device name.</param>
    /// <param name="vendor">The device vendor.</param>
    /// <param name="platformName">The platform name.</param>
    /// <param name="isGpu">Whether the device is a GPU.</param>
    /// <param name="isCpu">Whether the device is a CPU.</param>
    internal OpenClDevice(string name, string vendor, string platformName, bool isGpu, bool isCpu) {
        Name = name;
        Vendor = vendor;
        PlatformName = platformName;
        PlatformVendor = vendor;
        Version = "OpenCL 3.0";
        OpenClCVersion = "OpenCL C 1.2";
        DriverVersion = string.Empty;
        IsGpu = isGpu;
        IsCpu = isCpu;
    }

    /// <summary>
    /// Gets the device name, for example <c>Intel(R) Arc(TM) Pro Graphics</c>.
    /// </summary>
    /// <value>The name.</value>
    public string Name { get; }

    /// <summary>
    /// Gets the device vendor.
    /// </summary>
    /// <value>The vendor.</value>
    public string Vendor { get; }

    /// <summary>
    /// Gets the name of the OpenCL platform (vendor runtime) the device belongs to.
    /// </summary>
    /// <value>The platform name.</value>
    public string PlatformName { get; }

    /// <summary>
    /// Gets the vendor of the OpenCL platform.
    /// </summary>
    /// <value>The platform vendor.</value>
    public string PlatformVendor { get; }

    /// <summary>
    /// Gets the OpenCL version the device supports, for example <c>OpenCL 3.0 NEO</c>.
    /// </summary>
    /// <value>The version.</value>
    public string Version { get; }

    /// <summary>
    /// Gets the OpenCL C language version the device compiles, for example <c>OpenCL C 1.2</c>.
    /// </summary>
    /// <value>The OpenCL C version.</value>
    public string OpenClCVersion { get; }

    /// <summary>
    /// Gets the driver version.
    /// </summary>
    /// <value>The driver version.</value>
    public string DriverVersion { get; }

    /// <summary>
    /// Gets a value indicating whether the device is a GPU.
    /// </summary>
    /// <value><c>true</c> if the device is a GPU; otherwise, <c>false</c>.</value>
    public bool IsGpu { get; }

    /// <summary>
    /// Gets a value indicating whether the device is a CPU.
    /// </summary>
    /// <value><c>true</c> if the device is a CPU; otherwise, <c>false</c>.</value>
    public bool IsCpu { get; }

    /// <summary>
    /// Gets a value indicating whether the device is made by Intel.
    /// </summary>
    /// <value><c>true</c> if the device or its platform is Intel's; otherwise, <c>false</c>.</value>
    public bool IsIntel => Vendor.Contains("Intel", StringComparison.OrdinalIgnoreCase) || PlatformVendor.Contains("Intel", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// Gets the number of compute units (Xe-cores, SMs or CPU cores, depending on the device).
    /// </summary>
    /// <value>The compute unit count.</value>
    public int ComputeUnits { get; }

    /// <summary>
    /// Gets the largest work-group size the device supports.
    /// </summary>
    /// <value>The maximum work-group size.</value>
    public long MaxWorkGroupSize { get; }

    /// <summary>
    /// Gets the global memory size in bytes. For integrated GPUs this is the share of system memory the GPU may use.
    /// </summary>
    /// <value>The global memory size in bytes.</value>
    public ulong GlobalMemoryBytes { get; }

    /// <summary>
    /// Gets a value indicating whether the device shares physical memory with the CPU (integrated GPUs and CPUs).
    /// </summary>
    /// <value><c>true</c> if host and device memory are unified; otherwise, <c>false</c>.</value>
    public bool SharesHostMemory { get; }

    /// <summary>
    /// Gets the platform handle.
    /// </summary>
    /// <value>The platform handle.</value>
    internal IntPtr PlatformHandle { get; }

    /// <summary>
    /// Gets the device handle.
    /// </summary>
    /// <value>The device handle.</value>
    internal IntPtr Handle { get; }

    /// <summary>
    /// Returns a <see cref="string" /> that represents this instance.
    /// </summary>
    /// <returns>A <see cref="string" /> that represents this instance.</returns>
    public override string ToString() {
        var kind = IsGpu ? "GPU" : IsCpu ? "CPU" : "accelerator";
        var memory = SharesHostMemory ? "shared memory" : $"{GlobalMemoryBytes / (1024 * 1024)} MiB";
        return $"{Name} ({kind}, {PlatformName}, {Version}, {ComputeUnits} compute units, {memory})";
    }

    /// <summary>
    /// Reads a boolean device property, returning <c>false</c> when the device does not report it
    /// (CL_DEVICE_HOST_UNIFIED_MEMORY is deprecated in OpenCL 2.0 and optional in 3.0).
    /// </summary>
    /// <param name="api">The bound OpenCL API.</param>
    /// <param name="device">The device handle.</param>
    /// <param name="parameter">The CL_DEVICE_* parameter.</param>
    /// <returns><c>true</c> if the property is set; otherwise, <c>false</c>.</returns>
    private static bool TryGetBool(OpenClApi api, IntPtr device, uint parameter) {
        try {
            return api.GetDeviceValue<uint>(device, parameter) != 0;
        } catch (JanusOpenClException) {
            return false;
        }
    }
}
