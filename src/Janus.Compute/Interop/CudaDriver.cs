// ============================================================================
// JanusCompute
// File: CudaDriver.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Function-pointer bindings for the subset of the CUDA Driver API used by Janus Compute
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

namespace Janus.Compute.Interop;

/// <summary>
/// Binds the subset of the CUDA Driver API used by Janus Compute through unmanaged function pointers
/// resolved at runtime. This keeps the library NativeAOT-friendly and lets it run on machines without
/// CUDA, where <see cref="TryCreate" /> simply returns <c>false</c>.
/// </summary>
internal sealed unsafe class CudaDriver {
    /// <summary>
    /// CUDA_SUCCESS.
    /// </summary>
    internal const int Success = 0;

    /// <summary>
    /// CUDA_ERROR_UNSUPPORTED_PTX_VERSION: the PTX was produced by an NVRTC newer than the driver.
    /// </summary>
    internal const int ErrorUnsupportedPtxVersion = 222;

    /// <summary>
    /// CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR.
    /// </summary>
    internal const int AttributeComputeCapabilityMajor = 75;

    /// <summary>
    /// CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR.
    /// </summary>
    internal const int AttributeComputeCapabilityMinor = 76;

    /// <summary>
    /// CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT.
    /// </summary>
    internal const int AttributeMultiprocessorCount = 16;

    /// <summary>The cuInit function pointer.</summary>
    private readonly delegate* unmanaged<uint, int> _cuInit;

    /// <summary>The cuDriverGetVersion function pointer.</summary>
    private readonly delegate* unmanaged<int*, int> _cuDriverGetVersion;

    /// <summary>The cuDeviceGetCount function pointer.</summary>
    private readonly delegate* unmanaged<int*, int> _cuDeviceGetCount;

    /// <summary>The cuDeviceGet function pointer.</summary>
    private readonly delegate* unmanaged<int*, int, int> _cuDeviceGet;

    /// <summary>The cuDeviceGetName function pointer.</summary>
    private readonly delegate* unmanaged<byte*, int, int, int> _cuDeviceGetName;

    /// <summary>The cuDeviceGetAttribute function pointer.</summary>
    private readonly delegate* unmanaged<int*, int, int, int> _cuDeviceGetAttribute;

    /// <summary>The cuDeviceTotalMem_v2 function pointer.</summary>
    private readonly delegate* unmanaged<nuint*, int, int> _cuDeviceTotalMem;

    /// <summary>The cuDevicePrimaryCtxRetain function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr*, int, int> _cuDevicePrimaryCtxRetain;

    /// <summary>The cuCtxSetCurrent function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, int> _cuCtxSetCurrent;

    /// <summary>The cuCtxSynchronize function pointer.</summary>
    private readonly delegate* unmanaged<int> _cuCtxSynchronize;

    /// <summary>The cuModuleLoadData function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr*, void*, int> _cuModuleLoadData;

    /// <summary>The cuModuleUnload function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, int> _cuModuleUnload;

    /// <summary>The cuModuleGetFunction function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr*, IntPtr, byte*, int> _cuModuleGetFunction;

    /// <summary>The cuMemAlloc_v2 function pointer.</summary>
    private readonly delegate* unmanaged<ulong*, nuint, int> _cuMemAlloc;

    /// <summary>The cuMemFree_v2 function pointer.</summary>
    private readonly delegate* unmanaged<ulong, int> _cuMemFree;

    /// <summary>The cuMemcpyHtoD_v2 function pointer.</summary>
    private readonly delegate* unmanaged<ulong, void*, nuint, int> _cuMemcpyHtoD;

    /// <summary>The cuMemcpyDtoH_v2 function pointer.</summary>
    private readonly delegate* unmanaged<void*, ulong, nuint, int> _cuMemcpyDtoH;

    /// <summary>The cuMemsetD8_v2 function pointer.</summary>
    private readonly delegate* unmanaged<ulong, byte, nuint, int> _cuMemsetD8;

    /// <summary>The cuLaunchKernel function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, uint, uint, uint, uint, uint, uint, uint, IntPtr, void**, void**, int> _cuLaunchKernel;

    /// <summary>The cuGetErrorName function pointer.</summary>
    private readonly delegate* unmanaged<int, byte**, int> _cuGetErrorName;

    /// <summary>
    /// Initializes a new instance of the <see cref="CudaDriver" /> class.
    /// </summary>
    /// <param name="library">The handle of the loaded CUDA driver library.</param>
    private CudaDriver(IntPtr library) {
        _cuInit = (delegate* unmanaged<uint, int>)Export(library, "cuInit");
        _cuDriverGetVersion = (delegate* unmanaged<int*, int>)Export(library, "cuDriverGetVersion");
        _cuDeviceGetCount = (delegate* unmanaged<int*, int>)Export(library, "cuDeviceGetCount");
        _cuDeviceGet = (delegate* unmanaged<int*, int, int>)Export(library, "cuDeviceGet");
        _cuDeviceGetName = (delegate* unmanaged<byte*, int, int, int>)Export(library, "cuDeviceGetName");
        _cuDeviceGetAttribute = (delegate* unmanaged<int*, int, int, int>)Export(library, "cuDeviceGetAttribute");
        _cuDeviceTotalMem = (delegate* unmanaged<nuint*, int, int>)Export(library, "cuDeviceTotalMem_v2");
        _cuDevicePrimaryCtxRetain = (delegate* unmanaged<IntPtr*, int, int>)Export(library, "cuDevicePrimaryCtxRetain");
        _cuCtxSetCurrent = (delegate* unmanaged<IntPtr, int>)Export(library, "cuCtxSetCurrent");
        _cuCtxSynchronize = (delegate* unmanaged<int>)Export(library, "cuCtxSynchronize");
        _cuModuleLoadData = (delegate* unmanaged<IntPtr*, void*, int>)Export(library, "cuModuleLoadData");
        _cuModuleUnload = (delegate* unmanaged<IntPtr, int>)Export(library, "cuModuleUnload");
        _cuModuleGetFunction = (delegate* unmanaged<IntPtr*, IntPtr, byte*, int>)Export(library, "cuModuleGetFunction");
        _cuMemAlloc = (delegate* unmanaged<ulong*, nuint, int>)Export(library, "cuMemAlloc_v2");
        _cuMemFree = (delegate* unmanaged<ulong, int>)Export(library, "cuMemFree_v2");
        _cuMemcpyHtoD = (delegate* unmanaged<ulong, void*, nuint, int>)Export(library, "cuMemcpyHtoD_v2");
        _cuMemcpyDtoH = (delegate* unmanaged<void*, ulong, nuint, int>)Export(library, "cuMemcpyDtoH_v2");
        _cuMemsetD8 = (delegate* unmanaged<ulong, byte, nuint, int>)Export(library, "cuMemsetD8_v2");
        _cuLaunchKernel = (delegate* unmanaged<IntPtr, uint, uint, uint, uint, uint, uint, uint, IntPtr, void**, void**, int>)Export(library, "cuLaunchKernel");
        _cuGetErrorName = (delegate* unmanaged<int, byte**, int>)Export(library, "cuGetErrorName");
    }

    /// <summary>
    /// Tries to load the CUDA driver and bind every function used by Janus Compute.
    /// </summary>
    /// <param name="driver">The bound driver when successful.</param>
    /// <param name="failureReason">The reason for the failure, when unsuccessful.</param>
    /// <returns><c>true</c> if the driver was loaded and bound; otherwise, <c>false</c>.</returns>
    internal static bool TryCreate(out CudaDriver? driver, out string? failureReason) {
        driver = null;

        if (!NativeLibraryLocator.TryLoadCudaDriver(out var library, out var probed)) {
            failureReason = $"CUDA driver library not found (probed: {string.Join(", ", probed)}). Install an NVIDIA driver.";
            return false;
        }

        try {
            driver = new CudaDriver(library);
            failureReason = null;
            return true;
        } catch (EntryPointNotFoundException ex) {
            failureReason = $"CUDA driver is too old: {ex.Message}";
            return false;
        }
    }

    /// <summary>
    /// Gets the CUDA version supported by the installed driver without initializing CUDA.
    /// </summary>
    /// <returns>The driver CUDA version, or <c>null</c> when no driver is installed.</returns>
    internal static Version? TryGetDriverVersion() {
        if (!TryCreate(out var driver, out _) || driver!.DriverGetVersion(out var version) != Success)
            return null;
        return new Version(version / 1000, version % 1000 / 10);
    }

    /// <summary>Calls cuInit.</summary>
    /// <param name="flags">The initialization flags (must be 0).</param>
    /// <returns>The CUDA result code.</returns>
    internal int Init(uint flags) => _cuInit(flags);

    /// <summary>Calls cuDriverGetVersion.</summary>
    /// <param name="version">The driver version, encoded as 1000 * major + 10 * minor.</param>
    /// <returns>The CUDA result code.</returns>
    internal int DriverGetVersion(out int version) {
        int value;
        var result = _cuDriverGetVersion(&value);
        version = value;
        return result;
    }

    /// <summary>Calls cuDeviceGetCount.</summary>
    /// <param name="count">The number of CUDA devices.</param>
    /// <returns>The CUDA result code.</returns>
    internal int DeviceGetCount(out int count) {
        int value;
        var result = _cuDeviceGetCount(&value);
        count = value;
        return result;
    }

    /// <summary>Calls cuDeviceGet.</summary>
    /// <param name="device">The device handle.</param>
    /// <param name="ordinal">The device ordinal.</param>
    /// <returns>The CUDA result code.</returns>
    internal int DeviceGet(out int device, int ordinal) {
        int value;
        var result = _cuDeviceGet(&value, ordinal);
        device = value;
        return result;
    }

    /// <summary>Calls cuDeviceGetName.</summary>
    /// <param name="device">The device handle.</param>
    /// <returns>System.String.</returns>
    internal string DeviceGetName(int device) {
        var buffer = stackalloc byte[256];
        Check(_cuDeviceGetName(buffer, 256, device), "cuDeviceGetName");
        return Marshal.PtrToStringUTF8((IntPtr)buffer) ?? string.Empty;
    }

    /// <summary>Calls cuDeviceGetAttribute.</summary>
    /// <param name="attribute">The CU_DEVICE_ATTRIBUTE value.</param>
    /// <param name="device">The device handle.</param>
    /// <returns>System.Int32.</returns>
    internal int DeviceGetAttribute(int attribute, int device) {
        int value;
        Check(_cuDeviceGetAttribute(&value, attribute, device), "cuDeviceGetAttribute");
        return value;
    }

    /// <summary>Calls cuDeviceTotalMem_v2.</summary>
    /// <param name="device">The device handle.</param>
    /// <returns>System.UInt64.</returns>
    internal ulong DeviceTotalMemory(int device) {
        nuint value;
        Check(_cuDeviceTotalMem(&value, device), "cuDeviceTotalMem_v2");
        return value;
    }

    /// <summary>Calls cuDevicePrimaryCtxRetain.</summary>
    /// <param name="device">The device handle.</param>
    /// <returns>The primary context handle.</returns>
    internal IntPtr DevicePrimaryCtxRetain(int device) {
        IntPtr context;
        Check(_cuDevicePrimaryCtxRetain(&context, device), "cuDevicePrimaryCtxRetain");
        return context;
    }

    /// <summary>Calls cuCtxSetCurrent.</summary>
    /// <param name="context">The context to bind to the calling thread.</param>
    internal void CtxSetCurrent(IntPtr context) => Check(_cuCtxSetCurrent(context), "cuCtxSetCurrent");

    /// <summary>Calls cuCtxSynchronize.</summary>
    internal void CtxSynchronize() => Check(_cuCtxSynchronize(), "cuCtxSynchronize");

    /// <summary>Calls cuModuleLoadData with a CUBIN or null-terminated PTX image.</summary>
    /// <param name="moduleImage">The CUBIN or null-terminated PTX image.</param>
    /// <param name="unsupportedPtxHint">The hint reported when the driver is too old for the PTX.</param>
    /// <returns>The module handle.</returns>
    internal IntPtr ModuleLoadData(byte[] moduleImage, string unsupportedPtxHint) {
        IntPtr module;
        int result;
        fixed (byte* image = moduleImage)
            result = _cuModuleLoadData(&module, image);

        if (result == ErrorUnsupportedPtxVersion)
            ThrowError(result, "cuModuleLoadData", unsupportedPtxHint);

        Check(result, "cuModuleLoadData");
        return module;
    }

    /// <summary>Calls cuModuleUnload.</summary>
    /// <param name="module">The module handle.</param>
    internal void ModuleUnload(IntPtr module) => _cuModuleUnload(module);

    /// <summary>Calls cuModuleGetFunction.</summary>
    /// <param name="module">The module handle.</param>
    /// <param name="name">The name of the kernel function.</param>
    /// <returns>The function handle.</returns>
    internal IntPtr ModuleGetFunction(IntPtr module, string name) {
        IntPtr function;
        var nameBytes = Utf8.NullTerminated(name);
        int result;
        fixed (byte* namePtr = nameBytes)
            result = _cuModuleGetFunction(&function, module, namePtr);

        Check(result, "cuModuleGetFunction",
            $"Make sure the kernel is declared as extern \"C\" __global__ void {name}(...) so its name is not mangled.");
        return function;
    }

    /// <summary>Calls cuMemAlloc_v2.</summary>
    /// <param name="bytes">The number of bytes to allocate.</param>
    /// <returns>The device pointer.</returns>
    internal ulong MemAlloc(nuint bytes) {
        ulong pointer;
        Check(_cuMemAlloc(&pointer, bytes), "cuMemAlloc_v2");
        return pointer;
    }

    /// <summary>Calls cuMemFree_v2.</summary>
    /// <param name="pointer">The device pointer.</param>
    internal void MemFree(ulong pointer) => _cuMemFree(pointer);

    /// <summary>Calls cuMemcpyHtoD_v2.</summary>
    /// <param name="destination">The destination device pointer.</param>
    /// <param name="source">The source host pointer.</param>
    /// <param name="bytes">The number of bytes to copy.</param>
    internal void MemcpyHtoD(ulong destination, void* source, nuint bytes) => Check(_cuMemcpyHtoD(destination, source, bytes), "cuMemcpyHtoD_v2");

    /// <summary>Calls cuMemcpyDtoH_v2.</summary>
    /// <param name="destination">The destination host pointer.</param>
    /// <param name="source">The source device pointer.</param>
    /// <param name="bytes">The number of bytes to copy.</param>
    internal void MemcpyDtoH(void* destination, ulong source, nuint bytes) => Check(_cuMemcpyDtoH(destination, source, bytes), "cuMemcpyDtoH_v2");

    /// <summary>Calls cuMemsetD8_v2.</summary>
    /// <param name="destination">The destination device pointer.</param>
    /// <param name="value">The byte value to write.</param>
    /// <param name="bytes">The number of bytes to set.</param>
    internal void MemsetD8(ulong destination, byte value, nuint bytes) => Check(_cuMemsetD8(destination, value, bytes), "cuMemsetD8_v2");

    /// <summary>Calls cuLaunchKernel on the default stream.</summary>
    /// <param name="function">The kernel function handle.</param>
    /// <param name="gridX">The number of blocks.</param>
    /// <param name="blockX">The number of threads per block.</param>
    /// <param name="kernelParams">Array of pointers to each kernel argument value.</param>
    internal void LaunchKernel(IntPtr function, uint gridX, uint blockX, void** kernelParams) {
        Check(_cuLaunchKernel(function, gridX, 1, 1, blockX, 1, 1, 0, IntPtr.Zero, kernelParams, null), "cuLaunchKernel");
    }

    /// <summary>
    /// Gets the symbolic name of a CUDA error code.
    /// </summary>
    /// <param name="result">The CUDA result code.</param>
    /// <returns>System.String.</returns>
    internal string GetErrorName(int result) {
        byte* name = null;
        if (_cuGetErrorName(result, &name) == Success && name != null)
            return Marshal.PtrToStringUTF8((IntPtr)name) ?? $"CUDA_ERROR_{result}";
        return $"CUDA_ERROR_{result}";
    }

    /// <summary>
    /// Throws a <see cref="JanusCudaException" /> if <paramref name="result" /> is not CUDA_SUCCESS.
    /// </summary>
    /// <param name="result">The CUDA result code.</param>
    /// <param name="operation">The API function that was called.</param>
    /// <param name="hint">An optional hint that helps fix the problem.</param>
    /// <exception cref="JanusCudaException">The call failed.</exception>
    internal void Check(int result, string operation, string? hint = null) {
        if (result != Success)
            ThrowError(result, operation, hint);
    }

    /// <summary>
    /// Throws a <see cref="JanusCudaException" /> describing a failed call.
    /// </summary>
    /// <param name="result">The CUDA result code.</param>
    /// <param name="operation">The API function that was called.</param>
    /// <param name="hint">An optional hint that helps fix the problem.</param>
    /// <exception cref="JanusCudaException">Always.</exception>
    private void ThrowError(int result, string operation, string? hint) {
        throw new JanusCudaException(operation, result, GetErrorName(result), hint);
    }

    /// <summary>
    /// Resolves an exported function.
    /// </summary>
    /// <param name="library">The library handle.</param>
    /// <param name="name">The export name.</param>
    /// <returns>The function address.</returns>
    private static IntPtr Export(IntPtr library, string name) => NativeLibrary.GetExport(library, name);
}
