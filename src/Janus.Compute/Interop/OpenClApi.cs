// ============================================================================
// JanusCompute
// File: OpenClApi.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Function-pointer bindings for the subset of the OpenCL API used by Janus Compute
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
/// Binds the subset of the OpenCL API used by Janus Compute through unmanaged function pointers resolved
/// at runtime from the OpenCL ICD loader (<c>OpenCL.dll</c> or <c>libOpenCL.so.1</c>). The loader dispatches
/// each call to the vendor runtime that owns the device: Intel, NVIDIA, AMD, PoCL and others.
/// </summary>
internal sealed unsafe class OpenClApi {
    /// <summary>Environment variable that overrides the path of the OpenCL library.</summary>
    internal const string LibraryPathVariable = "JANUS_OPENCL_PATH";

    /// <summary>CL_SUCCESS.</summary>
    internal const int Success = 0;

    /// <summary>CL_DEVICE_NOT_FOUND.</summary>
    internal const int DeviceNotFound = -1;

    /// <summary>CL_BUILD_PROGRAM_FAILURE.</summary>
    internal const int BuildProgramFailure = -11;

    /// <summary>CL_PLATFORM_NOT_FOUND_KHR.</summary>
    internal const int PlatformNotFound = -1001;

    /// <summary>CL_DEVICE_TYPE_CPU.</summary>
    internal const ulong DeviceTypeCpu = 1 << 1;

    /// <summary>CL_DEVICE_TYPE_GPU.</summary>
    internal const ulong DeviceTypeGpu = 1 << 2;

    /// <summary>CL_DEVICE_TYPE_ACCELERATOR.</summary>
    internal const ulong DeviceTypeAccelerator = 1 << 3;

    /// <summary>CL_DEVICE_TYPE_ALL.</summary>
    internal const ulong DeviceTypeAll = 0xFFFFFFFF;

    /// <summary>CL_PLATFORM_VERSION.</summary>
    internal const uint PlatformVersion = 0x0901;

    /// <summary>CL_PLATFORM_NAME.</summary>
    internal const uint PlatformName = 0x0902;

    /// <summary>CL_PLATFORM_VENDOR.</summary>
    internal const uint PlatformVendor = 0x0903;

    /// <summary>CL_DEVICE_TYPE.</summary>
    internal const uint DeviceType = 0x1000;

    /// <summary>CL_DEVICE_MAX_COMPUTE_UNITS.</summary>
    internal const uint DeviceMaxComputeUnits = 0x1002;

    /// <summary>CL_DEVICE_MAX_WORK_GROUP_SIZE.</summary>
    internal const uint DeviceMaxWorkGroupSize = 0x1004;

    /// <summary>CL_DEVICE_GLOBAL_MEM_SIZE.</summary>
    internal const uint DeviceGlobalMemSize = 0x101F;

    /// <summary>CL_DEVICE_NAME.</summary>
    internal const uint DeviceName = 0x102B;

    /// <summary>CL_DEVICE_VENDOR.</summary>
    internal const uint DeviceVendor = 0x102C;

    /// <summary>CL_DRIVER_VERSION.</summary>
    internal const uint DriverVersion = 0x102D;

    /// <summary>CL_DEVICE_VERSION.</summary>
    internal const uint DeviceVersion = 0x102F;

    /// <summary>CL_DEVICE_HOST_UNIFIED_MEMORY.</summary>
    internal const uint DeviceHostUnifiedMemory = 0x1035;

    /// <summary>CL_DEVICE_OPENCL_C_VERSION.</summary>
    internal const uint DeviceOpenClCVersion = 0x103D;

    /// <summary>CL_PROGRAM_BUILD_LOG.</summary>
    internal const uint ProgramBuildLog = 0x1183;

    /// <summary>CL_KERNEL_WORK_GROUP_SIZE.</summary>
    internal const uint KernelWorkGroupSize = 0x11B0;

    /// <summary>CL_MEM_READ_WRITE.</summary>
    internal const ulong MemReadWrite = 1 << 0;

    /// <summary>CL_MEM_WRITE_ONLY.</summary>
    internal const ulong MemWriteOnly = 1 << 1;

    /// <summary>CL_MEM_READ_ONLY.</summary>
    internal const ulong MemReadOnly = 1 << 2;

    /// <summary>CL_MEM_COPY_HOST_PTR.</summary>
    internal const ulong MemCopyHostPtr = 1 << 5;

    /// <summary>Symbolic names of common OpenCL error codes.</summary>
    private static readonly Dictionary<int, string> ErrorNames = new() {
        [0] = "CL_SUCCESS", [-1] = "CL_DEVICE_NOT_FOUND", [-2] = "CL_DEVICE_NOT_AVAILABLE", [-3] = "CL_COMPILER_NOT_AVAILABLE",
        [-4] = "CL_MEM_OBJECT_ALLOCATION_FAILURE", [-5] = "CL_OUT_OF_RESOURCES", [-6] = "CL_OUT_OF_HOST_MEMORY",
        [-11] = "CL_BUILD_PROGRAM_FAILURE", [-30] = "CL_INVALID_VALUE", [-32] = "CL_INVALID_PLATFORM", [-33] = "CL_INVALID_DEVICE",
        [-34] = "CL_INVALID_CONTEXT", [-36] = "CL_INVALID_COMMAND_QUEUE", [-38] = "CL_INVALID_MEM_OBJECT", [-43] = "CL_INVALID_BUILD_OPTIONS",
        [-44] = "CL_INVALID_PROGRAM", [-45] = "CL_INVALID_PROGRAM_EXECUTABLE", [-46] = "CL_INVALID_KERNEL_NAME", [-48] = "CL_INVALID_KERNEL",
        [-49] = "CL_INVALID_ARG_INDEX", [-50] = "CL_INVALID_ARG_VALUE", [-51] = "CL_INVALID_ARG_SIZE", [-52] = "CL_INVALID_KERNEL_ARGS",
        [-53] = "CL_INVALID_WORK_DIMENSION", [-54] = "CL_INVALID_WORK_GROUP_SIZE", [-55] = "CL_INVALID_WORK_ITEM_SIZE",
        [-61] = "CL_INVALID_BUFFER_SIZE", [-63] = "CL_INVALID_GLOBAL_WORK_SIZE", [-1001] = "CL_PLATFORM_NOT_FOUND_KHR"
    };

    /// <summary>The clGetPlatformIDs function pointer.</summary>
    private readonly delegate* unmanaged<uint, IntPtr*, uint*, int> _clGetPlatformIDs;

    /// <summary>The clGetPlatformInfo function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, uint, nuint, void*, nuint*, int> _clGetPlatformInfo;

    /// <summary>The clGetDeviceIDs function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, ulong, uint, IntPtr*, uint*, int> _clGetDeviceIDs;

    /// <summary>The clGetDeviceInfo function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, uint, nuint, void*, nuint*, int> _clGetDeviceInfo;

    /// <summary>The clCreateContext function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr*, uint, IntPtr*, IntPtr, IntPtr, int*, IntPtr> _clCreateContext;

    /// <summary>The clCreateCommandQueue function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, IntPtr, ulong, int*, IntPtr> _clCreateCommandQueue;

    /// <summary>The clCreateProgramWithSource function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, uint, byte**, nuint*, int*, IntPtr> _clCreateProgramWithSource;

    /// <summary>The clBuildProgram function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, uint, IntPtr*, byte*, IntPtr, IntPtr, int> _clBuildProgram;

    /// <summary>The clGetProgramBuildInfo function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, IntPtr, uint, nuint, void*, nuint*, int> _clGetProgramBuildInfo;

    /// <summary>The clReleaseProgram function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, int> _clReleaseProgram;

    /// <summary>The clCreateKernel function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, byte*, int*, IntPtr> _clCreateKernel;

    /// <summary>The clGetKernelWorkGroupInfo function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, IntPtr, uint, nuint, void*, nuint*, int> _clGetKernelWorkGroupInfo;

    /// <summary>The clSetKernelArg function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, uint, nuint, void*, int> _clSetKernelArg;

    /// <summary>The clCreateBuffer function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, ulong, nuint, void*, int*, IntPtr> _clCreateBuffer;

    /// <summary>The clReleaseMemObject function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, int> _clReleaseMemObject;

    /// <summary>The clEnqueueFillBuffer function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, IntPtr, void*, nuint, nuint, nuint, uint, IntPtr*, IntPtr*, int> _clEnqueueFillBuffer;

    /// <summary>The clEnqueueNDRangeKernel function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, IntPtr, uint, nuint*, nuint*, nuint*, uint, IntPtr*, IntPtr*, int> _clEnqueueNDRangeKernel;

    /// <summary>The clEnqueueReadBuffer function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, IntPtr, uint, nuint, nuint, void*, uint, IntPtr*, IntPtr*, int> _clEnqueueReadBuffer;

    /// <summary>The clFinish function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, int> _clFinish;

    /// <summary>
    /// Initializes a new instance of the <see cref="OpenClApi" /> class.
    /// </summary>
    /// <param name="library">The handle of the loaded OpenCL library.</param>
    private OpenClApi(IntPtr library) {
        _clGetPlatformIDs = (delegate* unmanaged<uint, IntPtr*, uint*, int>)NativeLibrary.GetExport(library, "clGetPlatformIDs");
        _clGetPlatformInfo = (delegate* unmanaged<IntPtr, uint, nuint, void*, nuint*, int>)NativeLibrary.GetExport(library, "clGetPlatformInfo");
        _clGetDeviceIDs = (delegate* unmanaged<IntPtr, ulong, uint, IntPtr*, uint*, int>)NativeLibrary.GetExport(library, "clGetDeviceIDs");
        _clGetDeviceInfo = (delegate* unmanaged<IntPtr, uint, nuint, void*, nuint*, int>)NativeLibrary.GetExport(library, "clGetDeviceInfo");
        _clCreateContext = (delegate* unmanaged<IntPtr*, uint, IntPtr*, IntPtr, IntPtr, int*, IntPtr>)NativeLibrary.GetExport(library, "clCreateContext");
        _clCreateCommandQueue = (delegate* unmanaged<IntPtr, IntPtr, ulong, int*, IntPtr>)NativeLibrary.GetExport(library, "clCreateCommandQueue");
        _clCreateProgramWithSource = (delegate* unmanaged<IntPtr, uint, byte**, nuint*, int*, IntPtr>)NativeLibrary.GetExport(library, "clCreateProgramWithSource");
        _clBuildProgram = (delegate* unmanaged<IntPtr, uint, IntPtr*, byte*, IntPtr, IntPtr, int>)NativeLibrary.GetExport(library, "clBuildProgram");
        _clGetProgramBuildInfo = (delegate* unmanaged<IntPtr, IntPtr, uint, nuint, void*, nuint*, int>)NativeLibrary.GetExport(library, "clGetProgramBuildInfo");
        _clReleaseProgram = (delegate* unmanaged<IntPtr, int>)NativeLibrary.GetExport(library, "clReleaseProgram");
        _clCreateKernel = (delegate* unmanaged<IntPtr, byte*, int*, IntPtr>)NativeLibrary.GetExport(library, "clCreateKernel");
        _clGetKernelWorkGroupInfo = (delegate* unmanaged<IntPtr, IntPtr, uint, nuint, void*, nuint*, int>)NativeLibrary.GetExport(library, "clGetKernelWorkGroupInfo");
        _clSetKernelArg = (delegate* unmanaged<IntPtr, uint, nuint, void*, int>)NativeLibrary.GetExport(library, "clSetKernelArg");
        _clCreateBuffer = (delegate* unmanaged<IntPtr, ulong, nuint, void*, int*, IntPtr>)NativeLibrary.GetExport(library, "clCreateBuffer");
        _clReleaseMemObject = (delegate* unmanaged<IntPtr, int>)NativeLibrary.GetExport(library, "clReleaseMemObject");
        _clEnqueueFillBuffer = (delegate* unmanaged<IntPtr, IntPtr, void*, nuint, nuint, nuint, uint, IntPtr*, IntPtr*, int>)NativeLibrary.GetExport(library, "clEnqueueFillBuffer");
        _clEnqueueNDRangeKernel = (delegate* unmanaged<IntPtr, IntPtr, uint, nuint*, nuint*, nuint*, uint, IntPtr*, IntPtr*, int>)NativeLibrary.GetExport(library, "clEnqueueNDRangeKernel");
        _clEnqueueReadBuffer = (delegate* unmanaged<IntPtr, IntPtr, uint, nuint, nuint, void*, uint, IntPtr*, IntPtr*, int>)NativeLibrary.GetExport(library, "clEnqueueReadBuffer");
        _clFinish = (delegate* unmanaged<IntPtr, int>)NativeLibrary.GetExport(library, "clFinish");
    }

    /// <summary>
    /// Tries to load the OpenCL ICD loader and bind every function used by Janus Compute.
    /// </summary>
    /// <param name="api">The bound API when successful.</param>
    /// <param name="failureReason">The reason for the failure, when unsuccessful.</param>
    /// <returns><c>true</c> if OpenCL was loaded and bound; otherwise, <c>false</c>.</returns>
    internal static bool TryCreate(out OpenClApi? api, out string? failureReason) {
        api = null;
        var probed = new List<string>();

        foreach (var candidate in GetLibraryCandidates()) {
            probed.Add(candidate);
            if (!NativeLibrary.TryLoad(candidate, out var library))
                continue;

            try {
                api = new OpenClApi(library);
                failureReason = null;
                return true;
            } catch (EntryPointNotFoundException ex) {
                failureReason = $"OpenCL library {candidate} is too old (OpenCL 1.2 or later is required): {ex.Message}";
                return false;
            }
        }

        failureReason = $"OpenCL library not found (probed: {string.Join(", ", probed)}). Install a GPU driver with OpenCL support.";
        return false;
    }

    /// <summary>
    /// Gets the candidate names and paths of the OpenCL ICD loader.
    /// </summary>
    /// <returns>The candidates, in probing order.</returns>
    internal static IEnumerable<string> GetLibraryCandidates() {
        if (Environment.GetEnvironmentVariable(LibraryPathVariable) is { Length: > 0 } overridePath)
            yield return overridePath;

        if (OperatingSystem.IsWindows()) {
            yield return "OpenCL.dll";
        } else if (OperatingSystem.IsMacOS()) {
            yield return "/System/Library/Frameworks/OpenCL.framework/OpenCL";
        } else {
            yield return "libOpenCL.so.1";
            yield return "libOpenCL.so";
        }
    }

    /// <summary>
    /// Gets the symbolic name of an OpenCL error code.
    /// </summary>
    /// <param name="code">The error code.</param>
    /// <returns>System.String.</returns>
    internal static string GetErrorName(int code) => ErrorNames.TryGetValue(code, out var name) ? name : $"CL_ERROR_{code}";

    /// <summary>
    /// Gets every platform.
    /// </summary>
    /// <returns>The platform handles; empty when no OpenCL runtime is installed.</returns>
    internal IntPtr[] GetPlatforms() {
        uint count;
        var result = _clGetPlatformIDs(0, null, &count);
        if (result == PlatformNotFound || count == 0)
            return [];
        Check(result, "clGetPlatformIDs");

        var platforms = new IntPtr[count];
        fixed (IntPtr* pointer = platforms)
            Check(_clGetPlatformIDs(count, pointer, null), "clGetPlatformIDs");
        return platforms;
    }

    /// <summary>
    /// Gets the devices of a platform.
    /// </summary>
    /// <param name="platform">The platform.</param>
    /// <returns>The device handles; empty when the platform has none.</returns>
    internal IntPtr[] GetDevices(IntPtr platform) {
        uint count;
        var result = _clGetDeviceIDs(platform, DeviceTypeAll, 0, null, &count);
        if (result == DeviceNotFound || count == 0)
            return [];
        Check(result, "clGetDeviceIDs");

        var devices = new IntPtr[count];
        fixed (IntPtr* pointer = devices)
            Check(_clGetDeviceIDs(platform, DeviceTypeAll, count, pointer, null), "clGetDeviceIDs");
        return devices;
    }

    /// <summary>
    /// Gets a string platform property.
    /// </summary>
    /// <param name="platform">The platform.</param>
    /// <param name="parameter">The CL_PLATFORM_* parameter.</param>
    /// <returns>System.String.</returns>
    internal string GetPlatformString(IntPtr platform, uint parameter) {
        nuint size;
        Check(_clGetPlatformInfo(platform, parameter, 0, null, &size), "clGetPlatformInfo");
        var buffer = new byte[(int)size];
        fixed (byte* pointer = buffer)
            Check(_clGetPlatformInfo(platform, parameter, size, pointer, null), "clGetPlatformInfo");
        return Utf8.Decode(buffer).Trim();
    }

    /// <summary>
    /// Gets a string device property.
    /// </summary>
    /// <param name="device">The device.</param>
    /// <param name="parameter">The CL_DEVICE_* parameter.</param>
    /// <returns>System.String.</returns>
    internal string GetDeviceString(IntPtr device, uint parameter) {
        nuint size;
        Check(_clGetDeviceInfo(device, parameter, 0, null, &size), "clGetDeviceInfo");
        var buffer = new byte[(int)size];
        fixed (byte* pointer = buffer)
            Check(_clGetDeviceInfo(device, parameter, size, pointer, null), "clGetDeviceInfo");
        return Utf8.Decode(buffer).Trim();
    }

    /// <summary>
    /// Gets a fixed-size device property.
    /// </summary>
    /// <typeparam name="T">The property type.</typeparam>
    /// <param name="device">The device.</param>
    /// <param name="parameter">The CL_DEVICE_* parameter.</param>
    /// <returns>The value.</returns>
    internal T GetDeviceValue<T>(IntPtr device, uint parameter) where T : unmanaged {
        T value;
        Check(_clGetDeviceInfo(device, parameter, (nuint)sizeof(T), &value, null), "clGetDeviceInfo");
        return value;
    }

    /// <summary>
    /// Creates a context for one device.
    /// </summary>
    /// <param name="device">The device.</param>
    /// <returns>The context handle.</returns>
    internal IntPtr CreateContext(IntPtr device) {
        int error;
        var context = _clCreateContext(null, 1, &device, IntPtr.Zero, IntPtr.Zero, &error);
        Check(error, "clCreateContext");
        return context;
    }

    /// <summary>
    /// Creates an in-order command queue.
    /// </summary>
    /// <param name="context">The context.</param>
    /// <param name="device">The device.</param>
    /// <returns>The command queue handle.</returns>
    internal IntPtr CreateCommandQueue(IntPtr context, IntPtr device) {
        int error;
        var queue = _clCreateCommandQueue(context, device, 0, &error);
        Check(error, "clCreateCommandQueue");
        return queue;
    }

    /// <summary>
    /// Creates and builds a program from source.
    /// </summary>
    /// <param name="context">The context.</param>
    /// <param name="device">The device to build for.</param>
    /// <param name="source">The OpenCL C source.</param>
    /// <param name="options">The build options.</param>
    /// <param name="program">The program handle when the build succeeds.</param>
    /// <param name="log">The build log.</param>
    /// <returns><c>true</c> if the build succeeded; otherwise, <c>false</c>.</returns>
    internal bool BuildProgram(IntPtr context, IntPtr device, string source, string options, out IntPtr program, out string log) {
        var sourceBytes = Utf8.NullTerminated(source);
        var optionBytes = Utf8.NullTerminated(options);
        int error;

        fixed (byte* src = sourceBytes) {
            var strings = src;
            program = _clCreateProgramWithSource(context, 1, &strings, null, &error);
        }

        Check(error, "clCreateProgramWithSource");

        int result;
        fixed (byte* opts = optionBytes)
            result = _clBuildProgram(program, 1, &device, opts, IntPtr.Zero, IntPtr.Zero);

        log = GetBuildLog(program, device);

        if (result == BuildProgramFailure || result == -43) {
            _clReleaseProgram(program);
            program = IntPtr.Zero;
            if (result == -43)
                log = $"Invalid build options '{options}'.{Environment.NewLine}{log}";
            return false;
        }

        Check(result, "clBuildProgram");
        return true;
    }

    /// <summary>
    /// Creates a kernel object from a built program.
    /// </summary>
    /// <param name="program">The program.</param>
    /// <param name="name">The kernel function name.</param>
    /// <returns>The kernel handle.</returns>
    internal IntPtr CreateKernel(IntPtr program, string name) {
        var nameBytes = Utf8.NullTerminated(name);
        int error;
        IntPtr kernel;
        fixed (byte* pointer = nameBytes)
            kernel = _clCreateKernel(program, pointer, &error);

        Check(error, "clCreateKernel", $"Make sure the OpenCL source declares __kernel void {name}(...).");
        return kernel;
    }

    /// <summary>
    /// Gets the largest work-group size the device supports for a kernel.
    /// </summary>
    /// <param name="kernel">The kernel.</param>
    /// <param name="device">The device.</param>
    /// <returns>The maximum work-group size.</returns>
    internal nuint GetKernelWorkGroupSize(IntPtr kernel, IntPtr device) {
        nuint size;
        Check(_clGetKernelWorkGroupInfo(kernel, device, KernelWorkGroupSize, (nuint)sizeof(nuint), &size, null), "clGetKernelWorkGroupInfo");
        return size;
    }

    /// <summary>
    /// Sets a kernel argument.
    /// </summary>
    /// <param name="kernel">The kernel.</param>
    /// <param name="index">The argument index.</param>
    /// <param name="size">The size of the value, in bytes.</param>
    /// <param name="value">A pointer to the value.</param>
    internal void SetKernelArg(IntPtr kernel, uint index, nuint size, void* value) {
        Check(_clSetKernelArg(kernel, index, size, value), "clSetKernelArg",
            $"Check that kernel parameter {index} matches the C# parameter type (OpenCL kernels cannot take bool; use int).");
    }

    /// <summary>
    /// Creates a buffer.
    /// </summary>
    /// <param name="context">The context.</param>
    /// <param name="flags">The CL_MEM_* flags.</param>
    /// <param name="size">The size in bytes.</param>
    /// <param name="host">The host data to copy when <c>CL_MEM_COPY_HOST_PTR</c> is set.</param>
    /// <returns>The buffer handle.</returns>
    internal IntPtr CreateBuffer(IntPtr context, ulong flags, nuint size, void* host) {
        int error;
        var buffer = _clCreateBuffer(context, flags, size, host, &error);
        Check(error, "clCreateBuffer");
        return buffer;
    }

    /// <summary>
    /// Releases a buffer.
    /// </summary>
    /// <param name="buffer">The buffer.</param>
    internal void ReleaseMemObject(IntPtr buffer) => _clReleaseMemObject(buffer);

    /// <summary>
    /// Fills a buffer with zeros.
    /// </summary>
    /// <param name="queue">The command queue.</param>
    /// <param name="buffer">The buffer.</param>
    /// <param name="size">The size in bytes.</param>
    internal void ZeroBuffer(IntPtr queue, IntPtr buffer, nuint size) {
        byte zero = 0;
        Check(_clEnqueueFillBuffer(queue, buffer, &zero, 1, 0, size, 0, null, null), "clEnqueueFillBuffer");
    }

    /// <summary>
    /// Enqueues a one-dimensional kernel launch.
    /// </summary>
    /// <param name="queue">The command queue.</param>
    /// <param name="kernel">The kernel.</param>
    /// <param name="globalSize">The total number of work-items (a multiple of <paramref name="localSize" />).</param>
    /// <param name="localSize">The work-group size.</param>
    internal void EnqueueKernel(IntPtr queue, IntPtr kernel, nuint globalSize, nuint localSize) {
        Check(_clEnqueueNDRangeKernel(queue, kernel, 1, null, &globalSize, &localSize, 0, null, null), "clEnqueueNDRangeKernel");
    }

    /// <summary>
    /// Reads a buffer back to host memory and waits for the read to finish.
    /// </summary>
    /// <param name="queue">The command queue.</param>
    /// <param name="buffer">The buffer.</param>
    /// <param name="size">The size in bytes.</param>
    /// <param name="host">The destination host memory.</param>
    internal void ReadBuffer(IntPtr queue, IntPtr buffer, nuint size, void* host) {
        Check(_clEnqueueReadBuffer(queue, buffer, 1, 0, size, host, 0, null, null), "clEnqueueReadBuffer");
    }

    /// <summary>
    /// Waits until every command in a queue has finished.
    /// </summary>
    /// <param name="queue">The command queue.</param>
    internal void Finish(IntPtr queue) => Check(_clFinish(queue), "clFinish");

    /// <summary>
    /// Reads the build log of a program.
    /// </summary>
    /// <param name="program">The program.</param>
    /// <param name="device">The device.</param>
    /// <returns>System.String.</returns>
    private string GetBuildLog(IntPtr program, IntPtr device) {
        nuint size;
        if (_clGetProgramBuildInfo(program, device, ProgramBuildLog, 0, null, &size) != Success || size <= 1)
            return string.Empty;

        var buffer = new byte[(int)size];
        fixed (byte* pointer = buffer) {
            if (_clGetProgramBuildInfo(program, device, ProgramBuildLog, size, pointer, null) != Success)
                return string.Empty;
        }

        return Utf8.Decode(buffer).Trim();
    }

    /// <summary>
    /// Throws a <see cref="JanusOpenClException" /> if <paramref name="result" /> is not CL_SUCCESS.
    /// </summary>
    /// <param name="result">The OpenCL result code.</param>
    /// <param name="operation">The API function that was called.</param>
    /// <param name="hint">An optional hint that helps fix the problem.</param>
    /// <exception cref="JanusOpenClException">The call failed.</exception>
    internal static void Check(int result, string operation, string? hint = null) {
        if (result != Success)
            throw new JanusOpenClException(operation, result, GetErrorName(result), hint);
    }
}
