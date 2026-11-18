// ============================================================================
// JanusCompute
// File: JanusRuntime.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Runtime entry point: GPU discovery, execution mode resolution, kernel caching and launch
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
/// Runtime entry point for Janus Compute: backend discovery, execution mode resolution, kernel caching and launch.
/// Generated code calls into this class; applications use it to configure behavior and to compile kernels
/// whose source is built at runtime.
/// </summary>
/// <remarks>
/// Kernels run on the first backend in <see cref="BackendOrder" /> that is available and for which the kernel
/// has source: by default CUDA (NVIDIA GPUs), then OpenCL (Intel GPUs first), then the C# reference
/// implementation on the CPU.
/// </remarks>
public static class JanusRuntime {
    /// <summary>
    /// Environment variable that overrides the execution mode of every kernel (<c>Auto</c>, <c>Gpu</c>, <c>Cpu</c> or <c>Verify</c>).
    /// </summary>
    public const string ModeVariable = "JANUS_MODE";

    /// <summary>
    /// Environment variable that sets the module cache directory. Use <c>none</c> to disable disk caching.
    /// </summary>
    public const string CacheDirectoryVariable = "JANUS_CACHE_DIR";

    /// <summary>
    /// Environment variable that sets <see cref="DebugInfo" /> (<c>none</c>, <c>lineinfo</c> or <c>full</c>).
    /// </summary>
    public const string KernelDebugVariable = "JANUS_KERNEL_DEBUG";

    /// <summary>
    /// Environment variable that sets <see cref="KernelSourceDirectory" />.
    /// </summary>
    public const string KernelSourceDirectoryVariable = "JANUS_KERNEL_SOURCE_DIR";

    /// <summary>
    /// Environment variable that sets <see cref="BackendOrder" />, as a comma-separated list such as <c>opencl</c> or <c>opencl,cuda</c>.
    /// </summary>
    public const string BackendVariable = "JANUS_BACKEND";

    /// <summary>
    /// Environment variable that sets <see cref="OpenClDeviceSelector" /> (<c>gpu</c>, <c>cpu</c>, <c>any</c>, or part of a device name).
    /// </summary>
    public const string OpenClDeviceVariable = "JANUS_OPENCL_DEVICE";

    /// <summary>
    /// The default backend order.
    /// </summary>
    private static readonly ComputeBackend[] DefaultBackendOrder = [ComputeBackend.Cuda, ComputeBackend.OpenCl];

    /// <summary>
    /// Backing field of <see cref="OpenClDeviceSelector" />.
    /// </summary>
    private static string _openClDeviceSelector;

    /// <summary>
    /// Backing field of <see cref="BackendOrder" />.
    /// </summary>
    private static IReadOnlyList<ComputeBackend> _backendOrder;

    /// <summary>
    /// Initializes static members of the <see cref="JanusRuntime" /> class.
    /// </summary>
    static JanusRuntime() {
        var configured = Environment.GetEnvironmentVariable(CacheDirectoryVariable);
        CacheDirectory = configured switch {
            null or "" => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "JanusCompute", "ptx"),
            _ when configured.Equals("none", StringComparison.OrdinalIgnoreCase) => null,
            _ => configured
        };

        DebugInfo = Enum.TryParse<KernelDebugInfo>(Environment.GetEnvironmentVariable(KernelDebugVariable), ignoreCase: true, out var debug)
            ? debug
            : KernelDebugInfo.None;

        var sourceDirectory = Environment.GetEnvironmentVariable(KernelSourceDirectoryVariable);
        KernelSourceDirectory = string.IsNullOrEmpty(sourceDirectory)
            ? Path.Combine(Path.GetTempPath(), "JanusCompute", "sources")
            : sourceDirectory;

        _backendOrder = ParseBackendOrder(Environment.GetEnvironmentVariable(BackendVariable)) ?? DefaultBackendOrder;
        _openClDeviceSelector = Environment.GetEnvironmentVariable(OpenClDeviceVariable) is { Length: > 0 } selector ? selector : "gpu";
    }

    /// <summary>
    /// Gets or sets an execution mode that overrides the mode of every kernel. Takes precedence over
    /// the <c>JANUS_MODE</c> environment variable and <see cref="JanusKernelAttribute.Mode" />.
    /// </summary>
    /// <value>The mode override, or <c>null</c> to use the environment variable or the attribute.</value>
    public static ExecutionMode? ModeOverride { get; set; }

    /// <summary>
    /// Gets or sets the directory used to cache compiled CUDA modules. <c>null</c> disables disk caching.
    /// </summary>
    /// <value>The cache directory.</value>
    public static string? CacheDirectory { get; set; }

    /// <summary>
    /// Gets or sets a callback that receives diagnostic messages (device selection, compilations, cache hits, verification).
    /// </summary>
    /// <value>The log callback.</value>
    public static Action<string>? Log { get; set; }

    /// <summary>
    /// Gets or sets the debug information compiled into kernels for debuggers and profilers (Nsight, VTune, GDB).
    /// Set it before the first kernel call; kernels already compiled keep their settings.
    /// </summary>
    /// <value>The debug information level. Defaults to the <c>JANUS_KERNEL_DEBUG</c> environment variable, or <see cref="KernelDebugInfo.None" />.</value>
    public static KernelDebugInfo DebugInfo { get; set; }

    /// <summary>
    /// Gets or sets the directory where kernel sources are written when <see cref="DebugInfo" /> is enabled,
    /// so debuggers and profilers can open them.
    /// </summary>
    /// <value>The kernel source directory. Defaults to <c>%TEMP%/JanusCompute/sources</c>.</value>
    public static string KernelSourceDirectory { get; set; }

    /// <summary>
    /// Gets or sets the order in which backends are tried. A kernel runs on the first backend that is available
    /// and for which it has source. Backends not in the list are never used.
    /// </summary>
    /// <value>The backend order. Defaults to the <c>JANUS_BACKEND</c> environment variable, or CUDA then OpenCL.</value>
    /// <exception cref="System.ArgumentException">The list is empty.</exception>
    public static IReadOnlyList<ComputeBackend> BackendOrder {
        get => _backendOrder;
        set {
            ArgumentNullException.ThrowIfNull(value);
            if (value.Count == 0)
                throw new ArgumentException("At least one backend is required.", nameof(value));
            _backendOrder = value.Distinct().ToArray();
        }
    }

    /// <summary>
    /// Gets or sets which OpenCL device is used: <c>gpu</c> (default, Intel GPUs first), <c>cpu</c>, <c>any</c>,
    /// or part of a device, vendor or platform name such as <c>Arc</c>. Changing it selects the device again.
    /// </summary>
    /// <value>The OpenCL device selector.</value>
    public static string OpenClDeviceSelector {
        get => _openClDeviceSelector;
        set {
            ArgumentException.ThrowIfNullOrWhiteSpace(value);
            _openClDeviceSelector = value;
            OpenClBackend.Instance.Reset();
        }
    }

    /// <summary>
    /// Gets a value indicating whether at least one backend in <see cref="BackendOrder" /> can run kernels.
    /// </summary>
    /// <value><c>true</c> if kernels can run on a GPU; otherwise, <c>false</c>.</value>
    public static bool IsGpuAvailable => BackendOrder.Any(b => GetProvider(b).IsAvailable);

    /// <summary>
    /// Gets the NVIDIA GPU used by the CUDA backend.
    /// </summary>
    /// <value>The device, or <c>null</c> when no NVIDIA GPU is available.</value>
    public static GpuDevice? Device => CudaBackend.Instance.Device;

    /// <summary>
    /// Gets the OpenCL device used by the OpenCL backend.
    /// </summary>
    /// <value>The device, or <c>null</c> when no OpenCL device matches <see cref="OpenClDeviceSelector" />.</value>
    public static OpenClDevice? OpenClDevice => OpenClBackend.Instance.Device;

    /// <summary>
    /// Gets the reasons the backends in <see cref="BackendOrder" /> cannot run kernels.
    /// </summary>
    /// <value>The reasons, or <c>null</c> when <see cref="IsGpuAvailable" /> is <c>true</c>.</value>
    public static string? GpuUnavailableReason => IsGpuAvailable
        ? null
        : string.Join(" ", BackendOrder.Select(b => $"{b}: {GetProvider(b).UnavailableReason}"));

    /// <summary>
    /// Gets the status of every backend, in <see cref="BackendOrder" /> order.
    /// </summary>
    /// <returns>The backend statuses.</returns>
    public static IReadOnlyList<BackendStatus> GetBackendStatus() {
        return BackendOrder.Select(b => {
            var provider = GetProvider(b);
            return new BackendStatus(b, provider.IsAvailable, provider.IsAvailable ? provider.DeviceDescription : provider.UnavailableReason);
        }).ToList();
    }

    /// <summary>
    /// Lists every OpenCL device on the machine, whatever <see cref="OpenClDeviceSelector" /> is.
    /// </summary>
    /// <returns>The devices; empty when OpenCL is not installed.</returns>
    public static IReadOnlyList<OpenClDevice> GetOpenClDevices() => OpenClBackend.Instance.GetAllDevices();

    /// <summary>
    /// Selects the backend a kernel runs on: the first in <see cref="BackendOrder" /> that is available and for which
    /// the kernel has source.
    /// </summary>
    /// <param name="descriptor">The kernel descriptor.</param>
    /// <returns>The backend, or <c>null</c> when the kernel cannot run on any available backend.</returns>
    public static ComputeBackend? SelectBackend(KernelDescriptor descriptor) {
        ArgumentNullException.ThrowIfNull(descriptor);
        foreach (var backend in BackendOrder) {
            if (descriptor.HasSourceFor(backend) && GetProvider(backend).IsAvailable)
                return backend;
        }

        return null;
    }

    /// <summary>
    /// Resolves the mode a call actually runs in, based on whether any backend is available. Never returns <see cref="ExecutionMode.Auto" />.
    /// </summary>
    /// <param name="requested">The mode requested by the kernel attribute.</param>
    /// <param name="workItems">The number of work items of the call.</param>
    /// <param name="minimumGpuWorkItems">The minimum number of work items for which <see cref="ExecutionMode.Auto" /> uses the GPU.</param>
    /// <returns>The resolved <see cref="ExecutionMode" />: <see cref="ExecutionMode.Gpu" />, <see cref="ExecutionMode.Cpu" /> or <see cref="ExecutionMode.Verify" />.</returns>
    /// <exception cref="JanusGpuUnavailableException">The GPU is required but not available.</exception>
    public static ExecutionMode ResolveMode(ExecutionMode requested, long workItems = long.MaxValue, long minimumGpuWorkItems = 0) {
        return Resolve(requested, workItems, minimumGpuWorkItems, IsGpuAvailable, () => GpuUnavailableReason);
    }

    /// <summary>
    /// Resolves the mode a kernel call actually runs in, taking into account which backends the kernel has source for.
    /// Never returns <see cref="ExecutionMode.Auto" />. Called by generated code.
    /// </summary>
    /// <param name="descriptor">The kernel descriptor.</param>
    /// <param name="requested">The mode requested by the kernel attribute.</param>
    /// <param name="workItems">The number of work items of the call.</param>
    /// <param name="minimumGpuWorkItems">The minimum number of work items for which <see cref="ExecutionMode.Auto" /> uses the GPU.</param>
    /// <returns>The resolved <see cref="ExecutionMode" />: <see cref="ExecutionMode.Gpu" />, <see cref="ExecutionMode.Cpu" /> or <see cref="ExecutionMode.Verify" />.</returns>
    /// <exception cref="JanusGpuUnavailableException">The GPU is required but no backend can run this kernel.</exception>
    public static ExecutionMode ResolveMode(KernelDescriptor descriptor, ExecutionMode requested, long workItems, long minimumGpuWorkItems) {
        ArgumentNullException.ThrowIfNull(descriptor);
        return Resolve(requested, workItems, minimumGpuWorkItems, SelectBackend(descriptor) is not null, () => DescribeUnavailable(descriptor));
    }

    /// <summary>
    /// Compiles (or fetches from cache) a kernel and loads it on the backend selected by <see cref="SelectBackend" />.
    /// </summary>
    /// <param name="descriptor">The kernel descriptor.</param>
    /// <returns>The loaded <see cref="CompiledKernel" />.</returns>
    /// <exception cref="JanusGpuUnavailableException">No backend can run this kernel.</exception>
    /// <exception cref="JanusCompilationException">The source failed to compile.</exception>
    public static CompiledKernel GetKernel(KernelDescriptor descriptor) {
        ArgumentNullException.ThrowIfNull(descriptor);
        var backend = SelectBackend(descriptor) ?? throw new JanusGpuUnavailableException(DescribeUnavailable(descriptor));
        return GetProvider(backend).GetKernel(descriptor);
    }

    /// <summary>
    /// Compiles (or fetches from cache) a kernel and loads it on a specific backend.
    /// </summary>
    /// <param name="descriptor">The kernel descriptor.</param>
    /// <param name="backend">The backend.</param>
    /// <returns>The loaded <see cref="CompiledKernel" />.</returns>
    /// <exception cref="System.ArgumentException">The kernel has no source for <paramref name="backend" />.</exception>
    /// <exception cref="JanusGpuUnavailableException">The backend is not available.</exception>
    public static CompiledKernel GetKernel(KernelDescriptor descriptor, ComputeBackend backend) {
        ArgumentNullException.ThrowIfNull(descriptor);
        if (!descriptor.HasSourceFor(backend))
            throw new ArgumentException($"Kernel '{descriptor.Name}' has no {backend} source.", nameof(backend));

        var provider = GetProvider(backend);
        if (!provider.IsAvailable)
            throw new JanusGpuUnavailableException($"{backend} is not available: {provider.UnavailableReason}");
        return provider.GetKernel(descriptor);
    }

    /// <summary>
    /// Compiles a CUDA kernel from source and loads it on the NVIDIA GPU. Convenience overload of
    /// <see cref="GetKernel(KernelDescriptor, ComputeBackend)" /> for source that is built at runtime.
    /// </summary>
    /// <param name="name">A display name used in diagnostics.</param>
    /// <param name="entryPoint">The name of the <c>extern "C" __global__</c> function.</param>
    /// <param name="source">The CUDA C++ source.</param>
    /// <param name="threadsPerBlock">The number of threads per block.</param>
    /// <returns>The loaded <see cref="CompiledKernel" />.</returns>
    public static CompiledKernel Compile(string name, string entryPoint, string source, int threadsPerBlock = 256) {
        return GetKernel(new KernelDescriptor(name, entryPoint, source, threadsPerBlock: threadsPerBlock), ComputeBackend.Cuda);
    }

    /// <summary>
    /// Compiles an OpenCL kernel from source and loads it on the selected OpenCL device. Convenience overload of
    /// <see cref="GetKernel(KernelDescriptor, ComputeBackend)" /> for source that is built at runtime.
    /// </summary>
    /// <param name="name">A display name used in diagnostics.</param>
    /// <param name="entryPoint">The name of the <c>__kernel</c> function.</param>
    /// <param name="source">The OpenCL C source.</param>
    /// <param name="workGroupSize">The number of work-items per work-group.</param>
    /// <returns>The loaded <see cref="CompiledKernel" />.</returns>
    public static CompiledKernel CompileOpenCl(string name, string entryPoint, string source, int workGroupSize = 256) {
        return GetKernel(KernelDescriptor.ForOpenCl(name, entryPoint, source, workGroupSize: workGroupSize), ComputeBackend.OpenCl);
    }

    /// <summary>
    /// Compiles, loads and launches a kernel with one thread per work item. Called by generated code.
    /// </summary>
    /// <param name="descriptor">The kernel descriptor.</param>
    /// <param name="workItems">The number of threads to launch.</param>
    /// <param name="arguments">The kernel arguments, in parameter order.</param>
    public static void Launch(KernelDescriptor descriptor, long workItems, KernelArguments arguments) {
        GetKernel(descriptor).Launch(workItems, arguments);
    }

    /// <summary>
    /// Writes a diagnostic message to <see cref="Log" />.
    /// </summary>
    /// <param name="message">The message.</param>
    internal static void WriteLog(string message) => Log?.Invoke(message);

    /// <summary>
    /// Parses a comma-separated backend list.
    /// </summary>
    /// <param name="value">The list, for example <c>opencl,cuda</c>.</param>
    /// <returns>The backends, or <c>null</c> when the value is empty or contains no valid backend.</returns>
    public static IReadOnlyList<ComputeBackend>? ParseBackendOrder(string? value) {
        if (string.IsNullOrWhiteSpace(value))
            return null;

        var backends = value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(name => Enum.TryParse<ComputeBackend>(name, ignoreCase: true, out var backend) ? (ComputeBackend?)backend : null)
            .OfType<ComputeBackend>()
            .Distinct()
            .ToArray();

        return backends.Length == 0 ? null : backends;
    }

    /// <summary>
    /// Gets the provider of a backend.
    /// </summary>
    /// <param name="backend">The backend.</param>
    /// <returns>The <see cref="IBackendProvider" />.</returns>
    private static IBackendProvider GetProvider(ComputeBackend backend) => backend switch {
        ComputeBackend.Cuda => CudaBackend.Instance,
        ComputeBackend.OpenCl => OpenClBackend.Instance,
        _ => throw new ArgumentOutOfRangeException(nameof(backend), backend, null)
    };

    /// <summary>
    /// Resolves the effective execution mode.
    /// </summary>
    /// <param name="requested">The requested mode.</param>
    /// <param name="workItems">The number of work items.</param>
    /// <param name="minimumGpuWorkItems">The minimum number of GPU work items.</param>
    /// <param name="gpuAvailable">Whether a backend can run the call.</param>
    /// <param name="reason">Produces the reason no backend can run the call.</param>
    /// <returns>The resolved <see cref="ExecutionMode" />.</returns>
    /// <exception cref="JanusGpuUnavailableException">The GPU is required but not available.</exception>
    private static ExecutionMode Resolve(ExecutionMode requested, long workItems, long minimumGpuWorkItems, bool gpuAvailable, Func<string?> reason) {
        var mode = ModeOverride ?? ReadModeVariable() ?? requested;

        switch (mode) {
            case ExecutionMode.Cpu:
                return ExecutionMode.Cpu;
            case ExecutionMode.Auto:
                return gpuAvailable && workItems >= minimumGpuWorkItems ? ExecutionMode.Gpu : ExecutionMode.Cpu;
            default:
                if (!gpuAvailable)
                    throw new JanusGpuUnavailableException($"Execution mode {mode} requires a GPU, but none can run this kernel. {reason()}");
                return mode;
        }
    }

    /// <summary>
    /// Explains why no backend can run a kernel.
    /// </summary>
    /// <param name="descriptor">The kernel descriptor.</param>
    /// <returns>System.String.</returns>
    private static string DescribeUnavailable(KernelDescriptor descriptor) {
        return string.Join(" ", BackendOrder.Select(b => descriptor.HasSourceFor(b)
            ? $"{b}: {GetProvider(b).UnavailableReason ?? "available"}"
            : $"{b}: kernel '{descriptor.Name}' has no {b} source."));
    }

    /// <summary>
    /// Reads the <c>JANUS_MODE</c> environment variable.
    /// </summary>
    /// <returns>The mode, or <c>null</c> when the variable is not set or not valid.</returns>
    private static ExecutionMode? ReadModeVariable() {
        var value = Environment.GetEnvironmentVariable(ModeVariable);
        return Enum.TryParse<ExecutionMode>(value, ignoreCase: true, out var mode) ? mode : null;
    }
}

/// <summary>
/// The status of one backend, as reported by <see cref="JanusRuntime.GetBackendStatus" />.
/// </summary>
/// <param name="Backend">The backend.</param>
/// <param name="IsAvailable">Whether the backend can run kernels.</param>
/// <param name="Details">The device description when available, otherwise the reason it is not.</param>
public sealed record BackendStatus(ComputeBackend Backend, bool IsAvailable, string? Details);
