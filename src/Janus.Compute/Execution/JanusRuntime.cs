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
using System.Collections.Concurrent;
using System.Runtime.CompilerServices;

namespace Janus.Compute;

/// <summary>
/// Runtime entry point for Janus Compute: GPU discovery, execution mode resolution, kernel caching and launch.
/// Generated code calls into this class; applications use it to configure behavior and to compile kernels
/// whose source is built at runtime.
/// </summary>
public static class JanusRuntime {
    /// <summary>
    /// Environment variable that overrides the execution mode of every kernel (<c>Auto</c>, <c>Gpu</c>, <c>Cpu</c> or <c>Verify</c>).
    /// </summary>
    public const string ModeVariable = "JANUS_MODE";

    /// <summary>
    /// Environment variable that sets the PTX cache directory. Use <c>none</c> to disable disk caching.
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
    /// Lazily opened default GPU.
    /// </summary>
    private static readonly Lazy<(GpuDevice? Device, string? Failure)> DefaultDevice = new(OpenDefaultDevice);

    /// <summary>
    /// Kernels loaded on the device, keyed by compilation cache key.
    /// </summary>
    private static readonly ConcurrentDictionary<string, Lazy<CompiledKernel>> LoadedKernels = new(StringComparer.Ordinal);

    /// <summary>
    /// Fast path from a descriptor instance to its loaded kernel, so repeat launches skip hashing the source.
    /// </summary>
    private static readonly ConditionalWeakTable<KernelDescriptor, CompiledKernel> KernelsByDescriptor = new();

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
    }

    /// <summary>
    /// Gets or sets an execution mode that overrides the mode of every kernel. Takes precedence over
    /// the <c>JANUS_MODE</c> environment variable and <see cref="JanusKernelAttribute.Mode" />.
    /// </summary>
    /// <value>The mode override, or <c>null</c> to use the environment variable or the attribute.</value>
    public static ExecutionMode? ModeOverride { get; set; }

    /// <summary>
    /// Gets or sets the directory used to cache compiled PTX. <c>null</c> disables disk caching.
    /// </summary>
    /// <value>The cache directory.</value>
    public static string? CacheDirectory { get; set; }

    /// <summary>
    /// Gets or sets a callback that receives diagnostic messages (compilations, cache hits, compiler warnings).
    /// </summary>
    /// <value>The log callback.</value>
    public static Action<string>? Log { get; set; }

    /// <summary>
    /// Gets or sets the debug information compiled into kernels for NVIDIA Nsight tools.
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
    /// Gets a value indicating whether a CUDA device, the CUDA driver and NVRTC are all available.
    /// </summary>
    /// <value><c>true</c> if kernels can run on the GPU; otherwise, <c>false</c>.</value>
    public static bool IsGpuAvailable => DefaultDevice.Value.Device is not null && KernelCompiler.IsAvailable;

    /// <summary>
    /// Gets the GPU used by Janus Compute.
    /// </summary>
    /// <value>The device, or <c>null</c> when no GPU is available.</value>
    public static GpuDevice? Device => DefaultDevice.Value.Device;

    /// <summary>
    /// Gets the reason kernels cannot run on the GPU.
    /// </summary>
    /// <value>The reason, or <c>null</c> when <see cref="IsGpuAvailable" /> is <c>true</c>.</value>
    public static string? GpuUnavailableReason => DefaultDevice.Value.Failure ?? KernelCompiler.UnavailableReason;

    /// <summary>
    /// Resolves the mode a kernel call actually runs in. Never returns <see cref="ExecutionMode.Auto" />.
    /// </summary>
    /// <param name="requested">The mode requested by the kernel attribute.</param>
    /// <param name="workItems">The number of work items of the call.</param>
    /// <param name="minimumGpuWorkItems">The minimum number of work items for which <see cref="ExecutionMode.Auto" /> uses the GPU.</param>
    /// <returns>The resolved <see cref="ExecutionMode" />: <see cref="ExecutionMode.Gpu" />, <see cref="ExecutionMode.Cpu" /> or <see cref="ExecutionMode.Verify" />.</returns>
    /// <exception cref="JanusGpuUnavailableException">The GPU is required but not available.</exception>
    public static ExecutionMode ResolveMode(ExecutionMode requested, long workItems = long.MaxValue, long minimumGpuWorkItems = 0) {
        var mode = ModeOverride ?? ReadModeVariable() ?? requested;

        switch (mode) {
            case ExecutionMode.Cpu:
                return ExecutionMode.Cpu;
            case ExecutionMode.Auto:
                return IsGpuAvailable && workItems >= minimumGpuWorkItems ? ExecutionMode.Gpu : ExecutionMode.Cpu;
            default:
                if (!IsGpuAvailable)
                    throw new JanusGpuUnavailableException($"Execution mode {mode} requires a GPU, but none is available: {GpuUnavailableReason}");
                return mode;
        }
    }

    /// <summary>
    /// Compiles (or fetches from cache) a kernel and loads it on the GPU.
    /// </summary>
    /// <param name="descriptor">The kernel descriptor.</param>
    /// <returns>The loaded <see cref="CompiledKernel" />.</returns>
    /// <exception cref="JanusGpuUnavailableException">No GPU is available.</exception>
    /// <exception cref="JanusCompilationException">The source failed to compile.</exception>
    public static CompiledKernel GetKernel(KernelDescriptor descriptor) {
        ArgumentNullException.ThrowIfNull(descriptor);

        if (KernelsByDescriptor.TryGetValue(descriptor, out var loaded))
            return loaded;

        var device = Device ?? throw new JanusGpuUnavailableException(GpuUnavailableReason ?? "No GPU is available.");
        var image = CompileForDevice(descriptor, device, out var format, out var key);
        var entry = LoadedKernels.GetOrAdd(key, _ => new Lazy<CompiledKernel>(() => new CompiledKernel(descriptor, device, image, format)));

        try {
            loaded = entry.Value;
        } catch {
            // Do not cache a failed module load; the next call retries.
            LoadedKernels.TryRemove(new KeyValuePair<string, Lazy<CompiledKernel>>(key, entry));
            throw;
        }

        KernelsByDescriptor.AddOrUpdate(descriptor, loaded);
        return loaded;
    }

    /// <summary>
    /// Compiles a kernel from source and loads it on the GPU. Convenience overload of <see cref="GetKernel" />
    /// for source that is built at runtime.
    /// </summary>
    /// <param name="name">A display name used in diagnostics.</param>
    /// <param name="entryPoint">The name of the <c>extern "C" __global__</c> function.</param>
    /// <param name="source">The CUDA C++ source.</param>
    /// <param name="threadsPerBlock">The number of threads per block.</param>
    /// <returns>The loaded <see cref="CompiledKernel" />.</returns>
    public static CompiledKernel Compile(string name, string entryPoint, string source, int threadsPerBlock = 256) {
        return GetKernel(new KernelDescriptor(name, entryPoint, source, threadsPerBlock: threadsPerBlock));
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
    /// Compiles a kernel for the device. CUBIN for the exact GPU architecture is preferred, because it
    /// loads on any driver with the same CUDA major version; PTX for the device architecture, then PTX for
    /// the NVRTC default architecture, are used when NVRTC cannot target the GPU directly.
    /// </summary>
    /// <param name="descriptor">The kernel descriptor.</param>
    /// <param name="device">The device.</param>
    /// <param name="format">The format of the returned image.</param>
    /// <param name="key">The compilation cache key.</param>
    /// <returns>The module image.</returns>
    private static byte[] CompileForDevice(KernelDescriptor descriptor, GpuDevice device, out ModuleFormat format, out string key) {
        if (KernelCompiler.SupportsCubin) {
            try {
                format = ModuleFormat.Cubin;
                return KernelCompiler.Compile(descriptor, device.CubinArchitecture, format, out key);
            } catch (Exception ex) when (IsArchitectureUnsupported(ex)) {
                WriteLog($"[Janus] NVRTC {KernelCompiler.NvrtcVersion} cannot target {device.CubinArchitecture}; falling back to PTX.");
            }
        }

        format = ModuleFormat.Ptx;
        try {
            return KernelCompiler.Compile(descriptor, device.Architecture, format, out key);
        } catch (Exception ex) when (IsArchitectureUnsupported(ex)) {
            WriteLog($"[Janus] NVRTC {KernelCompiler.NvrtcVersion} does not support {device.Architecture}; using its default architecture.");
            return KernelCompiler.Compile(descriptor, null, format, out key);
        }
    }

    /// <summary>
    /// Determines whether an exception means NVRTC rejected the requested GPU architecture.
    /// </summary>
    /// <param name="ex">The exception.</param>
    /// <returns><c>true</c> if the architecture is unsupported; otherwise, <c>false</c>.</returns>
    private static bool IsArchitectureUnsupported(Exception ex) {
        return ex is JanusCudaException { Operation: "nvrtcCompileProgram" } ||
               ex is JanusCompilationException compile && compile.CompilerLog.Contains("gpu-architecture", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>
    /// Reads the <c>JANUS_MODE</c> environment variable.
    /// </summary>
    /// <returns>The mode, or <c>null</c> when the variable is not set or not valid.</returns>
    private static ExecutionMode? ReadModeVariable() {
        var value = Environment.GetEnvironmentVariable(ModeVariable);
        return Enum.TryParse<ExecutionMode>(value, ignoreCase: true, out var mode) ? mode : null;
    }

    /// <summary>
    /// Opens the default GPU.
    /// </summary>
    /// <returns>The device, or the reason it could not be opened.</returns>
    private static (GpuDevice? Device, string? Failure) OpenDefaultDevice() {
        return GpuDevice.TryOpenDefault(out var device, out var failure) ? (device, null) : (null, failure);
    }
}
