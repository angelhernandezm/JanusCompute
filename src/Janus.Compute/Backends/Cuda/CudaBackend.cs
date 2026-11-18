// ============================================================================
// JanusCompute
// File: CudaBackend.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     CUDA backend: NVIDIA device discovery, NVRTC compilation and module caching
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
/// The CUDA backend: opens the first NVIDIA GPU, compiles kernels with NVRTC (CUBIN preferred, PTX as a
/// fallback) and caches the loaded modules.
/// </summary>
internal sealed class CudaBackend : IBackendProvider {
    /// <summary>
    /// The shared instance.
    /// </summary>
    internal static readonly CudaBackend Instance = new();

    /// <summary>
    /// Lazily opened default GPU.
    /// </summary>
    private readonly Lazy<(GpuDevice? Device, string? Failure)> _device = new(() =>
        GpuDevice.TryOpenDefault(out var device, out var failure) ? (device, null) : (null, failure));

    /// <summary>
    /// Kernels loaded on the device, keyed by compilation cache key.
    /// </summary>
    private readonly ConcurrentDictionary<string, Lazy<CudaCompiledKernel>> _loaded = new(StringComparer.Ordinal);

    /// <summary>
    /// Fast path from a descriptor instance to its loaded kernel, so repeat launches skip hashing the source.
    /// </summary>
    private readonly ConditionalWeakTable<KernelDescriptor, CudaCompiledKernel> _byDescriptor = new();

    /// <summary>
    /// Prevents a default instance of the <see cref="CudaBackend" /> class from being created.
    /// </summary>
    private CudaBackend() {
    }

    /// <summary>
    /// Gets the backend kind.
    /// </summary>
    /// <value>The backend.</value>
    public ComputeBackend Kind => ComputeBackend.Cuda;

    /// <summary>
    /// Gets the NVIDIA GPU.
    /// </summary>
    /// <value>The device, or <c>null</c> when none is available.</value>
    public GpuDevice? Device => _device.Value.Device;

    /// <summary>
    /// Gets a value indicating whether an NVIDIA GPU, the CUDA driver and NVRTC are all available.
    /// </summary>
    /// <value><c>true</c> if kernels can run on this backend; otherwise, <c>false</c>.</value>
    public bool IsAvailable => Device is not null && KernelCompiler.IsAvailable;

    /// <summary>
    /// Gets the reason the backend is not available.
    /// </summary>
    /// <value>The reason, or <c>null</c> when the backend is available.</value>
    public string? UnavailableReason => IsAvailable ? null : _device.Value.Failure ?? KernelCompiler.UnavailableReason;

    /// <summary>
    /// Gets a description of the device kernels run on.
    /// </summary>
    /// <value>The device description, or <c>null</c> when the backend is not available.</value>
    public string? DeviceDescription => IsAvailable ? Device!.ToString() : null;

    /// <summary>
    /// Compiles (or fetches from cache) a kernel and loads it on the NVIDIA GPU.
    /// </summary>
    /// <param name="descriptor">The kernel descriptor; it must have CUDA source.</param>
    /// <returns>The loaded <see cref="CompiledKernel" />.</returns>
    /// <exception cref="JanusGpuUnavailableException">No NVIDIA GPU is available.</exception>
    /// <exception cref="JanusCompilationException">The source failed to compile.</exception>
    public CompiledKernel GetKernel(KernelDescriptor descriptor) {
        if (_byDescriptor.TryGetValue(descriptor, out var loaded))
            return loaded;

        var device = Device ?? throw new JanusGpuUnavailableException(UnavailableReason ?? "No NVIDIA GPU is available.");
        var image = CompileForDevice(descriptor, device, out var format, out var key);
        var entry = _loaded.GetOrAdd(key, _ => new Lazy<CudaCompiledKernel>(() => new CudaCompiledKernel(descriptor, device, image, format)));

        try {
            loaded = entry.Value;
        } catch {
            // Do not cache a failed module load; the next call retries.
            _loaded.TryRemove(new KeyValuePair<string, Lazy<CudaCompiledKernel>>(key, entry));
            throw;
        }

        _byDescriptor.AddOrUpdate(descriptor, loaded);
        return loaded;
    }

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
                JanusRuntime.WriteLog($"[Janus] NVRTC {KernelCompiler.NvrtcVersion} cannot target {device.CubinArchitecture}; falling back to PTX.");
            }
        }

        format = ModuleFormat.Ptx;
        try {
            return KernelCompiler.Compile(descriptor, device.Architecture, format, out key);
        } catch (Exception ex) when (IsArchitectureUnsupported(ex)) {
            JanusRuntime.WriteLog($"[Janus] NVRTC {KernelCompiler.NvrtcVersion} does not support {device.Architecture}; using its default architecture.");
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
}
