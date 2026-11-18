// ============================================================================
// JanusCompute
// File: OpenClBackend.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     OpenCL backend: device selection (Intel GPUs first), runtime compilation and kernel caching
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
using System.Security.Cryptography;
using System.Text;
using Janus.Compute.Interop;

namespace Janus.Compute;

/// <summary>
/// The OpenCL backend: selects a device, compiles OpenCL C kernels at runtime with the device driver's
/// built-in compiler (<c>clBuildProgram</c>) and caches the built kernels.
/// </summary>
/// <remarks>
/// The device is chosen with <see cref="JanusRuntime.OpenClDeviceSelector" />. By default only GPUs are used,
/// with Intel GPUs first; CPU devices must be requested explicitly, because the C# reference implementation
/// is the CPU fallback.
/// </remarks>
internal sealed class OpenClBackend : IBackendProvider {
    /// <summary>
    /// The shared instance.
    /// </summary>
    internal static readonly OpenClBackend Instance = new();

    /// <summary>
    /// Lazily loaded OpenCL API.
    /// </summary>
    private readonly Lazy<(OpenClApi? Api, string? Failure)> _api = new(() =>
        OpenClApi.TryCreate(out var api, out var failure) ? (api, null) : (null, failure));

    /// <summary>
    /// Guards device selection and the per-device state.
    /// </summary>
    private readonly Lock _stateLock = new();

    /// <summary>
    /// The selected device and its context, or <c>null</c> until first use (or after <see cref="Reset" />).
    /// </summary>
    private DeviceState? _state;

    /// <summary>
    /// Prevents a default instance of the <see cref="OpenClBackend" /> class from being created.
    /// </summary>
    private OpenClBackend() {
    }

    /// <summary>
    /// Gets the backend kind.
    /// </summary>
    /// <value>The backend.</value>
    public ComputeBackend Kind => ComputeBackend.OpenCl;

    /// <summary>
    /// Gets a value indicating whether OpenCL is installed and a device matching the selector was found.
    /// </summary>
    /// <value><c>true</c> if kernels can run on this backend; otherwise, <c>false</c>.</value>
    public bool IsAvailable => State.Device is not null;

    /// <summary>
    /// Gets the reason the backend is not available.
    /// </summary>
    /// <value>The reason, or <c>null</c> when the backend is available.</value>
    public string? UnavailableReason => State.Failure;

    /// <summary>
    /// Gets a description of the device kernels run on.
    /// </summary>
    /// <value>The device description, or <c>null</c> when the backend is not available.</value>
    public string? DeviceDescription => State.Device?.ToString();

    /// <summary>
    /// Gets the selected device.
    /// </summary>
    /// <value>The device, or <c>null</c> when none matches the selector.</value>
    public OpenClDevice? Device => State.Device;

    /// <summary>
    /// Gets the state for the current selector, selecting the device on first use.
    /// </summary>
    /// <value>The device state.</value>
    private DeviceState State {
        get {
            var state = _state;
            if (state is not null)
                return state;

            lock (_stateLock)
                return _state ??= SelectDevice(JanusRuntime.OpenClDeviceSelector);
        }
    }

    /// <summary>
    /// Lists every OpenCL device on the machine, whatever the selector.
    /// </summary>
    /// <returns>The devices; empty when OpenCL is not installed.</returns>
    public IReadOnlyList<OpenClDevice> GetAllDevices() {
        var api = _api.Value.Api;
        if (api is null)
            return [];

        var devices = new List<OpenClDevice>();
        foreach (var platform in api.GetPlatforms()) {
            foreach (var device in api.GetDevices(platform))
                devices.Add(new OpenClDevice(api, platform, device));
        }

        return devices;
    }

    /// <summary>
    /// Forgets the selected device and the kernels built for it, so the next call selects again.
    /// Called when <see cref="JanusRuntime.OpenClDeviceSelector" /> changes.
    /// </summary>
    public void Reset() {
        lock (_stateLock)
            _state = null;
    }

    /// <summary>
    /// Compiles (or fetches from cache) a kernel and loads it on the selected device.
    /// </summary>
    /// <param name="descriptor">The kernel descriptor; it must have OpenCL source.</param>
    /// <returns>The loaded <see cref="CompiledKernel" />.</returns>
    /// <exception cref="JanusGpuUnavailableException">No matching OpenCL device is available.</exception>
    /// <exception cref="JanusCompilationException">The source failed to build.</exception>
    public CompiledKernel GetKernel(KernelDescriptor descriptor) {
        var state = State;
        if (state.Device is null)
            throw new JanusGpuUnavailableException(state.Failure ?? "No OpenCL device is available.");

        if (state.ByDescriptor.TryGetValue(descriptor, out var loaded))
            return loaded;

        var source = descriptor.OpenClSource ?? throw new InvalidOperationException($"Kernel '{descriptor.Name}' has no OpenCL source.");
        var options = BuildOptions(descriptor, state.Device, source);
        var key = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(string.Join('\0', source, descriptor.EntryPoint, options))));
        var entry = state.Kernels.GetOrAdd(key, _ => new Lazy<OpenClCompiledKernel>(() => Build(state, descriptor, source, options)));

        try {
            loaded = entry.Value;
        } catch {
            // Do not cache a failed build; the next call retries.
            state.Kernels.TryRemove(new KeyValuePair<string, Lazy<OpenClCompiledKernel>>(key, entry));
            throw;
        }

        state.ByDescriptor.AddOrUpdate(descriptor, loaded);
        return loaded;
    }

    /// <summary>
    /// Orders devices for a selector: <c>gpu</c> (default) keeps GPUs, <c>cpu</c> keeps CPUs, <c>any</c> keeps all,
    /// and any other text keeps devices whose name, vendor or platform contains it. GPUs come before other devices,
    /// and within each group Intel devices come first; otherwise enumeration order is kept.
    /// </summary>
    /// <param name="devices">The devices.</param>
    /// <param name="selector">The selector.</param>
    /// <returns>The matching devices, best first.</returns>
    internal static IReadOnlyList<OpenClDevice> Rank(IEnumerable<OpenClDevice> devices, string? selector) {
        var value = string.IsNullOrWhiteSpace(selector) ? "gpu" : selector.Trim();
        IEnumerable<OpenClDevice> matching = value.ToLowerInvariant() switch {
            "gpu" => devices.Where(d => d.IsGpu),
            "cpu" => devices.Where(d => d.IsCpu),
            "any" => devices,
            _ => devices.Where(d => d.Name.Contains(value, StringComparison.OrdinalIgnoreCase) ||
                                    d.Vendor.Contains(value, StringComparison.OrdinalIgnoreCase) ||
                                    d.PlatformName.Contains(value, StringComparison.OrdinalIgnoreCase))
        };

        return matching.OrderBy(d => d.IsGpu ? 0 : 1).ThenBy(d => d.IsIntel ? 0 : 1).ToList();
    }

    /// <summary>
    /// Builds the OpenCL build options for a kernel, adding debug information when <see cref="JanusRuntime.DebugInfo" /> is set.
    /// </summary>
    /// <param name="descriptor">The kernel descriptor.</param>
    /// <param name="device">The device.</param>
    /// <param name="source">The OpenCL C source.</param>
    /// <returns>The build options.</returns>
    internal static string BuildOptions(KernelDescriptor descriptor, OpenClDevice? device, string source) {
        var options = new List<string>(descriptor.OpenClCompilerOptions);

        if (JanusRuntime.DebugInfo != KernelDebugInfo.None) {
            options.Add("-g");

            // Intel's compiler records the source path given with -s, so VTune and GDB can open the source.
            if (device?.IsIntel == true) {
                var path = KernelCompiler.WriteSourceFile(descriptor.Name, source, ".cl");
                options.Add($"-s \"{path}\"");
                if (JanusRuntime.DebugInfo == KernelDebugInfo.Full)
                    options.Add("-cl-opt-disable");
            }
        }

        return string.Join(' ', options);
    }

    /// <summary>
    /// Selects the best device for a selector and creates its context and command queue.
    /// </summary>
    /// <param name="selector">The device selector.</param>
    /// <returns>The <see cref="DeviceState" />.</returns>
    private DeviceState SelectDevice(string? selector) {
        var (api, failure) = _api.Value;
        if (api is null)
            return DeviceState.Unavailable(failure);

        try {
            var all = GetAllDevices();
            var ranked = Rank(all, selector);
            if (ranked.Count == 0) {
                var found = all.Count == 0 ? "no OpenCL devices are installed" : $"found: {string.Join("; ", all.Select(d => d.Name))}";
                return DeviceState.Unavailable($"No OpenCL device matches '{selector ?? "gpu"}' ({found}). Set {JanusRuntime.OpenClDeviceVariable} to gpu, cpu, any or part of a device name.");
            }

            var device = ranked[0];
            var context = api.CreateContext(device.Handle);
            var queue = api.CreateCommandQueue(context, device.Handle);
            JanusRuntime.WriteLog($"[Janus] OpenCL device: {device}");
            return new DeviceState(api, device, context, queue, null);
        } catch (JanusOpenClException ex) {
            return DeviceState.Unavailable(ex.Message);
        }
    }

    /// <summary>
    /// Builds a kernel for the selected device.
    /// </summary>
    /// <param name="state">The device state.</param>
    /// <param name="descriptor">The kernel descriptor.</param>
    /// <param name="source">The OpenCL C source.</param>
    /// <param name="options">The build options.</param>
    /// <returns>The <see cref="OpenClCompiledKernel" />.</returns>
    /// <exception cref="JanusCompilationException">The source failed to build.</exception>
    private static OpenClCompiledKernel Build(DeviceState state, KernelDescriptor descriptor, string source, string options) {
        var api = state.Api!;
        if (!api.BuildProgram(state.Context, state.Device!.Handle, source, options, out var program, out var log))
            throw new JanusCompilationException(descriptor.Name, log);

        if (log.Length > 0)
            JanusRuntime.WriteLog($"[Janus] OpenCL build log for {descriptor.Name}:{Environment.NewLine}{log}");

        JanusRuntime.WriteLog($"[Janus] Built {descriptor.Name} for {state.Device.Name}{(options.Length > 0 ? $" ({options})" : string.Empty)}.");
        var kernel = api.CreateKernel(program, descriptor.EntryPoint);
        return new OpenClCompiledKernel(descriptor, api, state.Device, state.Context, state.Queue, program, kernel, options);
    }

    /// <summary>
    /// The selected device, its context and command queue, and the kernels built for it.
    /// </summary>
    /// <param name="Api">The bound OpenCL API.</param>
    /// <param name="Device">The selected device, or <c>null</c> when unavailable.</param>
    /// <param name="Context">The context.</param>
    /// <param name="Queue">The command queue.</param>
    /// <param name="Failure">The reason no device is available.</param>
    private sealed record DeviceState(OpenClApi? Api, OpenClDevice? Device, IntPtr Context, IntPtr Queue, string? Failure) {
        /// <summary>
        /// Gets the built kernels, keyed by a hash of source, entry point and options.
        /// </summary>
        /// <value>The kernels.</value>
        public ConcurrentDictionary<string, Lazy<OpenClCompiledKernel>> Kernels { get; } = new(StringComparer.Ordinal);

        /// <summary>
        /// Gets the fast path from a descriptor instance to its built kernel.
        /// </summary>
        /// <value>The kernels by descriptor.</value>
        public ConditionalWeakTable<KernelDescriptor, OpenClCompiledKernel> ByDescriptor { get; } = new();

        /// <summary>
        /// Creates a state for an unavailable backend.
        /// </summary>
        /// <param name="failure">The reason.</param>
        /// <returns>The <see cref="DeviceState" />.</returns>
        public static DeviceState Unavailable(string? failure) => new(null, null, IntPtr.Zero, IntPtr.Zero, failure ?? "OpenCL is not available.");
    }
}
