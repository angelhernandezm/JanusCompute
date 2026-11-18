// ============================================================================
// JanusCompute
// File: KernelCompiler.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Compiles CUDA C++ kernel source to PTX with NVRTC, with in-memory and on-disk caching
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
using System.Security.Cryptography;
using System.Text;
using Janus.Compute.Interop;

namespace Janus.Compute;

/// <summary>
/// Compiles CUDA C++ kernel source with NVRTC, either to PTX (portable intermediate code that the driver
/// finishes compiling) or to CUBIN (machine code for one GPU architecture). Results are cached in memory and,
/// when <see cref="JanusRuntime.CacheDirectory" /> is set, on disk, keyed by a SHA-256 hash of the source,
/// entry point, options, output format and NVRTC version.
/// </summary>
/// <remarks>
/// <para>
/// Compiling does not need a GPU or a CUDA driver, only NVRTC, so it can be used in build tools and tests.
/// </para>
/// <para>
/// When a driver is installed, the NVRTC that is loaded is the newest one whose major version is not newer
/// than the CUDA version the driver supports. Within a major version, CUBIN produced by a newer NVRTC runs
/// on an older driver, but PTX does not, which is why <see cref="JanusRuntime" /> prefers CUBIN.
/// </para>
/// </remarks>
public static class KernelCompiler {
    /// <summary>
    /// Options that are always passed to NVRTC.
    /// </summary>
    private static readonly string[] DefaultOptions = ["--std=c++17"];

    /// <summary>
    /// In-memory module image cache, keyed by the cache key.
    /// </summary>
    private static readonly ConcurrentDictionary<string, byte[]> MemoryCache = new(StringComparer.Ordinal);

    /// <summary>
    /// Lazily loaded NVRTC binding, chosen to match the installed driver.
    /// </summary>
    private static readonly Lazy<(Nvrtc? Nvrtc, string? Failure)> NvrtcLibrary = new(() => {
        var ok = Nvrtc.TryCreate(CudaDriver.TryGetDriverVersion(), out var nvrtc, out var failure);
        return ok ? (nvrtc, null) : (null, failure);
    });

    /// <summary>
    /// Gets a value indicating whether NVRTC could be loaded.
    /// </summary>
    /// <value><c>true</c> if NVRTC is available; otherwise, <c>false</c>.</value>
    public static bool IsAvailable => NvrtcLibrary.Value.Nvrtc is not null;

    /// <summary>
    /// Gets a value indicating whether the loaded NVRTC can produce CUBIN (NVRTC 11.1 or later).
    /// </summary>
    /// <value><c>true</c> if CUBIN output is supported; otherwise, <c>false</c>.</value>
    public static bool SupportsCubin => NvrtcLibrary.Value.Nvrtc?.SupportsCubin == true;

    /// <summary>
    /// Gets the version of the loaded NVRTC library.
    /// </summary>
    /// <value>The NVRTC version, or <c>null</c> when NVRTC is not available.</value>
    public static Version? NvrtcVersion => NvrtcLibrary.Value.Nvrtc?.Version;

    /// <summary>
    /// Gets the reason NVRTC could not be loaded.
    /// </summary>
    /// <value>The failure reason, or <c>null</c> when NVRTC is available.</value>
    public static string? UnavailableReason => NvrtcLibrary.Value.Failure;

    /// <summary>
    /// Compiles a kernel to PTX for the given virtual architecture.
    /// </summary>
    /// <param name="kernel">The kernel to compile.</param>
    /// <param name="architecture">The virtual architecture, for example <c>compute_86</c>; <c>null</c> uses the NVRTC default.</param>
    /// <returns>The null-terminated PTX image.</returns>
    /// <exception cref="JanusGpuUnavailableException">NVRTC is not available.</exception>
    /// <exception cref="JanusCompilationException">The source failed to compile.</exception>
    public static byte[] CompileToPtx(KernelDescriptor kernel, string? architecture = null) {
        return Compile(kernel, architecture, ModuleFormat.Ptx, out _);
    }

    /// <summary>
    /// Compiles a kernel to PTX and returns it as text.
    /// </summary>
    /// <param name="kernel">The kernel to compile.</param>
    /// <param name="architecture">The virtual architecture, for example <c>compute_86</c>; <c>null</c> uses the NVRTC default.</param>
    /// <returns>The PTX assembly text.</returns>
    public static string CompileToPtxText(KernelDescriptor kernel, string? architecture = null) {
        return Utf8.Decode(CompileToPtx(kernel, architecture));
    }

    /// <summary>
    /// Compiles a kernel to CUBIN (device machine code) for a real architecture.
    /// </summary>
    /// <param name="kernel">The kernel to compile.</param>
    /// <param name="architecture">The real architecture, for example <c>sm_86</c>.</param>
    /// <returns>The CUBIN image (an ELF file).</returns>
    /// <exception cref="JanusGpuUnavailableException">NVRTC is not available.</exception>
    /// <exception cref="JanusCompilationException">The source failed to compile.</exception>
    /// <exception cref="System.NotSupportedException">The loaded NVRTC is older than 11.1.</exception>
    public static byte[] CompileToCubin(KernelDescriptor kernel, string architecture) {
        ArgumentException.ThrowIfNullOrWhiteSpace(architecture);
        return Compile(kernel, architecture, ModuleFormat.Cubin, out _);
    }

    /// <summary>
    /// Clears the in-memory cache. The disk cache is not affected.
    /// </summary>
    public static void ClearMemoryCache() => MemoryCache.Clear();

    /// <summary>
    /// Compiles a kernel and returns the cache key that identifies the result.
    /// </summary>
    /// <param name="kernel">The kernel to compile.</param>
    /// <param name="architecture">The target architecture, or <c>null</c> for the NVRTC default (PTX only).</param>
    /// <param name="format">The output format.</param>
    /// <param name="key">The cache key of the compilation.</param>
    /// <returns>The module image.</returns>
    /// <exception cref="JanusGpuUnavailableException">NVRTC is not available.</exception>
    /// <exception cref="JanusCompilationException">The source failed to compile.</exception>
    internal static byte[] Compile(KernelDescriptor kernel, string? architecture, ModuleFormat format, out string key) {
        ArgumentNullException.ThrowIfNull(kernel);

        var nvrtc = NvrtcLibrary.Value.Nvrtc ?? throw new JanusGpuUnavailableException(UnavailableReason ?? "NVRTC is not available.");
        var debugInfo = JanusRuntime.DebugInfo;
        var options = BuildOptions(kernel, architecture, debugInfo);
        key = ComputeCacheKey(kernel, options, nvrtc.Version, format);

        // With debug information, the program name is the path of a real file holding the source,
        // because that name is what the debug information records as the source file.
        var programName = debugInfo == KernelDebugInfo.None ? kernel.Name + ".cu" : WriteSourceFile(kernel);

        if (MemoryCache.TryGetValue(key, out var cached))
            return cached;

        if (TryReadDiskCache(key, format, out cached)) {
            MemoryCache[key] = cached;
            JanusRuntime.WriteLog($"[Janus] {format} for {kernel.Name} loaded from disk cache.");
            return cached;
        }

        if (!nvrtc.Compile(CudaSourceOf(kernel), programName, options, format == ModuleFormat.Cubin, out var image, out var log))
            throw new JanusCompilationException(kernel.Name, log);

        if (log.Length > 0)
            JanusRuntime.WriteLog($"[Janus] NVRTC log for {kernel.Name}:{Environment.NewLine}{log}");

        MemoryCache[key] = image;
        TryWriteDiskCache(key, format, image);
        JanusRuntime.WriteLog($"[Janus] Compiled {kernel.Name} to {format} with NVRTC {nvrtc.Version} ({string.Join(' ', options)}).");
        return image;
    }

    /// <summary>
    /// Gets the CUDA source of a kernel.
    /// </summary>
    /// <param name="kernel">The kernel.</param>
    /// <returns>The CUDA C++ source.</returns>
    /// <exception cref="System.InvalidOperationException">The kernel has no CUDA source.</exception>
    private static string CudaSourceOf(KernelDescriptor kernel) {
        return kernel.CudaSource ?? throw new InvalidOperationException($"Kernel '{kernel.Name}' has no CUDA source.");
    }

    /// <summary>
    /// Builds the full NVRTC option list for a kernel.
    /// </summary>
    /// <param name="kernel">The kernel.</param>
    /// <param name="architecture">The target architecture, or <c>null</c>.</param>
    /// <param name="debugInfo">The debug information level.</param>
    /// <returns>The compiler options.</returns>
    internal static IReadOnlyList<string> BuildOptions(KernelDescriptor kernel, string? architecture, KernelDebugInfo debugInfo = KernelDebugInfo.None) {
        var options = new List<string>(DefaultOptions);
        if (!string.IsNullOrEmpty(architecture))
            options.Add($"--gpu-architecture={architecture}");

        switch (debugInfo) {
            case KernelDebugInfo.LineInfo:
                options.Add("-lineinfo");
                break;
            case KernelDebugInfo.Full:
                options.Add("-G");
                options.Add("-lineinfo");
                break;
        }

        options.AddRange(kernel.CudaCompilerOptions);
        return options;
    }

    /// <summary>
    /// Writes a kernel's CUDA source to <see cref="JanusRuntime.KernelSourceDirectory" /> so that Nsight tools can open it.
    /// </summary>
    /// <param name="kernel">The kernel.</param>
    /// <returns>The full path of the source file.</returns>
    internal static string WriteSourceFile(KernelDescriptor kernel) => WriteSourceFile(kernel.Name, CudaSourceOf(kernel), ".cu");

    /// <summary>
    /// Writes kernel source to <see cref="JanusRuntime.KernelSourceDirectory" /> so that debuggers and profilers
    /// (Nsight, VTune, GDB) can open it. The file name includes a hash of the source, so different versions of
    /// a kernel do not overwrite each other.
    /// </summary>
    /// <param name="kernelName">The kernel display name.</param>
    /// <param name="source">The kernel source.</param>
    /// <param name="extension">The file extension, for example <c>.cu</c> or <c>.cl</c>.</param>
    /// <returns>The full path of the source file.</returns>
    internal static string WriteSourceFile(string kernelName, string source, string extension) {
        var hash = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(source)))[..8];
        var invalid = Path.GetInvalidFileNameChars();
        var safeName = new string(kernelName.Select(c => invalid.Contains(c) || char.IsWhiteSpace(c) || c is '[' or ']' or '*' ? '_' : c).ToArray());
        var path = Path.GetFullPath(Path.Combine(JanusRuntime.KernelSourceDirectory, $"{safeName}_{hash}{extension}"));

        try {
            if (!File.Exists(path)) {
                Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                File.WriteAllText(path, source);
            }

            JanusRuntime.WriteLog($"[Janus] Kernel source for {kernelName} written to {path}");
        } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) {
            JanusRuntime.WriteLog($"[Janus] Could not write kernel source for debugging: {ex.Message}");
        }

        return path;
    }

    /// <summary>
    /// Computes the cache key for a compilation.
    /// </summary>
    /// <param name="kernel">The kernel.</param>
    /// <param name="options">The full compiler options.</param>
    /// <param name="nvrtcVersion">The NVRTC version.</param>
    /// <param name="format">The output format.</param>
    /// <returns>A lowercase hexadecimal SHA-256 hash.</returns>
    internal static string ComputeCacheKey(KernelDescriptor kernel, IReadOnlyList<string> options, Version nvrtcVersion, ModuleFormat format = ModuleFormat.Ptx) {
        var material = string.Join('\0', CudaSourceOf(kernel), kernel.EntryPoint, string.Join(' ', options), nvrtcVersion.ToString(), format.ToString());
        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(material)));
    }

    /// <summary>
    /// Tries to read a module image from the disk cache.
    /// </summary>
    /// <param name="key">The cache key.</param>
    /// <param name="format">The output format.</param>
    /// <param name="image">The module image when found.</param>
    /// <returns><c>true</c> if a valid image was found; otherwise, <c>false</c>.</returns>
    internal static bool TryReadDiskCache(string key, ModuleFormat format, out byte[] image) {
        image = [];
        var path = GetCachePath(key, format);
        if (path is null || !File.Exists(path))
            return false;

        try {
            image = File.ReadAllBytes(path);
            return IsValidImage(image, format);
        } catch (IOException) {
            return false;
        } catch (UnauthorizedAccessException) {
            return false;
        }
    }

    /// <summary>
    /// Tries to write a module image to the disk cache. Failures are logged and ignored.
    /// </summary>
    /// <param name="key">The cache key.</param>
    /// <param name="format">The output format.</param>
    /// <param name="image">The module image.</param>
    internal static void TryWriteDiskCache(string key, ModuleFormat format, byte[] image) {
        var path = GetCachePath(key, format);
        if (path is null)
            return;

        try {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            var temp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
            File.WriteAllBytes(temp, image);
            File.Move(temp, path, overwrite: true);
        } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) {
            JanusRuntime.WriteLog($"[Janus] Could not write module cache: {ex.Message}");
        }
    }

    /// <summary>
    /// Checks that an image looks like valid PTX (null-terminated text) or CUBIN (an ELF file).
    /// </summary>
    /// <param name="image">The module image.</param>
    /// <param name="format">The output format.</param>
    /// <returns><c>true</c> if the image is valid; otherwise, <c>false</c>.</returns>
    internal static bool IsValidImage(byte[] image, ModuleFormat format) {
        var isElf = image.Length > 4 && image[0] == 0x7F && image[1] == (byte)'E' && image[2] == (byte)'L' && image[3] == (byte)'F';
        return format == ModuleFormat.Cubin ? isElf : !isElf && image.Length > 0 && image[^1] == 0;
    }

    /// <summary>
    /// Gets the disk cache path for a key.
    /// </summary>
    /// <param name="key">The cache key.</param>
    /// <param name="format">The output format.</param>
    /// <returns>The file path, or <c>null</c> when disk caching is disabled.</returns>
    private static string? GetCachePath(string key, ModuleFormat format) {
        var directory = JanusRuntime.CacheDirectory;
        return string.IsNullOrEmpty(directory) ? null : Path.Combine(directory, key + (format == ModuleFormat.Cubin ? ".cubin" : ".ptx"));
    }
}

/// <summary>
/// The format of a compiled kernel module.
/// </summary>
public enum ModuleFormat {
    /// <summary>
    /// PTX: portable intermediate code that the driver compiles for the GPU when the module is loaded.
    /// Requires a driver at least as new as the NVRTC that produced it.
    /// </summary>
    Ptx = 0,

    /// <summary>
    /// CUBIN: device machine code for one GPU architecture. Runs on any driver with the same CUDA major version.
    /// </summary>
    Cubin
}
