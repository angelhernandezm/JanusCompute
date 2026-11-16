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
/// Compiles CUDA C++ kernel source to PTX with NVRTC. Results are cached in memory and, when
/// <see cref="JanusRuntime.CacheDirectory" /> is set, on disk, keyed by a SHA-256 hash of the source,
/// entry point, options, target architecture and NVRTC version.
/// </summary>
/// <remarks>
/// Compiling does not need a GPU or a CUDA driver, only NVRTC, so it can be used in build tools and tests.
/// </remarks>
public static class KernelCompiler {
    /// <summary>
    /// Options that are always passed to NVRTC.
    /// </summary>
    private static readonly string[] DefaultOptions = ["--std=c++17"];

    /// <summary>
    /// In-memory PTX cache, keyed by the cache key.
    /// </summary>
    private static readonly ConcurrentDictionary<string, byte[]> MemoryCache = new(StringComparer.Ordinal);

    /// <summary>
    /// Lazily loaded NVRTC binding.
    /// </summary>
    private static readonly Lazy<(Nvrtc? Nvrtc, string? Failure)> NvrtcLibrary = new(() => {
        var ok = Nvrtc.TryCreate(out var nvrtc, out var failure);
        return ok ? (nvrtc, null) : (null, failure);
    });

    /// <summary>
    /// Gets a value indicating whether NVRTC could be loaded.
    /// </summary>
    /// <value><c>true</c> if NVRTC is available; otherwise, <c>false</c>.</value>
    public static bool IsAvailable => NvrtcLibrary.Value.Nvrtc is not null;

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
        return Compile(kernel, architecture, out _);
    }

    /// <summary>
    /// Compiles a kernel to PTX and returns the cache key that identifies the result.
    /// </summary>
    /// <param name="kernel">The kernel to compile.</param>
    /// <param name="architecture">The virtual architecture, or <c>null</c> for the NVRTC default.</param>
    /// <param name="key">The cache key of the compilation.</param>
    /// <returns>The null-terminated PTX image.</returns>
    /// <exception cref="JanusGpuUnavailableException">NVRTC is not available.</exception>
    /// <exception cref="JanusCompilationException">The source failed to compile.</exception>
    internal static byte[] Compile(KernelDescriptor kernel, string? architecture, out string key) {
        ArgumentNullException.ThrowIfNull(kernel);

        var nvrtc = NvrtcLibrary.Value.Nvrtc ?? throw new JanusGpuUnavailableException(UnavailableReason ?? "NVRTC is not available.");
        var options = BuildOptions(kernel, architecture);
        key = ComputeCacheKey(kernel, options, nvrtc.Version);

        if (MemoryCache.TryGetValue(key, out var cached))
            return cached;

        if (TryReadDiskCache(key, out cached)) {
            MemoryCache[key] = cached;
            JanusRuntime.WriteLog($"[Janus] PTX for {kernel.Name} loaded from disk cache.");
            return cached;
        }

        if (!nvrtc.Compile(kernel.Source, kernel.Name + ".cu", options, out var ptx, out var log))
            throw new JanusCompilationException(kernel.Name, log);

        if (log.Length > 0)
            JanusRuntime.WriteLog($"[Janus] NVRTC log for {kernel.Name}:{Environment.NewLine}{log}");

        MemoryCache[key] = ptx;
        TryWriteDiskCache(key, ptx);
        JanusRuntime.WriteLog($"[Janus] Compiled {kernel.Name} ({string.Join(' ', options)}).");
        return ptx;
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
    /// Clears the in-memory PTX cache. The disk cache is not affected.
    /// </summary>
    public static void ClearMemoryCache() => MemoryCache.Clear();

    /// <summary>
    /// Builds the full NVRTC option list for a kernel.
    /// </summary>
    /// <param name="kernel">The kernel.</param>
    /// <param name="architecture">The virtual architecture, or <c>null</c>.</param>
    /// <returns>The compiler options.</returns>
    internal static IReadOnlyList<string> BuildOptions(KernelDescriptor kernel, string? architecture) {
        var options = new List<string>(DefaultOptions);
        if (!string.IsNullOrEmpty(architecture))
            options.Add($"--gpu-architecture={architecture}");
        options.AddRange(kernel.CompilerOptions);
        return options;
    }

    /// <summary>
    /// Computes the cache key for a compilation.
    /// </summary>
    /// <param name="kernel">The kernel.</param>
    /// <param name="options">The full compiler options.</param>
    /// <param name="nvrtcVersion">The NVRTC version.</param>
    /// <returns>A lowercase hexadecimal SHA-256 hash.</returns>
    internal static string ComputeCacheKey(KernelDescriptor kernel, IReadOnlyList<string> options, Version nvrtcVersion) {
        var material = string.Join('\0', kernel.Source, kernel.EntryPoint, string.Join(' ', options), nvrtcVersion.ToString());
        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(material)));
    }

    /// <summary>
    /// Tries to read a PTX image from the disk cache.
    /// </summary>
    /// <param name="key">The cache key.</param>
    /// <param name="ptx">The PTX image when found.</param>
    /// <returns><c>true</c> if the image was found; otherwise, <c>false</c>.</returns>
    internal static bool TryReadDiskCache(string key, out byte[] ptx) {
        ptx = [];
        var path = GetCachePath(key);
        if (path is null || !File.Exists(path))
            return false;

        try {
            ptx = File.ReadAllBytes(path);
            return ptx.Length > 0 && ptx[^1] == 0;
        } catch (IOException) {
            return false;
        } catch (UnauthorizedAccessException) {
            return false;
        }
    }

    /// <summary>
    /// Tries to write a PTX image to the disk cache. Failures are logged and ignored.
    /// </summary>
    /// <param name="key">The cache key.</param>
    /// <param name="ptx">The PTX image.</param>
    internal static void TryWriteDiskCache(string key, byte[] ptx) {
        var path = GetCachePath(key);
        if (path is null)
            return;

        try {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            var temp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
            File.WriteAllBytes(temp, ptx);
            File.Move(temp, path, overwrite: true);
        } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) {
            JanusRuntime.WriteLog($"[Janus] Could not write PTX cache: {ex.Message}");
        }
    }

    /// <summary>
    /// Gets the disk cache path for a key.
    /// </summary>
    /// <param name="key">The cache key.</param>
    /// <returns>The file path, or <c>null</c> when disk caching is disabled.</returns>
    private static string? GetCachePath(string key) {
        var directory = JanusRuntime.CacheDirectory;
        return string.IsNullOrEmpty(directory) ? null : Path.Combine(directory, key + ".ptx");
    }
}
