// ============================================================================
// JanusCompute
// File: NativeLibraryLocator.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Locates and loads the CUDA driver and NVRTC shared libraries across platforms and versions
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
/// Locates and loads the CUDA driver and NVRTC shared libraries. Library names differ between operating
/// systems and CUDA versions, so a list of candidates is probed in order.
/// </summary>
internal static class NativeLibraryLocator {
    /// <summary>
    /// Environment variable that overrides the path of the CUDA driver library.
    /// </summary>
    internal const string CudaDriverPathVariable = "JANUS_CUDA_DRIVER_PATH";

    /// <summary>
    /// Environment variable that overrides the path of the NVRTC library.
    /// </summary>
    internal const string NvrtcPathVariable = "JANUS_NVRTC_PATH";

    /// <summary>
    /// The NVRTC major versions that are probed, newest first.
    /// </summary>
    internal static readonly int[] NvrtcMajorVersions = [13, 12, 11];

    /// <summary>
    /// Tries to load the CUDA driver library (<c>nvcuda.dll</c> or <c>libcuda.so.1</c>).
    /// </summary>
    /// <param name="handle">The library handle when successful.</param>
    /// <param name="probed">The candidates that were probed.</param>
    /// <returns><c>true</c> if the library was loaded; otherwise, <c>false</c>.</returns>
    internal static bool TryLoadCudaDriver(out IntPtr handle, out IReadOnlyList<string> probed) {
        return TryLoad(GetCudaDriverCandidates(), out handle, out probed);
    }

    /// <summary>
    /// Gets the NVRTC major versions to probe, newest first. NVRTC versions with a newer major version than
    /// the driver are skipped: their output cannot be loaded by that driver.
    /// </summary>
    /// <param name="driverMajor">The CUDA major version supported by the driver, or <c>null</c> when unknown.</param>
    /// <returns>The major versions, in probing order.</returns>
    internal static IReadOnlyList<int> GetNvrtcMajors(int? driverMajor) {
        return driverMajor is { } max ? NvrtcMajorVersions.Where(major => major <= max).ToArray() : NvrtcMajorVersions;
    }

    /// <summary>
    /// Gets the candidate names and paths for the CUDA driver library.
    /// </summary>
    /// <returns>The candidates, in probing order.</returns>
    internal static IEnumerable<string> GetCudaDriverCandidates() {
        if (Environment.GetEnvironmentVariable(CudaDriverPathVariable) is { Length: > 0 } overridePath)
            yield return overridePath;

        if (OperatingSystem.IsWindows()) {
            yield return "nvcuda.dll";
        } else {
            yield return "libcuda.so.1";
            yield return "libcuda.so";
            yield return "/usr/lib/wsl/lib/libcuda.so.1";
        }
    }

    /// <summary>
    /// Gets the candidate names and paths for the NVRTC library.
    /// </summary>
    /// <param name="driverMajor">The CUDA major version supported by the driver, or <c>null</c> when unknown.</param>
    /// <returns>The candidates, in probing order.</returns>
    internal static IEnumerable<string> GetNvrtcCandidates(int? driverMajor) {
        var majors = GetNvrtcMajors(driverMajor);

        if (Environment.GetEnvironmentVariable(NvrtcPathVariable) is { Length: > 0 } overridePath)
            yield return overridePath;

        var cudaPath = Environment.GetEnvironmentVariable("CUDA_PATH");

        if (OperatingSystem.IsWindows()) {
            foreach (var major in majors) {
                var fileName = $"nvrtc64_{major}0_0.dll";
                yield return fileName;
                if (!string.IsNullOrEmpty(cudaPath)) {
                    yield return Path.Combine(cudaPath, "bin", "x64", fileName);
                    yield return Path.Combine(cudaPath, "bin", fileName);
                }
            }
        } else {
            foreach (var major in majors)
                yield return $"libnvrtc.so.{major}";
            yield return "libnvrtc.so";

            foreach (var root in new[] { cudaPath, "/usr/local/cuda" }) {
                if (!string.IsNullOrEmpty(root)) {
                    yield return Path.Combine(root, "lib64", "libnvrtc.so");
                    yield return Path.Combine(root, "lib", "libnvrtc.so");
                }
            }
        }
    }

    /// <summary>
    /// Tries each candidate in turn until one loads.
    /// </summary>
    /// <param name="candidates">The candidates.</param>
    /// <param name="handle">The library handle when successful.</param>
    /// <param name="probed">The candidates that were probed.</param>
    /// <returns><c>true</c> if a library was loaded; otherwise, <c>false</c>.</returns>
    private static bool TryLoad(IEnumerable<string> candidates, out IntPtr handle, out IReadOnlyList<string> probed) {
        var tried = new List<string>();
        probed = tried;

        foreach (var candidate in candidates) {
            tried.Add(candidate);
            if (NativeLibrary.TryLoad(candidate, out handle))
                return true;
        }

        handle = IntPtr.Zero;
        return false;
    }
}
