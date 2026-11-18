// ============================================================================
// JanusCompute
// File: KernelDebugInfoTests.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Tests for compiling kernels with debug information for NVIDIA Nsight tools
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
namespace Janus.Compute.Testing.Runtime;

/// <summary>
/// Tests for compiling kernels with debug information for NVIDIA Nsight tools. These tests change
/// <see cref="JanusRuntime.DebugInfo" />, so they do not run in parallel.
/// </summary>
[TestClass]
[DoNotParallelize]
public class KernelDebugInfoTests {
    /// <summary>
    /// A small kernel used by the tests.
    /// </summary>
    private static readonly KernelDescriptor Kernel = new("DebugTest", "twice", """
        extern "C" __global__ void twice(float* data, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) data[i] *= 2.0f;
        }
        """);

    /// <summary>
    /// The previous source directory, restored after each test.
    /// </summary>
    private string _previousSourceDirectory = string.Empty;

    /// <summary>
    /// A temporary source directory for the test.
    /// </summary>
    private string _sourceDirectory = string.Empty;

    /// <summary>
    /// Redirects kernel sources to a temporary directory.
    /// </summary>
    [TestInitialize]
    public void Initialize() {
        _previousSourceDirectory = JanusRuntime.KernelSourceDirectory;
        _sourceDirectory = Path.Combine(Path.GetTempPath(), "janus-debug-tests-" + Guid.NewGuid().ToString("N"));
        JanusRuntime.KernelSourceDirectory = _sourceDirectory;
    }

    /// <summary>
    /// Restores the global settings and deletes the temporary directory.
    /// </summary>
    [TestCleanup]
    public void Cleanup() {
        JanusRuntime.DebugInfo = KernelDebugInfo.None;
        JanusRuntime.KernelSourceDirectory = _previousSourceDirectory;
        if (Directory.Exists(_sourceDirectory))
            Directory.Delete(_sourceDirectory, recursive: true);
    }

    /// <summary>
    /// Each level must add the matching NVRTC options.
    /// </summary>
    /// <param name="level">The debug information level.</param>
    /// <param name="expected">The expected debug options, space-separated.</param>
    [TestMethod]
    [DataRow(KernelDebugInfo.None, "")]
    [DataRow(KernelDebugInfo.LineInfo, "-lineinfo")]
    [DataRow(KernelDebugInfo.Full, "-G -lineinfo")]
    public void BuildOptions_DebugLevel_AddsMatchingOptions(KernelDebugInfo level, string expected) {
        // Act
        var options = KernelCompiler.BuildOptions(Kernel, "sm_75", level);

        // Assert
        var debugOptions = string.Join(' ', options.Where(o => o is "-G" or "-lineinfo"));
        Assert.AreEqual(expected, debugOptions);
    }

    /// <summary>
    /// Line information must reference a source file that exists on disk.
    /// </summary>
    [TestMethod]
    public void CompileToPtx_LineInfo_ReferencesSourceFileOnDisk() {
        RequireNvrtc();

        // Arrange
        JanusRuntime.DebugInfo = KernelDebugInfo.LineInfo;

        // Act
        var ptx = KernelCompiler.CompileToPtxText(Kernel);

        // Assert
        var sourceFile = Directory.GetFiles(_sourceDirectory, "*.cu").Single();
        StringAssert.Contains(ptx, $"\"{sourceFile}\"");
        StringAssert.Contains(ptx, ".loc");
        Assert.AreEqual(Kernel.CudaSource, File.ReadAllText(sourceFile));
    }

    /// <summary>
    /// Full debug information must emit DWARF sections, for PTX and for CUBIN.
    /// </summary>
    [TestMethod]
    public void Compile_FullDebug_EmitsDebugSectionsAndCubin() {
        RequireNvrtc();

        // Arrange
        JanusRuntime.DebugInfo = KernelDebugInfo.Full;

        // Act
        var ptx = KernelCompiler.CompileToPtxText(Kernel);
        var cubin = KernelCompiler.SupportsCubin ? KernelCompiler.CompileToCubin(Kernel, "sm_75") : null;

        // Assert
        StringAssert.Contains(ptx, ".section\t.debug_info");
        if (cubin is not null)
            Assert.IsTrue(KernelCompiler.IsValidImage(cubin, ModuleFormat.Cubin));
    }

    /// <summary>
    /// Debug and release builds of a kernel must not share a cache entry.
    /// </summary>
    [TestMethod]
    public void ComputeCacheKey_DebugLevels_AreDistinct() {
        // Arrange
        var version = new Version(12, 0);

        // Act
        var keys = Enum.GetValues<KernelDebugInfo>()
            .Select(level => KernelCompiler.ComputeCacheKey(Kernel, KernelCompiler.BuildOptions(Kernel, "sm_75", level), version, ModuleFormat.Cubin))
            .ToList();

        // Assert
        Assert.AreEqual(keys.Count, keys.Distinct().Count());
    }

    /// <summary>
    /// Marks the test inconclusive when NVRTC is not installed.
    /// </summary>
    private static void RequireNvrtc() {
        if (!KernelCompiler.IsAvailable)
            Assert.Inconclusive(KernelCompiler.UnavailableReason ?? string.Empty);
    }
}
