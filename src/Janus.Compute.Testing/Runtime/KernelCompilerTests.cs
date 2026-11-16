// ============================================================================
// JanusCompute
// File: KernelCompilerTests.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Tests for NVRTC compilation and PTX caching (skipped when NVRTC is not installed)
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
using System.Reflection;
using Janus.Compute.Samples.Kernels;
using Janus.Compute.Testing.Helpers;

namespace Janus.Compute.Testing.Runtime;

/// <summary>
/// Tests for NVRTC compilation and PTX caching. They need NVRTC but not a GPU, and are reported as
/// inconclusive when NVRTC is not installed.
/// </summary>
[TestClass]
public class KernelCompilerTests {
    /// <summary>
    /// Gets every kernel descriptor emitted by the source generator for the samples and test kernels.
    /// </summary>
    /// <value>The generated descriptors.</value>
    public static IEnumerable<object[]> GeneratedKernels =>
        new[] { typeof(OptionPricing), typeof(LinearAlgebra), typeof(TestKernels) }
            .SelectMany(t => t.GetFields(BindingFlags.NonPublic | BindingFlags.Static))
            .Where(f => f.FieldType == typeof(KernelDescriptor))
            .Select(f => new object[] { (KernelDescriptor)f.GetValue(null)! });

    /// <summary>
    /// Every generated kernel must compile and export its entry point.
    /// </summary>
    /// <param name="kernel">The kernel descriptor.</param>
    [TestMethod]
    [DynamicData(nameof(GeneratedKernels))]
    public void CompileToPtx_GeneratedKernel_ExportsEntryPoint(KernelDescriptor kernel) {
        RequireNvrtc();

        // Act
        var ptx = KernelCompiler.CompileToPtxText(kernel);

        // Assert
        StringAssert.Contains(ptx, $".entry {kernel.EntryPoint}(");
    }

    /// <summary>
    /// The generator must have found every sample kernel, including the one from a .cu file.
    /// </summary>
    [TestMethod]
    public void GeneratedKernels_AllSampleKernels_ArePresent() {
        // Act
        var entryPoints = GeneratedKernels.Select(k => ((KernelDescriptor)k[0]).EntryPoint).ToList();

        // Assert
        CollectionAssert.IsSubsetOf(new[] { "black_scholes", "monte_carlo_call", "saxpy", "matmul", "add_one", "noop" }, entryPoints);
    }

    /// <summary>
    /// Invalid source must produce a compilation exception carrying the compiler log.
    /// </summary>
    [TestMethod]
    public void CompileToPtx_InvalidSource_ThrowsWithLog() {
        RequireNvrtc();

        // Arrange
        var kernel = new KernelDescriptor("Broken", "broken", """extern "C" __global__ void broken(float* x) { x[0] = undefined_symbol; }""");

        // Act
        var ex = Assert.ThrowsExactly<JanusCompilationException>(() => KernelCompiler.CompileToPtx(kernel));

        // Assert
        StringAssert.Contains(ex.CompilerLog, "undefined_symbol");
    }

    /// <summary>
    /// Targeting an explicit architecture must be reflected in the PTX.
    /// </summary>
    [TestMethod]
    public void CompileToPtx_ExplicitArchitecture_TargetsIt() {
        RequireNvrtc();

        // Arrange
        var kernel = new KernelDescriptor("Arch", "k", """extern "C" __global__ void k(float* x) { x[threadIdx.x] = 1.0f; }""");

        // Act
        var ptx = KernelCompiler.CompileToPtxText(kernel, "compute_75");

        // Assert
        StringAssert.Contains(ptx, ".target sm_75");
    }

    /// <summary>
    /// CUBIN output must be an ELF image for the requested architecture.
    /// </summary>
    [TestMethod]
    public void CompileToCubin_RealArchitecture_ProducesElfImage() {
        RequireNvrtc();
        if (!KernelCompiler.SupportsCubin)
            Assert.Inconclusive($"NVRTC {KernelCompiler.NvrtcVersion} cannot produce CUBIN.");

        // Arrange
        var kernel = new KernelDescriptor("Cubin", "k", """extern "C" __global__ void k(float* x) { x[threadIdx.x] = 2.0f; }""");

        // Act
        var cubin = KernelCompiler.CompileToCubin(kernel, "sm_75");

        // Assert
        Assert.IsTrue(KernelCompiler.IsValidImage(cubin, ModuleFormat.Cubin));
        Assert.IsFalse(KernelCompiler.IsValidImage(cubin, ModuleFormat.Ptx));
    }

    /// <summary>
    /// A virtual architecture cannot produce CUBIN, which must surface as an error rather than bad output.
    /// </summary>
    [TestMethod]
    public void CompileToCubin_VirtualArchitecture_Throws() {
        RequireNvrtc();
        if (!KernelCompiler.SupportsCubin)
            Assert.Inconclusive($"NVRTC {KernelCompiler.NvrtcVersion} cannot produce CUBIN.");

        // Arrange
        var kernel = new KernelDescriptor("Virtual", "k", """extern "C" __global__ void k(float* x) { }""");

        // Act & Assert
        Assert.Throws<JanusException>(() => KernelCompiler.CompileToCubin(kernel, "compute_75"));
    }

    /// <summary>
    /// The cache key must be stable and change with the source and options.
    /// </summary>
    [TestMethod]
    public void ComputeCacheKey_DifferentInputs_ProduceDifferentKeys() {
        // Arrange
        var version = new Version(12, 0);
        var a = new KernelDescriptor("A", "k", "extern \"C\" __global__ void k() {}");
        var b = new KernelDescriptor("B", "k", "extern \"C\" __global__ void k() { }");
        string[] options = ["--std=c++17"];

        // Act
        var keyA1 = KernelCompiler.ComputeCacheKey(a, options, version);
        var keyA2 = KernelCompiler.ComputeCacheKey(a, options, version);
        var keyB = KernelCompiler.ComputeCacheKey(b, options, version);
        var keyFastMath = KernelCompiler.ComputeCacheKey(a, [.. options, "-use_fast_math"], version);
        var keyOtherNvrtc = KernelCompiler.ComputeCacheKey(a, options, new Version(13, 0));
        var keyCubin = KernelCompiler.ComputeCacheKey(a, options, version, ModuleFormat.Cubin);

        // Assert
        Assert.AreEqual(keyA1, keyA2);
        Assert.AreEqual(64, keyA1.Length);
        Assert.AreNotEqual(keyA1, keyB);
        Assert.AreNotEqual(keyA1, keyFastMath);
        Assert.AreNotEqual(keyA1, keyOtherNvrtc);
        Assert.AreNotEqual(keyA1, keyCubin);
    }

    /// <summary>
    /// A PTX image written to the disk cache must be read back unchanged.
    /// </summary>
    [TestMethod]
    [DoNotParallelize]
    public void DiskCache_WriteThenRead_RoundTrips() {
        // Arrange
        var previous = JanusRuntime.CacheDirectory;
        var directory = Path.Combine(Path.GetTempPath(), "janus-tests-" + Guid.NewGuid().ToString("N"));
        JanusRuntime.CacheDirectory = directory;
        byte[] ptx = [(byte)'.', (byte)'v', 0];

        try {
            // Act
            KernelCompiler.TryWriteDiskCache("abc", ModuleFormat.Ptx, ptx);
            var found = KernelCompiler.TryReadDiskCache("abc", ModuleFormat.Ptx, out var read);
            var foundAsCubin = KernelCompiler.TryReadDiskCache("abc", ModuleFormat.Cubin, out _);

            // Assert
            Assert.IsTrue(found);
            CollectionAssert.AreEqual(ptx, read);
            Assert.IsFalse(foundAsCubin);
        } finally {
            JanusRuntime.CacheDirectory = previous;
            if (Directory.Exists(directory))
                Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>
    /// Marks the test inconclusive when NVRTC is not installed.
    /// </summary>
    private static void RequireNvrtc() {
        if (!KernelCompiler.IsAvailable)
            Assert.Inconclusive(KernelCompiler.UnavailableReason ?? string.Empty);
    }
}
