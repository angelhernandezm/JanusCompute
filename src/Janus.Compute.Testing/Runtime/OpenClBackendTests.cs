// ============================================================================
// JanusCompute
// File: OpenClBackendTests.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     End-to-end tests of the OpenCL backend on whatever OpenCL device is installed (PoCL in CI)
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
using Janus.Compute.Samples.Formula;
using Janus.Compute.Samples.Kernels;
using Janus.Compute.Testing.Helpers;

namespace Janus.Compute.Testing.Runtime;

/// <summary>
/// End-to-end tests of the OpenCL backend. They run on any OpenCL device, including CPU runtimes such as PoCL,
/// so they run in CI without a GPU. Kernels run in <see cref="ExecutionMode.Verify" />, so every result is
/// checked against the C# reference. Reported as inconclusive when no OpenCL device is installed.
/// </summary>
[TestClass]
[DoNotParallelize]
[TestCategory("OpenCl")]
public class OpenClBackendTests {
    /// <summary>
    /// The backend order before the test.
    /// </summary>
    private IReadOnlyList<ComputeBackend> _previousOrder = [];

    /// <summary>
    /// The OpenCL device selector before the test.
    /// </summary>
    private string _previousSelector = "gpu";

    /// <summary>
    /// Gets every generated kernel descriptor that has OpenCL source.
    /// </summary>
    /// <value>The descriptors.</value>
    public static IEnumerable<object[]> GeneratedOpenClKernels =>
        new[] { typeof(OptionPricing), typeof(LinearAlgebra), typeof(TestKernels) }
            .SelectMany(t => t.GetFields(BindingFlags.NonPublic | BindingFlags.Static))
            .Where(f => f.FieldType == typeof(KernelDescriptor))
            .Select(f => (KernelDescriptor)f.GetValue(null)!)
            .Where(d => d.OpenClSource is not null)
            .Select(d => new object[] { d });

    /// <summary>
    /// Selects the OpenCL backend on any device and switches to Verify mode.
    /// </summary>
    [TestInitialize]
    public void Initialize() {
        _previousOrder = JanusRuntime.BackendOrder;
        _previousSelector = JanusRuntime.OpenClDeviceSelector;
        JanusRuntime.BackendOrder = [ComputeBackend.OpenCl];
        JanusRuntime.OpenClDeviceSelector = "any";

        if (!JanusRuntime.IsGpuAvailable)
            Assert.Inconclusive(JanusRuntime.GpuUnavailableReason ?? string.Empty);

        JanusRuntime.ModeOverride = ExecutionMode.Verify;
    }

    /// <summary>
    /// Restores the global settings.
    /// </summary>
    [TestCleanup]
    public void Cleanup() {
        JanusRuntime.ModeOverride = null;
        JanusRuntime.BackendOrder = _previousOrder;
        JanusRuntime.OpenClDeviceSelector = _previousSelector;
    }

    /// <summary>
    /// Every OpenCL source the generator embedded must build and export its entry point.
    /// </summary>
    /// <param name="kernel">The kernel descriptor.</param>
    [TestMethod]
    [DynamicData(nameof(GeneratedOpenClKernels))]
    public void GetKernel_GeneratedOpenClKernel_Builds(KernelDescriptor kernel) {
        // Act
        var compiled = (OpenClCompiledKernel)JanusRuntime.GetKernel(kernel, ComputeBackend.OpenCl);

        // Assert
        Assert.AreEqual(ComputeBackend.OpenCl, compiled.Backend);
        Assert.IsTrue(compiled.WorkGroupSize >= 1 && compiled.WorkGroupSize <= kernel.ThreadsPerBlock);
    }

    /// <summary>
    /// Integer results must match the CPU exactly, including a size that is not a multiple of the work-group size.
    /// </summary>
    /// <param name="size">The number of elements.</param>
    [TestMethod]
    [DataRow(1)]
    [DataRow(1000)]
    [DataRow(100_003)]
    public void AddOne_OnOpenCl_MatchesCpu(int size) {
        // Arrange
        var values = Enumerable.Range(0, size).ToArray();
        var result = new int[size];

        // Act (Verify mode throws on mismatch)
        TestKernels.AddOne(values, result, size);

        // Assert
        Assert.AreEqual(size, result[^1]);
    }

    /// <summary>
    /// Every sample kernel must match its CPU reference on OpenCL.
    /// </summary>
    [TestMethod]
    public void SampleKernels_OnOpenCl_MatchCpu() {
        // Arrange
        const int n = 50_000;
        var random = new Random(5);
        var spot = Enumerable.Range(0, n).Select(_ => 50f + 100f * random.NextSingle()).ToArray();
        var strike = Enumerable.Range(0, n).Select(_ => 50f + 100f * random.NextSingle()).ToArray();
        var maturity = Enumerable.Range(0, n).Select(_ => 0.25f + 2f * random.NextSingle()).ToArray();
        var x = Enumerable.Range(0, n).Select(i => (float)i).ToArray();
        var y = Enumerable.Repeat(1f, n).ToArray();
        var a = Enumerable.Range(0, 64 * 32).Select(i => (i % 7) / 7f).ToArray();
        var b = Enumerable.Range(0, 32 * 48).Select(i => (i % 5) / 5f).ToArray();
        float[] call = new float[n], put = new float[n];

        // Act (Verify mode throws on mismatch)
        OptionPricing.BlackScholes(spot, strike, maturity, call, put, 0.05f, 0.2f, n);
        OptionPricing.MonteCarloCall(new float[n], 100f, 100f, 0.05f, 0.2f, 1f, 11u, n);
        LinearAlgebra.Saxpy(2f, x, y, n);
        LinearAlgebra.MatrixMultiply(a, b, new float[64 * 48], 64, 48, 32);

        // Assert
        Assert.AreEqual(2f * (n - 1) + 1f, y[^1]);
        Assert.IsTrue(call.All(float.IsFinite) && put.All(float.IsFinite));
    }

    /// <summary>
    /// A formula compiled at runtime must run on OpenCL and match its CPU evaluation.
    /// </summary>
    [TestMethod]
    public void Formula_OnOpenCl_MatchesCpu() {
        // Arrange
        var input = Enumerable.Range(0, 20_000).Select(i => i / 100f).ToArray();

        // Act
        var (results, mode) = new FormulaKernel("tanh(x * pi) + sqrt(abs(x)) * cos(x) ^ 2").Run(input);

        // Assert
        Assert.AreEqual(ExecutionMode.Verify, mode);
        Assert.AreEqual(input.Length, results.Length);
    }

    /// <summary>
    /// A kernel with only CUDA source cannot use OpenCL: Auto falls back to the CPU and Gpu throws.
    /// </summary>
    [TestMethod]
    public void CudaOnlyKernel_OnlyOpenClAvailable_FallsBackToCpuOrThrows() {
        // Arrange
        float[] data = [1f, 2f, 3f];

        // Act
        JanusRuntime.ModeOverride = ExecutionMode.Auto;
        TestKernels.CudaOnly(data);
        JanusRuntime.ModeOverride = ExecutionMode.Gpu;

        // Assert
        CollectionAssert.AreEqual(new[] { 2f, 4f, 6f }, data);
        var ex = Assert.ThrowsExactly<JanusGpuUnavailableException>(() => TestKernels.CudaOnly(data));
        StringAssert.Contains(ex.Message, "has no OpenCl source");
    }

    /// <summary>
    /// Invalid OpenCL source must produce a compilation exception carrying the build log.
    /// </summary>
    [TestMethod]
    public void CompileOpenCl_InvalidSource_ThrowsWithBuildLog() {
        // Act
        var ex = Assert.ThrowsExactly<JanusCompilationException>(() =>
            JanusRuntime.CompileOpenCl("BrokenCl", "broken", "__kernel void broken(__global float* x) { x[0] = undefined_symbol; }"));

        // Assert
        StringAssert.Contains(ex.CompilerLog, "undefined_symbol");
    }

    /// <summary>
    /// Kernels built at runtime can be launched directly with <see cref="KernelArguments" />.
    /// </summary>
    [TestMethod]
    public void CompileOpenCl_RuntimeKernel_LaunchesWithScalarsOfEverySize() {
        // Arrange
        var kernel = JanusRuntime.CompileOpenCl("Mixed", "mixed", """
            __kernel void mixed(__global float* output, float f, int i, uint u, long l, uchar c, int n) {
                int g = get_global_id(0);
                if (g < n) output[g] = f + i + u + (float)l + c + g;
            }
            """, workGroupSize: 64);
        var output = new float[100];

        // Act
        kernel.Launch(output.Length, new KernelArguments().AddOutput(output).AddScalar(0.5f).AddScalar(-2).AddScalar(3u).AddScalar(4L).AddScalar((byte)5).AddScalar(output.Length));

        // Assert
        Assert.AreEqual(10.5f, output[0]);
        Assert.AreEqual(109.5f, output[99]);
    }

    /// <summary>
    /// Launching zero work items must not touch the device.
    /// </summary>
    [TestMethod]
    public void Launch_ZeroWorkItems_DoesNothing() {
        // Arrange
        JanusRuntime.ModeOverride = ExecutionMode.Gpu;

        // Act
        TestKernels.AddOne([], [], 0);

        // Assert: no exception from creating zero-sized buffers.
    }
}
