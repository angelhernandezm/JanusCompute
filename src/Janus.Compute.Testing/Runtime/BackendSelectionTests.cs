// ============================================================================
// JanusCompute
// File: BackendSelectionTests.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Tests for backend ordering, OpenCL device ranking and per-backend kernel sources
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
/// Tests for backend ordering, OpenCL device ranking and per-backend kernel sources.
/// </summary>
[TestClass]
public class BackendSelectionTests {
    /// <summary>
    /// Backend lists must parse case-insensitively, ignore unknown names and drop duplicates.
    /// </summary>
    /// <param name="value">The backend list.</param>
    /// <param name="expected">The expected backends, comma-separated, or empty for <c>null</c>.</param>
    [TestMethod]
    [DataRow("opencl", "OpenCl")]
    [DataRow("OpenCL, CUDA", "OpenCl,Cuda")]
    [DataRow("cuda,cuda,opencl", "Cuda,OpenCl")]
    [DataRow("metal,opencl", "OpenCl")]
    [DataRow("metal", "")]
    [DataRow("", "")]
    public void ParseBackendOrder_Values_ParseAsExpected(string value, string expected) {
        // Act
        var order = JanusRuntime.ParseBackendOrder(value);

        // Assert
        Assert.AreEqual(expected, order is null ? string.Empty : string.Join(',', order));
    }

    /// <summary>
    /// GPUs must come before CPUs, Intel first within each group, and the default selector must exclude CPUs.
    /// </summary>
    [TestMethod]
    public void Rank_MixedDevices_OrdersGpusFirstThenIntel() {
        // Arrange
        var nvidia = new OpenClDevice("NVIDIA RTX A500 Laptop GPU", "NVIDIA Corporation", "NVIDIA CUDA", isGpu: true, isCpu: false);
        var intelGpu = new OpenClDevice("Intel(R) Arc(TM) Pro Graphics", "Intel(R) Corporation", "Intel(R) OpenCL Graphics", isGpu: true, isCpu: false);
        var intelCpu = new OpenClDevice("Intel(R) Core(TM) Ultra 7", "Intel(R) Corporation", "Intel(R) OpenCL", isGpu: false, isCpu: true);
        OpenClDevice[] devices = [intelCpu, nvidia, intelGpu];

        // Act
        var gpu = OpenClBackend.Rank(devices, null);
        var any = OpenClBackend.Rank(devices, "any");
        var cpu = OpenClBackend.Rank(devices, "cpu");
        var byName = OpenClBackend.Rank(devices, "rtx");

        // Assert
        CollectionAssert.AreEqual(new[] { intelGpu, nvidia }, gpu.ToArray());
        CollectionAssert.AreEqual(new[] { intelGpu, nvidia, intelCpu }, any.ToArray());
        CollectionAssert.AreEqual(new[] { intelCpu }, cpu.ToArray());
        CollectionAssert.AreEqual(new[] { nvidia }, byName.ToArray());
    }

    /// <summary>
    /// A descriptor needs at least one source and reports which backends it supports.
    /// </summary>
    [TestMethod]
    public void KernelDescriptor_Sources_ReportSupportedBackends() {
        // Act
        var cuda = new KernelDescriptor("K", "k", "extern \"C\" __global__ void k() {}");
        var openCl = KernelDescriptor.ForOpenCl("K", "k", "__kernel void k() {}");
        var both = new KernelDescriptor("K", "k", "extern \"C\" __global__ void k() {}", openClSource: "__kernel void k() {}");

        // Assert
        Assert.IsTrue(cuda.HasSourceFor(ComputeBackend.Cuda) && !cuda.HasSourceFor(ComputeBackend.OpenCl));
        Assert.IsTrue(!openCl.HasSourceFor(ComputeBackend.Cuda) && openCl.HasSourceFor(ComputeBackend.OpenCl));
        Assert.IsTrue(both.HasSourceFor(ComputeBackend.Cuda) && both.HasSourceFor(ComputeBackend.OpenCl));
        Assert.ThrowsExactly<ArgumentException>(() => new KernelDescriptor("K", "k", null));
    }

    /// <summary>
    /// Debug information must add -g to the OpenCL build options; the Intel-only -s option needs an Intel device.
    /// </summary>
    [TestMethod]
    [DoNotParallelize]
    public void OpenClBuildOptions_DebugInfo_AddsDebugFlag() {
        // Arrange
        var kernel = new KernelDescriptor("K", "k", null, openClSource: "__kernel void k() {}", openClCompilerOptions: ["-cl-fast-relaxed-math"]);
        var previous = JanusRuntime.DebugInfo;

        try {
            // Act
            JanusRuntime.DebugInfo = KernelDebugInfo.None;
            var release = OpenClBackend.BuildOptions(kernel, null, kernel.OpenClSource!);
            JanusRuntime.DebugInfo = KernelDebugInfo.LineInfo;
            var debug = OpenClBackend.BuildOptions(kernel, null, kernel.OpenClSource!);

            // Assert
            Assert.AreEqual("-cl-fast-relaxed-math", release);
            Assert.AreEqual("-cl-fast-relaxed-math -g", debug);
        } finally {
            JanusRuntime.DebugInfo = previous;
        }
    }

    /// <summary>
    /// An empty backend order is rejected.
    /// </summary>
    [TestMethod]
    public void BackendOrder_Empty_Throws() {
        // Act & Assert
        Assert.ThrowsExactly<ArgumentException>(() => JanusRuntime.BackendOrder = []);
    }
}
