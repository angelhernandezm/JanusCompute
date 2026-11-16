// ============================================================================
// JanusCompute
// File: ExecutionModeTests.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Tests for execution mode resolution and generated CPU fallback dispatch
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
using Janus.Compute.Testing.Helpers;

namespace Janus.Compute.Testing.Runtime;

/// <summary>
/// Tests for execution mode resolution and the CPU fallback wired by the generated code.
/// These tests change <see cref="JanusRuntime.ModeOverride" />, so they do not run in parallel.
/// </summary>
[TestClass]
[DoNotParallelize]
public class ExecutionModeTests {
    /// <summary>
    /// Resets the global mode override after each test.
    /// </summary>
    [TestCleanup]
    public void Cleanup() => JanusRuntime.ModeOverride = null;

    /// <summary>
    /// The Cpu override must run the C# reference implementation.
    /// </summary>
    [TestMethod]
    public void GeneratedKernel_CpuOverride_RunsReferenceImplementation() {
        // Arrange
        JanusRuntime.ModeOverride = ExecutionMode.Cpu;
        var values = new[] { 1, 2, 3 };
        var result = new int[3];
        var before = TestKernels.CpuCalls;

        // Act
        TestKernels.AddOne(values, result, values.Length);

        // Assert
        CollectionAssert.AreEqual(new[] { 2, 3, 4 }, result);
        Assert.AreEqual(before + 1, TestKernels.CpuCalls);
    }

    /// <summary>
    /// Auto must fall back to the CPU when no GPU is present.
    /// </summary>
    [TestMethod]
    public void GeneratedKernel_AutoWithoutGpu_FallsBackToCpu() {
        if (JanusRuntime.IsGpuAvailable)
            Assert.Inconclusive("A GPU is available; the CPU fallback is not exercised.");

        // Arrange
        var values = new[] { 10, 20 };
        var result = new int[2];

        // Act
        TestKernels.AddOne(values, result, values.Length);

        // Assert
        CollectionAssert.AreEqual(new[] { 11, 21 }, result);
    }

    /// <summary>
    /// A kernel without a CPU reference must throw when the CPU path is selected.
    /// </summary>
    [TestMethod]
    public void GeneratedKernel_CpuModeWithoutFallback_Throws() {
        // Arrange
        JanusRuntime.ModeOverride = ExecutionMode.Cpu;

        // Act & Assert
        Assert.ThrowsExactly<JanusCpuFallbackMissingException>(() => TestKernels.GpuOnly(new float[4]));
    }

    /// <summary>
    /// Generated code must reject null arrays.
    /// </summary>
    [TestMethod]
    public void GeneratedKernel_NullArray_ThrowsArgumentNullException() {
        // Act & Assert
        Assert.ThrowsExactly<ArgumentNullException>(() => TestKernels.AddOne(null!, new int[1], 1));
    }

    /// <summary>
    /// Gpu and Verify must throw when no GPU is present.
    /// </summary>
    /// <param name="mode">The requested mode.</param>
    [TestMethod]
    [DataRow(ExecutionMode.Gpu)]
    [DataRow(ExecutionMode.Verify)]
    public void ResolveMode_GpuRequiredWithoutGpu_Throws(ExecutionMode mode) {
        if (JanusRuntime.IsGpuAvailable)
            Assert.Inconclusive("A GPU is available.");

        // Act & Assert
        Assert.ThrowsExactly<JanusGpuUnavailableException>(() => JanusRuntime.ResolveMode(mode));
    }

    /// <summary>
    /// Auto must pick the CPU when the work size is below the threshold, even with a GPU.
    /// </summary>
    [TestMethod]
    public void ResolveMode_AutoBelowThreshold_ReturnsCpu() {
        // Act
        var mode = JanusRuntime.ResolveMode(ExecutionMode.Auto, workItems: 10, minimumGpuWorkItems: 1000);

        // Assert
        Assert.AreEqual(ExecutionMode.Cpu, mode);
    }

    /// <summary>
    /// The override must take precedence over the attribute mode.
    /// </summary>
    [TestMethod]
    public void ResolveMode_OverrideSet_TakesPrecedence() {
        // Arrange
        JanusRuntime.ModeOverride = ExecutionMode.Cpu;

        // Act
        var mode = JanusRuntime.ResolveMode(ExecutionMode.Gpu);

        // Assert
        Assert.AreEqual(ExecutionMode.Cpu, mode);
    }

    /// <summary>
    /// The resolved mode is never Auto.
    /// </summary>
    [TestMethod]
    public void ResolveMode_Auto_NeverReturnsAuto() {
        // Act
        var mode = JanusRuntime.ResolveMode(ExecutionMode.Auto);

        // Assert
        Assert.AreNotEqual(ExecutionMode.Auto, mode);
    }
}
