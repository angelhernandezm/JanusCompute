// ============================================================================
// JanusCompute
// File: JanusKernelGeneratorTests.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Tests for the code and diagnostics produced by the Janus source generator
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
namespace Janus.Compute.Testing.Generators;

/// <summary>
/// Tests for the code and diagnostics produced by the Janus source generator.
/// </summary>
[TestClass]
public class JanusKernelGeneratorTests {
    /// <summary>
    /// A valid CUDA kernel declaration used by several tests.
    /// </summary>
    private const string ScaleSource = "\"\"\"extern \"C\" __global__ void scale(const float* a, float* c, float k, int n) { }\"\"\"";

    /// <summary>
    /// A valid kernel must generate code that compiles, with no diagnostics.
    /// </summary>
    [TestMethod]
    public void Generate_ValidKernel_CompilesWithoutDiagnostics() {
        // Arrange
        var source = $$"""
            using Janus.Compute;
            namespace Demo;
            public static partial class Outer {
                public static partial class Vectors {
                    [JanusKernel(EntryPoint = "scale", Source = {{ScaleSource}})]
                    public static partial void Scale(float[] a, [Output] float[] c, float k, int n);
                    private static void ScaleCpu(float[] a, float[] c, float k, int n) { }
                }
            }
            """;

        // Act
        var result = GeneratorHarness.Run(source);

        // Assert
        Assert.AreEqual(0, result.Diagnostics.Length, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.AreEqual(0, result.CompilationErrors.Count, string.Join(Environment.NewLine, result.CompilationErrors));
        Assert.AreEqual(1, result.GeneratedSources.Count);
        var generated = result.GeneratedSources[0];
        StringAssert.Contains(generated, "MIT License");
        StringAssert.Contains(generated, "__janusArgs.AddOutput(c);");
        StringAssert.Contains(generated, "ScaleCpu(a, c, k, n);");
        StringAssert.Contains(generated, "(long)c.Length");
    }

    /// <summary>
    /// Instance kernels, keyword parameter names and record types must be supported.
    /// </summary>
    [TestMethod]
    public void Generate_InstanceKernelInRecordWithKeywordParameter_Compiles() {
        // Arrange
        var source = """
            using Janus.Compute;
            public partial record struct Filters {
                [JanusKernel(EntryPoint = "f", LaunchSize = "count", Source = "extern \"C\" __global__ void f(double* @in, long count) { }")]
                internal partial void Apply([InOut] double[] @in, long count);
                private void ApplyCpu(double[] @in, long count) { }
            }
            """;

        // Act
        var result = GeneratorHarness.Run(source);

        // Assert
        Assert.AreEqual(0, result.CompilationErrors.Count, string.Join(Environment.NewLine, result.CompilationErrors));
        StringAssert.Contains(result.GeneratedSources[0], "(long)count");
    }

    /// <summary>
    /// Kernel source can come from an additional .cu file.
    /// </summary>
    [TestMethod]
    public void Generate_SourceFile_EmbedsFileContents() {
        // Arrange
        var source = """
            using Janus.Compute;
            public static partial class K {
                [JanusKernel(EntryPoint = "fill", SourceFile = "Kernels/fill.cu")]
                public static partial void Fill([Output] int[] data);
                private static void FillCpu(int[] data) { }
            }
            """;

        // Act
        var result = GeneratorHarness.Run(source, ("/repo/src/Kernels/fill.cu", "extern \"C\" __global__ void fill(int* data) { data[0] = 42; }"));

        // Assert
        Assert.AreEqual(0, result.Diagnostics.Length, string.Join(Environment.NewLine, result.Diagnostics));
        StringAssert.Contains(result.GeneratedSources[0], "data[0] = 42;");
    }

    /// <summary>
    /// Each invalid declaration must produce the expected diagnostic.
    /// </summary>
    /// <param name="declaration">The member declarations inside a partial class.</param>
    /// <param name="expectedId">The expected diagnostic ID.</param>
    [TestMethod]
    [DataRow("[JanusKernel(EntryPoint = \"scale\", Source = S)] public static void Scale(float[] a) { }", "JNS001")]
    [DataRow("[JanusKernel(EntryPoint = \"scale\", Source = S)] public static partial int Scale(float[] a);", "JNS001")]
    [DataRow("[JanusKernel(EntryPoint = \"scale\", Source = S)] public static partial void Scale(string a, float[] b);", "JNS003")]
    [DataRow("[JanusKernel(EntryPoint = \"scale\", Source = S)] public static partial void Scale(ref float[] a);", "JNS003")]
    [DataRow("[JanusKernel(Source = S)] public static partial void Scale(float[] a);", "JNS004")]
    [DataRow("[JanusKernel(EntryPoint = \"scale\")] public static partial void Scale(float[] a);", "JNS005")]
    [DataRow("[JanusKernel(EntryPoint = \"scale\", Source = S, SourceFile = \"a.cu\")] public static partial void Scale(float[] a);", "JNS005")]
    [DataRow("[JanusKernel(EntryPoint = \"scale\", Source = S)] public static partial void Scale(float[] a);", "JNS007")]
    [DataRow("[JanusKernel(EntryPoint = \"scale\", Source = S, LaunchSize = \"missing\")] public static partial void Scale(float[] a);", "JNS008")]
    [DataRow("[JanusKernel(EntryPoint = \"scale\", Source = S)] public static partial void Scale(float k);", "JNS009")]
    [DataRow("[JanusKernel(EntryPoint = \"scale\", Source = S)] public static partial void Scale(float[] a, [Output] float k);", "JNS010")]
    [DataRow("[JanusKernel(EntryPoint = \"scale\", Source = S, ThreadsPerBlock = 2048)] public static partial void Scale(float[] a);", "JNS011")]
    [DataRow("[JanusKernel(EntryPoint = \"other\", Source = S)] public static partial void Scale(float[] a);", "JNS012")]
    [DataRow("[JanusKernel(EntryPoint = \"scale\", Source = S)] public static partial void Scale(float[] a); private void ScaleCpu(float[] a) { }", "JNS013")]
    [DataRow("[JanusKernel(EntryPoint = \"scale\", OpenClSource = C, OpenClSourceFile = \"a.cl\")] public static partial void Scale(float[] a);", "JNS005")]
    [DataRow("[JanusKernel(EntryPoint = \"other\", OpenClSource = C)] public static partial void Scale(float[] a);", "JNS014")]
    public void Generate_InvalidDeclaration_ReportsDiagnostic(string declaration, string expectedId) {
        // Arrange
        var source = $$"""
            using Janus.Compute;
            public static partial class K {
                private const string S = "extern \"C\" __global__ void scale(float* a) { }";
                private const string C = "__kernel void scale(__global float* a) { }";
                {{declaration}}
            }
            """;

        // Act
        var result = GeneratorHarness.Run(source);

        // Assert
        CollectionAssert.Contains(result.Ids.ToList(), expectedId, string.Join(Environment.NewLine, result.Diagnostics));
    }

    /// <summary>
    /// A kernel with only OpenCL source must generate code that compiles, with no diagnostics.
    /// </summary>
    [TestMethod]
    public void Generate_OpenClOnlyKernel_CompilesWithoutDiagnostics() {
        // Arrange
        var source = """
            using Janus.Compute;
            public static partial class K {
                [JanusKernel(EntryPoint = "scale", OpenClCompilerOptions = "-cl-fast-relaxed-math", OpenClSource = "__kernel void scale(__global const float* a, __global float* c) { }")]
                public static partial void Scale(float[] a, [Output] float[] c);
                private static void ScaleCpu(float[] a, float[] c) { }
            }
            """;

        // Act
        var result = GeneratorHarness.Run(source);

        // Assert
        Assert.AreEqual(0, result.Diagnostics.Length, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.AreEqual(0, result.CompilationErrors.Count, string.Join(Environment.NewLine, result.CompilationErrors));
        var generated = result.GeneratedSources[0];
        StringAssert.Contains(generated, "__kernel void scale(");
        StringAssert.Contains(generated, "-cl-fast-relaxed-math");
        StringAssert.Contains(generated, "JanusRuntime.ResolveMode(__Janus_Scale_");
    }

    /// <summary>
    /// CUDA and OpenCL sources can both come from files.
    /// </summary>
    [TestMethod]
    public void Generate_CudaAndOpenClSourceFiles_EmbedsBoth() {
        // Arrange
        var source = """
            using Janus.Compute;
            public static partial class K {
                [JanusKernel(EntryPoint = "fill", SourceFile = "Kernels/fill.cu", OpenClSourceFile = "Kernels/fill.cl")]
                public static partial void Fill([Output] int[] data);
                private static void FillCpu(int[] data) { }
            }
            """;

        // Act
        var result = GeneratorHarness.Run(source,
            ("/repo/Kernels/fill.cu", "extern \"C\" __global__ void fill(int* data) { data[0] = 42; }"),
            ("/repo/Kernels/fill.cl", "__kernel void fill(__global int* data) { data[0] = 43; }"));

        // Assert
        Assert.AreEqual(0, result.Diagnostics.Length, string.Join(Environment.NewLine, result.Diagnostics));
        StringAssert.Contains(result.GeneratedSources[0], "data[0] = 42;");
        StringAssert.Contains(result.GeneratedSources[0], "data[0] = 43;");
    }

    /// <summary>
    /// A missing .cl file must be reported, and an entry point missing from a .cl file must warn.
    /// </summary>
    [TestMethod]
    public void Generate_OpenClSourceFileProblems_ReportJns006AndJns014() {
        // Arrange
        var source = """
            using Janus.Compute;
            public static partial class K {
                [JanusKernel(EntryPoint = "fill", OpenClSourceFile = "missing.cl")]
                public static partial void Fill([Output] int[] data);
                [JanusKernel(EntryPoint = "fill", OpenClSourceFile = "wrong.cl")]
                public static partial void Other([Output] int[] data);
                private static void FillCpu(int[] data) { }
                private static void OtherCpu(int[] data) { }
            }
            """;

        // Act
        var result = GeneratorHarness.Run(source, ("/repo/wrong.cl", "__kernel void something_else(__global int* data) { }"));

        // Assert
        CollectionAssert.Contains(result.Ids.ToList(), "JNS006");
        CollectionAssert.Contains(result.Ids.ToList(), "JNS014");
    }

    /// <summary>
    /// A non-partial containing type must be reported.
    /// </summary>
    [TestMethod]
    public void Generate_ContainingTypeNotPartial_ReportsJns002() {
        // Arrange
        var source = $$"""
            using Janus.Compute;
            public static class K {
                [JanusKernel(EntryPoint = "scale", Source = {{ScaleSource}})]
                public static partial void Scale(float[] a, [Output] float[] c, float k, int n);
            }
            """;

        // Act
        var result = GeneratorHarness.Run(source);

        // Assert
        CollectionAssert.Contains(result.Ids.ToList(), "JNS002");
    }

    /// <summary>
    /// A missing .cu file must be reported.
    /// </summary>
    [TestMethod]
    public void Generate_SourceFileMissing_ReportsJns006() {
        // Arrange
        var source = """
            using Janus.Compute;
            public static partial class K {
                [JanusKernel(EntryPoint = "fill", SourceFile = "Kernels/missing.cu")]
                public static partial void Fill([Output] int[] data);
                private static void FillCpu(int[] data) { }
            }
            """;

        // Act
        var result = GeneratorHarness.Run(source);

        // Assert
        CollectionAssert.Contains(result.Ids.ToList(), "JNS006");
    }
}
