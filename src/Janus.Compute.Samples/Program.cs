// ============================================================================
// JanusCompute
// File: Program.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Command-line demos for Janus Compute: device info, kernels, runtime formulas and PTX output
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
using System.Diagnostics;
using Janus.Compute;
using Janus.Compute.Samples.Formula;
using Janus.Compute.Samples.Kernels;

namespace Janus.Compute.Samples;

/// <summary>
/// Command-line demos for Janus Compute.
/// </summary>
internal static class Program {
    /// <summary>
    /// The usage text.
    /// </summary>
    private const string Usage = """
        Usage: Janus.Compute.Samples [command] [options]

        Commands:
          info                 Show GPU, driver and NVRTC status
          saxpy                y = a * x + y                       ([InOut] array)
          blackscholes         Black-Scholes call/put pricing      (kernel from a .cu file)
          montecarlo           Monte Carlo European call pricing   (inline kernel)
          matmul               Dense matrix multiplication
          formula "<expr>"     Compile a formula in x at runtime, e.g. "sin(x) * exp(-x / 10)"
          ptx "<expr>"         Print the CUDA source and PTX generated for a formula (needs NVRTC only)
          opencl "<expr>"      Print the OpenCL source generated for a formula and build it on the OpenCL device
          all                  Run every demo (default)

        Options:
          --mode <mode>        Auto (default), Gpu, Cpu or Verify
          --backend <list>     Backend order: cuda,opencl (default), opencl, cuda or opencl,cuda
          --opencl-device <d>  OpenCL device: gpu (default, Intel first), cpu, any, or part of a device name
          --size <n>           Problem size (default 1000000)
          --verbose            Print Janus diagnostics (compilations, cache hits, verification)
          --kernel-debug <l>   Debug info for Nsight: none (default), lineinfo (profiling) or full (debugging)
        """;

    /// <summary>
    /// Entry point.
    /// </summary>
    /// <param name="args">The command-line arguments.</param>
    /// <returns>The process exit code.</returns>
    private static int Main(string[] args) {
        var positional = new List<string>();
        var size = 1_000_000;

        for (var i = 0; i < args.Length; i++) {
            switch (args[i]) {
                case "--mode" when i + 1 < args.Length:
                    JanusRuntime.ModeOverride = Enum.Parse<ExecutionMode>(args[++i], ignoreCase: true);
                    break;
                case "--size" when i + 1 < args.Length:
                    size = int.Parse(args[++i]);
                    break;
                case "--backend" when i + 1 < args.Length:
                    JanusRuntime.BackendOrder = JanusRuntime.ParseBackendOrder(args[++i]) ?? throw new FormatException($"Unknown backend list '{args[i]}'.");
                    break;
                case "--opencl-device" when i + 1 < args.Length:
                    JanusRuntime.OpenClDeviceSelector = args[++i];
                    break;
                case "--kernel-debug" when i + 1 < args.Length:
                    JanusRuntime.DebugInfo = Enum.Parse<KernelDebugInfo>(args[++i], ignoreCase: true);
                    break;
                case "--verbose":
                    JanusRuntime.Log = message => Console.WriteLine("  " + message);
                    break;
                case "-h" or "--help":
                    Console.WriteLine(Usage);
                    return 0;
                default:
                    positional.Add(args[i]);
                    break;
            }
        }

        var command = positional.Count > 0 ? positional[0].ToLowerInvariant() : "all";
        var formula = positional.Count > 1 ? positional[1] : "sin(x) * exp(-x / 10) + 0.5 * x ^ 2";

        try {
            switch (command) {
                case "info": Info(); break;
                case "saxpy": Saxpy(size); break;
                case "blackscholes": BlackScholes(size); break;
                case "montecarlo": MonteCarlo(size); break;
                case "matmul": MatrixMultiply(); break;
                case "formula": Formula(formula, size); break;
                case "ptx": Ptx(formula); break;
                case "opencl": OpenCl(formula); break;
                case "all":
                    Info();
                    Saxpy(size);
                    BlackScholes(size);
                    MonteCarlo(size);
                    MatrixMultiply();
                    Formula(formula, size);
                    break;
                default:
                    Console.WriteLine(Usage);
                    return 1;
            }

            return 0;
        } catch (JanusException ex) {
            Console.Error.WriteLine($"{ex.GetType().Name}: {ex.Message}");
            return 2;
        } catch (FormatException ex) {
            Console.Error.WriteLine(ex.Message);
            return 1;
        }
    }

    /// <summary>
    /// Prints GPU, driver and NVRTC status.
    /// </summary>
    private static void Info() {
        Header("Environment");
        Console.WriteLine($"GPU available : {JanusRuntime.IsGpuAvailable}");
        Console.WriteLine($"Backend order : {string.Join(" > ", JanusRuntime.BackendOrder)} > CPU");
        foreach (var status in JanusRuntime.GetBackendStatus())
            Console.WriteLine($"  {status.Backend,-11} : {(status.IsAvailable ? "available, " : "unavailable, ")}{status.Details}");

        var openClDevices = JanusRuntime.GetOpenClDevices();
        Console.WriteLine($"OpenCL devices: {(openClDevices.Count == 0 ? "none" : string.Empty)}");
        foreach (var openClDevice in openClDevices)
            Console.WriteLine($"  {(openClDevice.Name == JanusRuntime.OpenClDevice?.Name ? "*" : " ")} {openClDevice}");
        Console.WriteLine($"OpenCL select : {JanusRuntime.OpenClDeviceSelector}");
        Console.WriteLine($"NVRTC         : {(KernelCompiler.IsAvailable ? $"{KernelCompiler.NvrtcVersion} (CUBIN {(KernelCompiler.SupportsCubin ? "supported" : "not supported")})" : KernelCompiler.UnavailableReason)}");
        Console.WriteLine($"Kernel cache  : {JanusRuntime.CacheDirectory ?? "(disabled)"}");
        Console.WriteLine($"Kernel debug  : {JanusRuntime.DebugInfo}{(JanusRuntime.DebugInfo == KernelDebugInfo.None ? string.Empty : $" (sources in {JanusRuntime.KernelSourceDirectory})")}");
        Console.WriteLine($"Mode override : {JanusRuntime.ModeOverride?.ToString() ?? Environment.GetEnvironmentVariable(JanusRuntime.ModeVariable) ?? "(none)"}");
    }

    /// <summary>
    /// Runs the SAXPY demo.
    /// </summary>
    /// <param name="n">The number of elements.</param>
    private static void Saxpy(int n) {
        Header($"SAXPY, {n:N0} elements");
        var x = Enumerable.Range(0, n).Select(i => (float)i).ToArray();
        var y = Enumerable.Repeat(1.0f, n).ToArray();

        Time(() => {
            Array.Fill(y, 1.0f);
            LinearAlgebra.Saxpy(2.0f, x, y, n);
        }, ResolvedMode(n));
        Console.WriteLine($"y[0..3] = {string.Join(", ", y.Take(4))}   (expected 1, 3, 5, 7)");
    }

    /// <summary>
    /// Runs the Black-Scholes demo.
    /// </summary>
    /// <param name="n">The number of options.</param>
    private static void BlackScholes(int n) {
        Header($"Black-Scholes, {n:N0} options");
        var random = new Random(42);
        var spot = new float[n];
        var strike = new float[n];
        var maturity = new float[n];
        for (var i = 0; i < n; i++) {
            spot[i] = 50f + 100f * random.NextSingle();
            strike[i] = 50f + 100f * random.NextSingle();
            maturity[i] = 0.25f + 2f * random.NextSingle();
        }

        // A textbook case first: S = K = 100, T = 1, r = 5%, sigma = 20%  ->  call 10.4506, put 5.5735.
        spot[0] = 100f;
        strike[0] = 100f;
        maturity[0] = 1f;

        var call = new float[n];
        var put = new float[n];
        Time(() => OptionPricing.BlackScholes(spot, strike, maturity, call, put, 0.05f, 0.2f, n), ResolvedMode(n, 10_000));
        Console.WriteLine($"Option 0: call = {call[0]:F4} (expected 10.4506), put = {put[0]:F4} (expected 5.5735)");
    }

    /// <summary>
    /// Runs the Monte Carlo demo.
    /// </summary>
    /// <param name="paths">The number of paths.</param>
    private static void MonteCarlo(int paths) {
        Header($"Monte Carlo European call, {paths:N0} paths");
        var payoffs = new float[paths];
        Time(() => OptionPricing.MonteCarloCall(payoffs, 100f, 100f, 0.05f, 0.2f, 1f, 1234u, paths), ResolvedMode(paths));
        var price = payoffs.Average(p => (double)p);
        Console.WriteLine($"Price = {price:F4} (Black-Scholes closed form 10.4506; error shrinks as 1/sqrt(paths))");
    }

    /// <summary>
    /// Runs the matrix multiplication demo.
    /// </summary>
    private static void MatrixMultiply() {
        const int m = 512, k = 512, n = 512;
        Header($"Matrix multiply, {m}x{k} * {k}x{n}");
        var random = new Random(7);
        var a = Enumerable.Range(0, m * k).Select(_ => random.NextSingle()).ToArray();
        var b = Enumerable.Range(0, k * n).Select(_ => random.NextSingle()).ToArray();
        var c = new float[m * n];

        Time(() => LinearAlgebra.MatrixMultiply(a, b, c, m, n, k), ResolvedMode(m * n));
        var check = 0f;
        for (var i = 0; i < k; i++)
            check += a[i] * b[i * n];
        Console.WriteLine($"c[0,0] = {c[0]:F4} (direct dot product {check:F4})");
    }

    /// <summary>
    /// Runs the runtime formula demo.
    /// </summary>
    /// <param name="formula">The formula in x.</param>
    /// <param name="n">The number of inputs.</param>
    private static void Formula(string formula, int n) {
        Header($"Runtime formula, {n:N0} values");
        var kernel = new FormulaKernel(formula);
        Console.WriteLine($"Formula : {kernel.Formula}");
        Console.WriteLine($"CUDA    : {kernel.CudaExpression}");
        Console.WriteLine($"OpenCL  : {kernel.OpenClExpression}");

        var input = Enumerable.Range(0, n).Select(i => i / 1000f).ToArray();
        float[] results = [];
        var mode = ExecutionMode.Auto;
        Time(() => (results, mode) = kernel.Run(input), ResolvedMode(n));
        Console.WriteLine($"f({input[1]}) = {results[1]:G6}, f({input[^1]}) = {results[^1]:G6}");
    }

    /// <summary>
    /// Prints the CUDA source and PTX generated for a formula.
    /// </summary>
    /// <param name="formula">The formula in x.</param>
    private static void Ptx(string formula) {
        var kernel = new FormulaKernel(formula);
        Header("CUDA source");
        Console.WriteLine(kernel.CudaSource);
        Header("PTX");
        Console.WriteLine(KernelCompiler.CompileToPtxText(kernel.Descriptor, JanusRuntime.Device?.Architecture));
    }

    /// <summary>
    /// Prints the OpenCL source generated for a formula and builds it on the selected OpenCL device.
    /// </summary>
    /// <param name="formula">The formula in x.</param>
    private static void OpenCl(string formula) {
        var kernel = new FormulaKernel(formula);
        Header("OpenCL source");
        Console.WriteLine(kernel.OpenClSource);
        Header("Build");
        var compiled = (OpenClCompiledKernel)JanusRuntime.GetKernel(kernel.Descriptor, ComputeBackend.OpenCl);
        Console.WriteLine($"Built for {compiled.Device} with work-group size {compiled.WorkGroupSize}.");
    }

    /// <summary>
    /// Gets the mode a call will run in, for display.
    /// </summary>
    /// <param name="workItems">The number of work items.</param>
    /// <param name="minimumGpuWorkItems">The minimum number of GPU work items.</param>
    /// <returns>The <see cref="ExecutionMode" />.</returns>
    private static ExecutionMode ResolvedMode(long workItems, long minimumGpuWorkItems = 0) {
        return JanusRuntime.ResolveMode(ExecutionMode.Auto, workItems, minimumGpuWorkItems);
    }

    /// <summary>
    /// Runs an action and prints how long it took. The first GPU call includes kernel compilation,
    /// so the action is timed twice.
    /// </summary>
    /// <param name="action">The action.</param>
    /// <param name="mode">The mode the action runs in.</param>
    private static void Time(Action action, ExecutionMode mode) {
        var watch = Stopwatch.StartNew();
        action();
        var first = watch.Elapsed.TotalMilliseconds;
        watch.Restart();
        action();
        var note = mode == ExecutionMode.Cpu ? string.Empty : " (includes kernel compilation)";
        Console.WriteLine($"Ran on {DescribeTarget(mode)}: first call {first:F1} ms{note}, second call {watch.Elapsed.TotalMilliseconds:F1} ms");
    }

    /// <summary>
    /// Describes where a mode runs: the CPU, or the first available backend and its device.
    /// Every sample kernel has both CUDA and OpenCL source, so the first available backend is the one used.
    /// </summary>
    /// <param name="mode">The resolved mode.</param>
    /// <returns>System.String.</returns>
    private static string DescribeTarget(ExecutionMode mode) {
        if (mode == ExecutionMode.Cpu)
            return "CPU (C# reference)";

        var backend = JanusRuntime.GetBackendStatus().FirstOrDefault(b => b.IsAvailable);
        var device = backend?.Backend == ComputeBackend.Cuda ? JanusRuntime.Device?.Name : JanusRuntime.OpenClDevice?.Name;
        return $"{backend?.Backend} on {device}{(mode == ExecutionMode.Verify ? ", verified against the C# reference" : string.Empty)}";
    }

    /// <summary>
    /// Prints a section header.
    /// </summary>
    /// <param name="title">The title.</param>
    private static void Header(string title) {
        Console.WriteLine();
        Console.WriteLine($"=== {title} ===");
    }
}
