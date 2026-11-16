// ============================================================================
// JanusCompute
// File: BlackScholes.cu
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Black-Scholes pricing of European call and put options, one option per thread
//     C = S N(d1) - K e^(-rT) N(d2),  P = K e^(-rT) N(-d2) - S N(-d1)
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
extern "C" __global__ void black_scholes(const float* spot, const float* strike, const float* maturity,
                                         float* call, float* put, float rate, float volatility, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float s = spot[i];
    float k = strike[i];
    float t = maturity[i];
    float sqrtT = sqrtf(t);
    float d1 = (logf(s / k) + (rate + 0.5f * volatility * volatility) * t) / (volatility * sqrtT);
    float d2 = d1 - volatility * sqrtT;
    float discountedStrike = k * expf(-rate * t);

    call[i] = s * normcdff(d1) - discountedStrike * normcdff(d2);
    put[i] = discountedStrike * normcdff(-d2) - s * normcdff(-d1);
}
