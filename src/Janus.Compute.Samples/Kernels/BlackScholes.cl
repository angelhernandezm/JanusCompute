// ============================================================================
// JanusCompute
// File: BlackScholes.cl
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Black-Scholes pricing of European call and put options in OpenCL C, one option per work-item
//     C = S N(d1) - K e^(-rT) N(d2),  P = K e^(-rT) N(-d2) - S N(-d1);  N(x) = erfc(-x / sqrt(2)) / 2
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
float normal_cdf(float x) {
    return 0.5f * erfc(-x * M_SQRT1_2_F);
}

__kernel void black_scholes(__global const float* spot, __global const float* strike, __global const float* maturity,
                            __global float* call, __global float* put, float rate, float volatility, int n) {
    int i = get_global_id(0);
    if (i >= n) return;

    float s = spot[i];
    float k = strike[i];
    float t = maturity[i];
    float sqrtT = sqrt(t);
    float d1 = (log(s / k) + (rate + 0.5f * volatility * volatility) * t) / (volatility * sqrtT);
    float d2 = d1 - volatility * sqrtT;
    float discountedStrike = k * exp(-rate * t);

    call[i] = s * normal_cdf(d1) - discountedStrike * normal_cdf(d2);
    put[i] = discountedStrike * normal_cdf(-d2) - s * normal_cdf(-d1);
}
