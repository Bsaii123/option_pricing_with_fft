# Pricing Options using Fourier Transforms and Fast Fourier Transforms
Implementation of Option Pricing using FFT, the process is described in our published paper at LINK

You will find 4 functions in the file: 
- `price_call_black_scholes` which is an intuitive implementation of the Black-Scholes Formula
- `price_call_ft` which is the implementation of a simple Fourier Transform by evaluating the integral
- `price_calls_dft` which is the implementation of the DFT by using 2 nested for-loops. To use it with another model it's enough to change the characteristic function. O(N^2)
- `price_calls_dft-fft` which is the implementation of the DFT by using Fast Fourier Transform. To use it with another model it's enough to change the characteristic function. O(NlogN)
