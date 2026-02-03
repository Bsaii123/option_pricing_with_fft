import numpy as np
from scipy.stats import norm
from scipy.integrate import quad
import matplotlib.pyplot as plt
from scipy.special import ndtr


# Implementation of the closed-form solution of the Black Scholes Model
def price_call_black_scholes(k, s0, sd, T, r):
    d1 = (np.log(s0/k)+ (r+sd**2/2)*T)/ (sd*np.sqrt(T))
    d2 = d1 - sd * np.sqrt(T)
    price = s0*norm.cdf(d1) - k * np.exp(-r*T)*norm.cdf(d2)
    return price


# The "naive" implementation of pricing a call option using a Fourier Transform
def price_call_ft(x, s0, r, sd, T, alpha=1):
    k = np.log(x)

    # The Characteristic Function phi(w)
    def phi(w):
        return np.exp(1j * (np.log(s0) + (r-sd**2/2)*T)* w - (sd**2 * T * w**2)/2)
    
    #The Integral we will evaluate from -inf to +inf
    def integrand(w):
        return np.exp(-1j * w * k) * (np.exp(-r * T) * phi(w - (alpha + 1) * 1j))/ (alpha**2 + alpha - w**2 + 1j * (2*alpha +1) * w)
    
    I = quad(integrand, -np.inf, np.inf)
    price = (np.exp(-alpha * k) / (2 * np.pi)) * I[0] 

    return price


#Implementation of the DFT using 2 for-loops, O(N^2)
def price_calls_dft(s0, sd, r, T, N=4096, alpha=1, dk=0.005):

    #The Characteristic Function (CHANGE THIS FOR ANOTHER MODEL IMPLEMENTATION)
    def char_fun(u):
        x0 = np.log(s0)
        mu = x0 + (r - 0.5 * sd**2) * T
        return np.exp(1j * u * mu - 0.5 * sd**2*T * u**2)

    j = np.arange(N)

    # Calculate the grid spacing
    delta_omega = 2.0 * np.pi / (N * dk)
    omega = (-N/2 + j) * delta_omega

    # Create and center the log-strike grid at 0
    k = (-N/2 +j) * dk
    K = np.exp(k)

    #Weights of the sampled points for integral aproximation
    w = np.ones(N)
    w[0] = 0.5
    w[-1] = 0.5

    # Calculate PSI
    u_shift = omega - 1j * (alpha + 1)
    phi = char_fun(u_shift)
    denom = (alpha**2 + alpha - omega**2) + 1j * (2*alpha + 1) * omega
    psi = np.exp(-r * T) * phi / denom

    # DFT input sequence: w_j * exp(i*pi*j) * psi(omega_j)
    x = w * np.exp(1j * np.pi * j) * psi

    # The DFT itself
    X = np.zeros(N, dtype=np.complex128)
    for n in range(N):
        s = 0.0 + 0.0j
        for jj in range(N):
            s += x[jj] * np.exp(-2j * np.pi * jj * n / N)
        X[n] = s 

    #Calculate the call prices
    C = np.zeros(N, dtype=float)
    for n in range(N):
        pref = np.exp(-alpha * k[n]) * np.exp(1j*np.pi*n) * np.exp(-1j*np.pi*N/2.0) * (delta_omega / (2*np.pi))
        C[n] = np.real(pref * X[n])

    # The return format is: Log-Strike grid, Call-Price grid
    return K, C




#Implementation of the DFT using the FFT algorithm, O(NlogN)
def price_calls_dft_fft(s0, sd, r, T, N=4096, alpha=1, dk=0.005):

    
    #The Characteristic Function (CHANGE THIS FOR ANOTHER MODEL IMPLEMENTATION)
    def char_fun(u):
        x0 = np.log(s0)
        mu = x0 + (r - 0.5 * sd**2) * T
        return np.exp(1j * u * mu - 0.5 * sd**2*T * u**2)

    j = np.arange(N)

     # Calculate the grid spacing
    delta_omega = 2.0 * np.pi / (N * dk)
    omega = (-N/2 + j) * delta_omega

 
    # Create and center the log-strike grid at 0
    k = (-N/2 +j) * dk
    K = np.exp(k)

    #Weights of the sampled points for integral aproximation
    w = np.ones(N)
    w[0] = 0.5
    w[-1] = 0.5

    # Calculate PSI
    u_shift = omega - 1j * (alpha + 1)
    phi = char_fun(u_shift)
    denom = (alpha**2 + alpha - omega**2) + 1j * (2*alpha + 1) * omega
    psi = np.exp(-r * T) * phi / denom

    # DFT input sequence
    x = w * np.exp(1j * np.pi * j) * psi

    # DFT using FFT (THIS IS DIFFERENT FROM THE ABOVE IMPLEMENTATION)
    X = np.fft.fft(x)

    #Calculate Call Prices
    n = np.arange(N)
    pref = (np.exp(-alpha * k) * np.exp(1j * np.pi * n) * np.exp(-1j * np.pi * N / 2.0) * (delta_omega / (2 * np.pi)))
    C = np.real(pref * X)

    # The return format is: Strike grid, Call-Price grid
    return K, C



# We will use these inputs for our example
s0 = 100
sd = 0.3
r = 0.05
T = 1

# Strike Prices
xpoints = np.linspace(20,150,65)

ypoints_bs = []
ypoints_ft = []

# Call Prices using the closed-form solution
for el in xpoints:
    ypoints_bs.append(price_call_black_scholes(el, s0, sd, T, r))

# Call Prices using the normal FT integral
for el in xpoints:
    ypoints_ft.append(price_call_ft(el, s0, r, sd, T))

# Call Prices using the basic DFT implementation
Kgrid1, Cgrid1 = price_calls_dft(s0, sd, r, T)

ypoints_dft = np.interp(xpoints, Kgrid1, Cgrid1)

# Call Prices using the FFT DFT implementation
Kgrid2, Cgrid2 = price_calls_dft_fft(s0, sd, r, T)
ypoints_dft_fft = np.interp(xpoints, Kgrid2, Cgrid2)

# Plot all the points
plt.plot(xpoints, ypoints_bs, marker='o', markerfacecolor='none', label = 'BS')
plt.plot(xpoints, ypoints_ft, marker='v', markerfacecolor='none', label = 'BS-FT')
plt.plot(xpoints, ypoints_dft, marker="2", markerfacecolor='none', label = 'BS-DFT' )
plt.plot(xpoints, ypoints_dft_fft, marker="*", markerfacecolor='none', label = 'BS-DFT-FFT' )

plt.xlabel('Strike Price K')
plt.ylabel('Call Price')
plt.ylim(bottom=0)
plt.legend()
plt.show()
