#%%
import numpy as np
import h5py
import matplotlib.pyplot as plt
import os
from matplotlib.animation import FuncAnimation, PillowWriter
from config.definitions import HD5_DIR, GIF_DIR
from src.utils import save_data


Nx, Ny = 1024, 1024 # padded resolution
Lx, Ly = 32*np.pi, 32*np.pi #Size of the box, which sets the Fourier space resolution dkx, dky = 2*pi/Lx, 2*pi/Ly
dx,dy=Lx/Nx,Ly/Ny
dkx,dky=2*np.pi/Lx, 2*np.pi/Ly
xl,yl = np.arange(0,Lx,dx),np.arange(0,Ly,dy)
x,y = np.meshgrid(x,y,indexing="ij")
kxl=np.r_[0.5:int(Nx/2),-int(Nx/2):-0.1]*dkx
kyl=np.r_[0.5:int(Ny/2+1)]*dky
kx,ky=np.meshgrid(kxl,kyl,indexing='ij')

rhos = 2.2e-3
kx, ky = kx / rhos, ky / rhos
x, y = x * rhos, y * rhos
# physics setting 
U0         = -10 * np.ones_like(Nx) # 4.0 
S          = 0 # -30  #-50
dt, Nt     = 1e-4, 128
phase      = np.exp(1j * 2 * np.pi * np.random.random(kx.shape) - np.pi)
#%%

a, b = 1, 2
thtI = -np.pi / 3
kperpI = np.sqrt((kx * np.cos(thtI) + ky * np.sin(thtI)) ** 2 / a ** 2+ (kx * np.sin(thtI) - ky * np.cos(thtI)) ** 2 / b ** 2)

kperp = np.sqrt(kx  ** 2 + ky ** 2 )
# kperp = kperpI

k0I= 0.8 / rhos
sigI= 0.3 / rhos
alpI= 5
betI= 0.5
if betI > k0I ** 2 / (4 * sigI **2):
    print('ITG does not satisfy conditions of existence')
AI= 1

k0T= 2.5 / rhos
sigT= 0.8 / rhos
alpT= 3.2
betT= 1.5
if betT > k0T ** 2 / (4 * sigT **2):
    print('TEM does not satisfy conditions of existence')
AT= 0.3

print('set up ITG spectrum')

k2I = k0I / 2 * (1 + np.sqrt(1 + 4 * alpI * sigI**2 / k0I ** 2))
k1I = k0I / 2 * (1 + np.sqrt(1 - 4 * betI * sigI**2 / k0I ** 2))
BI = AI * np.exp(- (k2I - k0I) ** 2 / (2 * sigI ** 2)) * k2I ** alpI
CI = AI * np.exp(- (k1I - k0I) ** 2 / (2 * sigI ** 2)) * k1I ** (-betI)
# DI = BI * k3I ** (gamI - alpI)
fkI = np.exp(- (kperpI - k0I) **2 / (2 * sigI **2)) * (kperpI < k2I) * (kperpI >= k1I) + (BI / AI) * kperpI **(-alpI) * (kperpI >= k2I) + (CI / AI) * kperpI ** betI * (kperpI < k1I)

nkI = AI * fkI *  phase
nkI[-1:-int(Nx/2):-1,0]=nkI[1:int(Nx/2),0].conj()

print('set up TEM spectrum')
k2T = k0T / 2 * (1 + np.sqrt(1 + 4 * alpT * sigT**2 / k0T ** 2))
k1T = k0T / 2 * (1 + np.sqrt(1 - 4 * betT * sigT**2 / k0T ** 2))
BT = AT * np.exp(- (k2T - k0T) ** 2 / (2 * sigT ** 2)) * k2T ** alpT
CT = AT * np.exp(- (k1T - k0T) ** 2 / (2 * sigT ** 2)) * k1T ** (-betT)
fkT = np.exp(- (kperp - k0T) **2 / (2 * sigT **2)) * (kperp < k2T) * (kperp >= k1T) + (BT / AT) * kperp **(-alpT) * (kperp >= k2T) + (CT / AT) * kperp ** betT * (kperp < k1T)

print('set up spectrum')
nkT = AT * fkT  * phase
nkT[-1:-int(Nx/2):-1,0]=nkT[1:int(Nx/2),0].conj()

fk =  AI * fkI + AT * fkT
nk = fk  * phase
nk[-1:-int(Nx/2):-1,0]=nk[1:int(Nx/2),0].conj()


n = np.fft.irfft2(nk, norm='forward')
n /= np.sqrt(np.mean(np.abs(n)**2))
plt.pcolormesh(x, y, n.T, cmap = 'seismic')
plt.show()

plt.loglog(kperpI[:,0], fkI[:,0], kperpI[:,0], AT * fkT[:,0] , kperpI[:,0], AI * fkI[:,0] + AT *  fkT[:,0])
# %%
EI, ET = np.abs(nkI)**2, np.abs(nkT)**2
_kyl = kyl / rhos
ky_c       = k0I * 2
omega_ITG =  1.2 * _kyl / (1 + (_kyl / ky_c)**2)
ky_c       = k0T * 2
omega_TEM = -0.7* _kyl  / (1 + (_kyl / ky_c)**2)

omega_ky = (
    ( EI * omega_ITG[None, :]+ ET  * omega_TEM[None, :]).sum(axis=0)
    / ((EI + ET ).sum(axis=0) + 1e-12)
)


fig, ax = plt.subplots(1, 2, figsize = (8, 3))
ax[0].plot(_kyl * 1e-2 , omega_ITG, c = 'b', label = 'ITG')
ax[0].plot(_kyl * 1e-2 , omega_TEM, c = 'g', label = 'TEM')
ax[0].plot(_kyl * 1e-2 , omega_ky, c = 'm', )
ax[0].set_xlim(0,20)
ax[0].set_xlabel(r'$k_y$ [$cm^{-1}$]', fontsize = 12)
ax[0].set_ylabel(r'$\omega$ ($k_y$)', fontsize = 12)
ax[0].legend(loc = 5)
ax[0].grid(c = 'silver', ls= '--', lw = 0.5)


ax[1].axhline(0, c = 'k', ls = '--')
ax[1].plot(_kyl * 1e-2 , omega_ITG / _kyl, c = 'b', label = 'ITG')
ax[1].plot(_kyl * 1e-2 , omega_TEM / _kyl, c = 'g', label = 'TEM')
ax[1].plot(_kyl * 1e-2 , omega_ky / _kyl, c = 'm', )
ax[1].set_xlim(0,20)
ax[1].set_xlabel(r'$k_y$ [$cm^{-1}$]', fontsize = 12)
ax[1].set_ylabel(r'$v_\phi$ ', fontsize = 12)
ax[1].legend(loc = 1)
ax[1].grid(c = 'silver', ls= '--', lw = 0.5)
# %%

n_xky0 = np.fft.rfft(n, axis = 1)

# time vector 
t = np.linspace(0, dt * Nt, Nt)

# velocity profiles
U_y      = U0 + S * xl

# main simulation
U_xky  = np.einsum('i,j->ij', U_y, kyl)
n_txky = np.einsum('ij,ijl->lij',n_xky0,np.exp(-1j*np.multiply.outer(omega_ky +  U_xky,t)))
# %%
#%%
block = 10
output_file = HD5_DIR.joinpath('kolmogorov/advection_ITG.h5')

# Convert data to complex64 before saving
n_txky_complex64 = n_txky.astype(np.complex64)  # assuming n_xkyt shape (nt, nx, nky)

if not output_file.parent.exists():
    os.makedirs(output_file.parent)
    
print(f'Saving map into {output_file}')
with h5py.File(output_file, "w") as f:
    save_data(f, "grid", False, kx=kx, ky=ky, x = x, y = y)
    save_data(f, "spectrum", False, fkI= fkI, k0I = k0I, sigI = sigI, alpI = alpI, betI = betI)
    save_data(f, "spectrum", False, fkT= fkT, k0T = k0T, sigT = sigT, alpT = alpT, betT = betT)
    save_data(f, "profiles", False, U_y = U_y, omega_ky = omega_ky, omega_ITG=omega_ITG, omega_TEM=omega_TEM)
    f.attrs.update({
        "U0": U0, "S": S, "dx": dx, "dt": dt, "AI":AI, "AT":AT
        })
    
    dset = f.create_dataset(
        "fields/n",
        shape=(0, n_txky_complex64.shape[1], n_txky_complex64.shape[2]),
        maxshape=(None, n_txky_complex64.shape[1], n_txky_complex64.shape[2]),
        chunks=(1, n_txky_complex64.shape[1], n_txky_complex64.shape[2]),
        compression="gzip",
        compression_opts=4,
        dtype=np.complex64
    )

    nt = n_txky_complex64.shape[0]

    for i in range(0, nt, block):
        sub = n_txky_complex64[i:i+block]  # shape (<=block, nx, nky)
        dset.resize(dset.shape[0] + sub.shape[0], axis=0)
        dset[-sub.shape[0]:] = sub
        
f.close()