#%%
import numpy as np
import h5py
import matplotlib.pyplot as plt
import os
from matplotlib.animation import FuncAnimation, PillowWriter
from config.definitions import HD5_DIR, GIF_DIR
from utils import save_data

# grid setting
Nx, Ny, Nt = 1024, 1024, 600
dx, dt     = 2e-4, 1e-4

# physics setting 
lmin, lmax = 0.1 *1e-2, 0.3 *1e-2
beta_deg   = 45
U0         = 10 * np.ones_like(Nx) # 4.0 
S          = 0  #-50
ky_c       = 0.8e3
omega0     = 12   
cs         = 5    

# grid construction 
x = np.linspace(0, Nx * dx, Nx, endpoint=False)
y = np.linspace(0, Ny * dx, Ny, endpoint=False)
X, Y = np.meshgrid(x, y, indexing="xy")
dkx = 2*np.pi / (Nx * dx)
dky = 2*np.pi / (Ny * dx)
kx = dkx * np.r_[0:int(Nx/2), -int(Nx/2):0]
ky = dky * np.r_[0:int(Ny/2 + 1)]
KX, KY = np.meshgrid(kx, ky, indexing="ij")

# initialize spectrum
beta = np.pi / 2 - beta_deg * np.pi / 180.0
Ak = lmin * lmax / (8.0 * np.pi)
nk = Ak * np.exp(
    - (KX * np.cos(beta) - KY * np.sin(beta)) ** 2 * lmin ** 2
    - (KX * np.sin(beta) + KY * np.cos(beta)) ** 2 * lmax ** 2
    + 1j * 2 * np.pi * np.random.random(KX.shape) - np.pi
)

#hermitian symmetrize the ky=0 component
nk[-1:-int(Nx/2):-1,0]=nk[1:int(Nx/2),0].conj()

# real density fluctuation + normalization
n = np.fft.irfft2(nk, norm='forward')
n /= np.sqrt(np.mean(np.abs(n)**2))
plt.pcolormesh(x, y, n.T, cmap = 'seismic')
plt.colorbar()

# Fourier transform only in y
n_xky0 = np.fft.rfft(n, axis = 1)

# time vector 
t = np.linspace(0, dt * Nt, Nt)

# velocity profiles
U_y      = U0 + S * (x)
omega_ky = omega0 * ky / (1 + (ky / ky_c)**2)

# main simulation
U_xky  = np.einsum('i,j->ij', U_y, ky)
n_txky = np.einsum('ij,ijl->lij',n_xky0,np.exp(-1j*np.multiply.outer(omega_ky +  U_xky,t)))

#%%
block = 10
output_file = HD5_DIR.joinpath('final_test/advection_ITG.h5')

# Convert data to complex64 before saving
n_txky_complex64 = n_txky.astype(np.complex64)  # assuming n_xkyt shape (nt, nx, nky)


print(f'Saving map into {output_file}')
with h5py.File(output_file, "w") as f:
    save_data(f, "grid", False, kx=kx, ky=ky)
    save_data(f, "spectrum", False, lmin = lmin, lmax = lmax, beta = beta_deg)
    save_data(f, "profiles", False, U_y = U_y, omega_ky = omega_ky)
    f.attrs.update({
        "U0": U0, "S": S, "dx": dx, "dt": dt,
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
        
    

#%%
with h5py.File(output_file, "w") as f:

#%%
# if __name__ == '__main__':
#     x = np.linspace(0, Nx * dx, Nx, endpoint=False)
#     y = np.linspace(0, Ny * dx, Ny, endpoint=False)
    
#     #Animation
#     output_file = HD5_DIR.joinpath('final_test/advection_ITG.h5')
#     n = np.fft.irfft(n_txky, axis = 2)
#     Nt = n.shape[0]
#     #n_xy0 = np.fft.ifft(n_xkyt[0,:,:], axis=1).real.T
#     n0 = n[0,::]
#     fig, ax = plt.subplots(figsize=(6,5))
#     vmax = np.max(np.abs(n0))
#     img = ax.pcolormesh(x*1e2, y*1e2, n0.T, shading="auto", cmap="seismic", vmin=-vmax, vmax=vmax)
#     plt.colorbar(img, ax=ax, label="n(x,y,t)")
#     ax.set_title(f"2D Field Evolution")
#     ax.set_xlabel("x [cm]")
#     ax.set_ylabel("y [cm]")

#     text_t = ax.text(0.02, 0.95, "", transform=ax.transAxes,
#                     color="black", fontsize=10, va="top", ha="left",
#                     bbox=dict(facecolor="white", alpha=0.6, edgecolor="none"))

#     def update(frame):
#         #n = np.fft.ifft(n_xkyt[frame,:,:], axis=1).real.T   # inverse FFT over k_y -> y
#         nt = n[frame,::].T

#         img.set_array(nt.ravel())
#         text_t.set_text(f"Frame {frame+1}/{Nt}")
#         return img, text_t

#     anim = FuncAnimation(fig, update, frames=Nt, interval=40, blit=False)   
#     out_gif = GIF_DIR.joinpath(str(output_file.parent.name) + '/').joinpath(output_file.name).with_suffix('.gif')
#     writer = PillowWriter(fps=15)
#     anim.save(out_gif, writer=writer)
#     print(f"GIF saved to {out_gif}\n")     


# %%
