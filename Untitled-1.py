#%%
import numpy as np
import h5py
import matplotlib.pyplot as plt
from src.utils import save_data, initialize_field, field_from_nk, U_y_profile, plot_spectrum, dispersion_rel, animation
from config.definitions import HD5_DIR
import os

def propagate(n_xky0, U_xky, omega, t, ky):
    # ky°U(x, ky) + omega(ky)
    exponent = (np.einsum('j,ij->ij', ky, U_xky) + omega[None, :])  #shape (Nx, Nky)

    # exp{-j (ky°U(x, ky) + omega(ky))}
    phase_exponent = np.einsum('t, nm -> tnm', t, exponent) #shape (t, Nx, Nky)
    phase = np.exp(-1j * phase_exponent)

    n_xky = n_xky0[None, :, :] * phase
    return n_xky

def FlowWaveSim(nx, ny, dx, dt, n_steps, mode, disp_type, init_type = "tilt", ):
    save_every = 1

    # Physics options
    include_phase = "phase" in mode
    include_shear = "shear" in mode

    U0 = 10 # 4.0        # base poloidal velocity m/s
    S  = 0 #-50 #0.5 # 0.5 * 1e-2          # shear rate (for U_y(x) = U0 + S*(x - Lx/2))

    ky_c   = 0.8e3    # m
    omega0 = 12       # s-1
    cs     = 5        # phase velocity magnitude m/s (for linear dispersion relation)

    x = np.linspace(0, nx * dx, nx, endpoint=False)
    y = np.linspace(0, ny * dx, ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing="xy")

    # kx = 2 * np.pi * np.fft.fftfreq(nx, d = dx)   # range: -1/(2dx) ... +1/(2dx) (in m-1)
    # ky = 2 * np.pi * np.fft.fftfreq(ny, d = dx)
    
    dkx = 2*np.pi / (nx * dx)
    dky = 2*np.pi / (ny * dx)
    kx = dkx * np.r_[0:int(nx/2), -int(nx/2):0]
    ky = dky * np.r_[0:int(ny/2), -int(ny/2):0]

    KX, KY = np.meshgrid(kx, ky)

    t = np.linspace(0, dt * n_steps, n_steps)
    n_kx_ky   = initialize_field(init_type, kx.size, ky.size, dx, KX, KY, beta = 45)
    n_xy      = field_from_nk(n_kx_ky)

    n_xky0 = np.fft.fft(n_xy.T, axis=1)   # shape (nx, nky)
    nx_check, nky = n_xky0.shape
    assert nx_check == nx

    omega_ky = dispersion_rel(disp_type, ky)
    U_y      = U_y_profile(x, nx * dx, U0, S, include_shear)
    # U(x, ky)
    U_xky = np.einsum('i,j->ij', U_y, np.ones_like(ky)) #shape (Nx, Nky)
    n_xkyt = propagate(n_xky0, U_xky, omega_ky, t, ky)

    return n_xkyt, U_xky, omega_ky, ky

#%%
nx, ny,nt = 700, 700, 600
dx, dt    = 2e-4, 1e-4
n_xkyt, U_xky, omega_ky, ky = FlowWaveSim(nx, ny, dx, dt, nt, "y_velocity + phase ", 'ITG')
#%%
# ======================================================
#              SAVING
# ======================================================



# with h5py.File(output_file, "w",  libver = "latest") as f:
#     save_data(f, "grid", False, x = x, y = y, kx = kx, ky = ky)
#     save_data(f, "parameters", False, nx = nx, ny = ny, dx = dx)
#     f.attrs.update({
#         "mode": mode, "U0": U0, "S": S, "c": cs, "dt": dt,
#         "init_type": init_type, "direction": direction, 'dispersion': disp_type
#     })

#     # Create the dataset for n_xkyt
#     dset = f.create_dataset("n_xkyt", shape=n_xkyt.shape, dtype=n_xkyt.dtype, chunks=(10, n_xkyt.shape[1], n_xkyt.shape[2]))

#     # Save data in chunks (e.g., 10 time steps at a time)
#     chunk_size = 10
#     Nt = n_xkyt.shape[0]
#     for start in range(0, Nt, chunk_size):
#         end = min(start + chunk_size, Nt)
#         dset[start:end, :, :] = n_xkyt[start:end, :, :]
        
        
#%%

output_file = HD5_DIR.joinpath('final_test/advection_ITG_3.h5')


if not output_file.parent.exists():
    os.makedirs(output_file.parent)
    
with h5py.File(output_file, "w",  libver = "latest") as f:
    # save_data(f, "grid", False, x = x, y = y, kx = kx, ky = ky)
    # save_data(f, "parameters", False, nx = nx, ny = ny, dx = dx)
    # f.attrs.update({
        # "mode": mode, "U0": U0, "S": S, "c": cs, "dt": dt,
        # "init_type": init_type, "direction": direction, 'dispersion': disp_type
    # })
    # save_data(f, "parameters", False, nx = nx, ny = ny, dx = dx)
    # f.attrs.update({
        # "mode": mode, "U0": U0, "S": S, "c": cs, "dt": dt,
        # "init_type": init_type, "direction": direction, 'dispersion': disp_type
    # })
    n_xyt = np.fft.ifft(n_xkyt[:,:,:], axis=1).real.T
    #n_xyt = np.fft.irfft(n_xkyt, axis=1)
    save_data(f, "fields", True, n = n_xyt)   

