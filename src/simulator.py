import numpy as np
import matplotlib.pyplot as plt

# Constants
light_speed = 299792458  # Speed of light in meters per second
f_c = 10.0e9  # Carrier frequency in Hz
B = 50.0e6  # Bandwidth in Hz
T_c = 100.0e-6  # Chirp duration in seconds
N_s = 512 # Number of samples per chirp
N_c = 128 # Number of chirps

wavelength = light_speed / f_c  # Wavelength in meters
S = B / T_c  # Chirp slope in Hz/s
f_s = N_s / T_c  # Sampling frequency in Hz
n  = np.arange(0, N_s)  # Sample indices
m = np.arange(0, N_c)  # Chirp indices
t_fast = n / f_s  # Fast time vector
t_slow = m * T_c  # Slow time vector



# Functions
def simulate_target(R, v):
    """Simulate the received signal from a target at range R and velocity v."""
    # Beat frequency
    f_b  = 2 * S * R / light_speed

    # Doppler frequency
    f_d = 2 * v / wavelength

    phase_grid = t_fast[np.newaxis, : ] * f_b + t_slow[:, np.newaxis] * f_d

    return np.exp(1j * 2 * np.pi * phase_grid)




def simulate_scene(targets, snr_db, rng):
    """Simulate the received signal from multiple targets with noise."""

    received_signal = (rng.standard_normal((N_c, N_s)) + 1j * rng.standard_normal((N_c, N_s))) / np.sqrt(2)
    A = 10 ** (snr_db / 20)
    
    for R, v in targets:
        received_signal += A * simulate_target(R, v)

    return received_signal



# Tests
def test_simulate_target():
    """Test the simulate_target function."""
    R = 1000  # Target range in meters
    v = 20  # Target velocity in m/s

    received_signal = simulate_target(R, v)
    f_d = 2 * v / wavelength

    assert received_signal.shape == (N_c, N_s), "Received signal shape is incorrect."
    assert np.allclose(np.abs(received_signal), 1), "Received signal magnitude is not 1."
    assert np.isclose(np.angle(received_signal[1, 0] / received_signal[0, 0]), 2*np.pi*f_d*T_c), "Phase of the first sample is not zero."


def test_simulate_scene():
    """Test the simulate_scene function."""
    targets = [(1000, 20), (1500, -30), (500, 0)]  # List of targets with (range, velocity)
    snr_db = 10  # Signal-to-noise ratio in dB
    rng = np.random.default_rng(seed=42)  # Random number generator

    noise_only = simulate_scene([], snr_db, rng)
    noise_power = np.mean(np.abs(noise_only)**2)
    assert abs(noise_power - 1) < 0.05, "Noise power is not 1."

    received_signal = simulate_scene(targets, snr_db, rng)

    assert received_signal.shape == (N_c, N_s), "Received signal shape is incorrect."
    assert np.all(np.isfinite(received_signal)), "Received signal contains non-finite values."



if __name__ == "__main__":
    test_simulate_target()
    test_simulate_scene()

