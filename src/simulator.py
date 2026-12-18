import numpy as np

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


def test_simulate_target():
    """Test the simlulate_target function."""
    R = 1000  # Target range in meters
    v = 20  # Target velocity in m/s

    received_signal = simulate_target(R, v)
    f_d = 2 * v / wavelength

    assert received_signal.shape == (N_c, N_s), "Received signal shape is incorrect."
    assert np.allclose(np.abs(received_signal), 1), "Received signal magnitude is 1."
    assert np.isclose(np.angle(received_signal[1, 0] / received_signal[0, 0]), 2*np.pi*f_d*T_c), "Phase of the first sample is not zero."

if __name__ == "__main__":
    test_simulate_target()
