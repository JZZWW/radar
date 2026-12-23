import numpy as np

from simulator import light_speed, wavelength, S, f_s, N_s, N_c, T_c, simulate_target, simulate_scene

# Axes of the range-Doppler map
range_axis = np.arange(N_s) * f_s / N_s * light_speed / (2 * S)  # Range of each range bin in meters
velocity_axis = np.fft.fftshift(np.fft.fftfreq(N_c, d=T_c)) * wavelength / 2  # Velocity of each Doppler bin in m/s
range_resolution = range_axis[1] - range_axis[0]  # Range bin size in meters
velocity_resolution = velocity_axis[1] - velocity_axis[0]  # Doppler bin size in m/s



# Functions
def range_doppler_map(received_signal, window=True):
    """Compute the range-Doppler power map with a 2D FFT. Rows are velocity bins, columns are range bins."""
    if window:
        received_signal = received_signal * np.hanning(N_c)[:, np.newaxis] * np.hanning(N_s)[np.newaxis, :]

    # FFT over fast time (range) and slow time (Doppler)
    spectrum = np.fft.fft2(received_signal)

    # Move zero velocity to the middle row
    spectrum = np.fft.fftshift(spectrum, axes=0)

    return np.abs(spectrum)**2


def to_db(power):
    """Convert power to decibels."""
    return 10 * np.log10(power + 1e-12)



# Tests
def test_range_doppler_map():
    """Test that a single target peaks at its own range and velocity bin."""
    R = 30 * range_resolution  # Target exactly on range bin 30
    v = 10 * velocity_resolution  # Target exactly on Doppler bin 10

    power = range_doppler_map(simulate_target(R, v), window=False)
    velocity_bin, range_bin = np.unravel_index(np.argmax(power), power.shape)

    assert power.shape == (N_c, N_s), "Range-Doppler map shape is incorrect."
    assert np.isclose(range_axis[range_bin], R), "Peak is not at the target range."
    assert np.isclose(velocity_axis[velocity_bin], v), "Peak is not at the target velocity."


def test_window_lowers_sidelobes():
    """Test that the window lowers the leakage far away from an off-bin target."""
    R = 30.5 * range_resolution  # Target between two range bins
    v = 0

    power_rect = range_doppler_map(simulate_target(R, v), window=False)
    power_hann = range_doppler_map(simulate_target(R, v), window=True)

    zero_velocity_row = N_c // 2
    far_bin = 130  # 100 bins away from the target
    leakage_rect = power_rect[zero_velocity_row, far_bin] / power_rect.max()
    leakage_hann = power_hann[zero_velocity_row, far_bin] / power_hann.max()

    assert leakage_hann < leakage_rect, "Window does not lower the sidelobes."


def test_noise_level():
    """Test that the mean noise power in the map matches the window energy."""
    rng = np.random.default_rng(seed=1)
    power = range_doppler_map(simulate_scene([], 0, rng), window=True)
    window_energy = np.sum(np.hanning(N_c)**2) * np.sum(np.hanning(N_s)**2)

    assert abs(np.mean(power) / window_energy - 1) < 0.05, "Noise level in the map is incorrect."



if __name__ == "__main__":
    test_range_doppler_map()
    test_window_lowers_sidelobes()
    test_noise_level()
