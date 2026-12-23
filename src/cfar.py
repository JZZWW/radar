import numpy as np

# Default CA-CFAR settings (velocity bins, range bins)
guard_cells = (2, 2)  # Cells on each side of the cell under test that are left out of the noise estimate
training_cells = (4, 8)  # Cells on each side, outside the guard cells, used for the noise estimate
pfa = 1e-6  # Design probability of false alarm per cell



# Functions
def box_sum(power, half_size):
    """Sum of every (2*half_size+1) box around each cell, with wrap-around at the edges, using an integral image."""
    h_d, h_r = half_size
    padded = np.pad(power, ((h_d + 1, h_d), (h_r + 1, h_r)), mode="wrap")
    padded[0, :] = 0  # First row and column of the integral image must be zero
    padded[:, 0] = 0
    integral = padded.cumsum(axis=0).cumsum(axis=1)

    n_d, n_r = power.shape
    bottom, top = slice(2 * h_d + 1, 2 * h_d + 1 + n_d), slice(0, n_d)
    right, left = slice(2 * h_r + 1, 2 * h_r + 1 + n_r), slice(0, n_r)

    return integral[bottom, right] - integral[top, right] - integral[bottom, left] + integral[top, left]


def ca_cfar(power, guard_cells=guard_cells, training_cells=training_cells, pfa=pfa):
    """2D cell-averaging CFAR. Returns a boolean map of cells above the adaptive threshold."""
    g_d, g_r = guard_cells
    t_d, t_r = training_cells
    outer = (g_d + t_d, g_r + t_r)

    # Training cells = outer box minus guard box (which also holds the cell under test)
    n_train = (2 * outer[0] + 1) * (2 * outer[1] + 1) - (2 * g_d + 1) * (2 * g_r + 1)
    training_sum = box_sum(power, outer) - box_sum(power, guard_cells)
    noise_estimate = training_sum / n_train

    # Threshold factor for exponentially distributed noise power
    alpha = n_train * (pfa ** (-1 / n_train) - 1)

    return power > alpha * noise_estimate


def find_peaks(detections, power):
    """Keep only detections that are the strongest cell among their 8 neighbours, so each target gives one peak."""
    is_peak = detections.copy()
    for shift_d in (-1, 0, 1):
        for shift_r in (-1, 0, 1):
            if shift_d == 0 and shift_r == 0:
                continue
            is_peak &= power >= np.roll(power, (shift_d, shift_r), axis=(0, 1))

    return np.argwhere(is_peak)  # Array of (velocity_bin, range_bin)



# Tests
def test_box_sum():
    """Compare the integral image with a plain loop on a small map."""
    rng = np.random.default_rng(seed=0)
    power = rng.random((7, 9))
    half_size = (1, 2)

    expected = np.zeros_like(power)
    for i in range(power.shape[0]):
        for j in range(power.shape[1]):
            rows = np.arange(i - half_size[0], i + half_size[0] + 1) % power.shape[0]
            cols = np.arange(j - half_size[1], j + half_size[1] + 1) % power.shape[1]
            expected[i, j] = power[np.ix_(rows, cols)].sum()

    assert np.allclose(box_sum(power, half_size), expected), "Integral image box sum does not match the loop."


def test_ca_cfar_finds_target():
    """A single strong cell in exponential noise is detected."""
    rng = np.random.default_rng(seed=0)
    power = rng.exponential(1.0, size=(128, 512))
    power[40, 100] = 1000

    detections = ca_cfar(power)

    assert detections[40, 100], "Strong target was not detected."


def test_ca_cfar_false_alarm_rate():
    """In white exponential noise the false alarm rate is close to the design value."""
    rng = np.random.default_rng(seed=0)
    design_pfa = 1e-3
    false_alarms = 0
    n_trials = 20
    for _ in range(n_trials):
        power = rng.exponential(1.0, size=(128, 512))
        false_alarms += np.sum(ca_cfar(power, pfa=design_pfa))

    measured_pfa = false_alarms / (n_trials * 128 * 512)

    assert 0.5 * design_pfa < measured_pfa < 2 * design_pfa, "False alarm rate is far from the design value."


def test_find_peaks():
    """Neighbouring detections of one target collapse to one peak."""
    power = np.ones((10, 10))
    power[4:7, 4:7] = 5
    power[5, 5] = 10
    detections = power > 2

    peaks = find_peaks(detections, power)

    assert len(peaks) == 1 and tuple(peaks[0]) == (5, 5), "Peak grouping is incorrect."



if __name__ == "__main__":
    test_box_sum()
    test_ca_cfar_finds_target()
    test_ca_cfar_false_alarm_rate()
    test_find_peaks()
