import os

import numpy as np
import matplotlib.pyplot as plt

from simulator import N_c, simulate_scene
from processing import range_axis, velocity_axis, range_resolution, velocity_resolution, range_doppler_map, to_db
from cfar import ca_cfar, find_peaks

# Scene and evaluation settings
targets = [(1000, 20), (1500, -30), (500, 0)]  # True targets as (range in m, velocity in m/s)
demo_snr_db = -20  # SNR per sample for the range-Doppler plot
snr_range_db = np.arange(-45, -19, 1)  # SNR per sample values for the detection rate curve
n_trials = 100  # Monte Carlo trials per SNR value
tolerance_bins = 2  # A detection matches a target if it is within this many bins in range and in velocity
figure_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")



# Functions
def target_bins(targets):
    """Convert true targets to (velocity_bin, range_bin) positions in the range-Doppler map."""
    return np.array([(v / velocity_resolution + N_c // 2, R / range_resolution) for R, v in targets])


def match_detections(peaks, targets, tolerance_bins=tolerance_bins):
    """Match detected peaks to true targets. Returns a list of hit flags per target and the number of false alarms."""
    true_bins = target_bins(targets)
    hits = [False] * len(targets)
    matched = np.zeros(len(peaks), dtype=bool)

    for i, (true_d, true_r) in enumerate(true_bins):
        if len(peaks) == 0:
            break
        delta_d = np.abs(peaks[:, 0] - true_d)
        delta_d = np.minimum(delta_d, N_c - delta_d)  # Velocity axis wraps around
        delta_r = np.abs(peaks[:, 1] - true_r)
        close = (delta_d <= tolerance_bins) & (delta_r <= tolerance_bins)
        if np.any(close):
            hits[i] = True
            matched |= close

    false_alarms = int(np.sum(~matched))

    return hits, false_alarms


def detect(received_signal):
    """Full chain: range-Doppler map, CA-CFAR and peak grouping."""
    power = range_doppler_map(received_signal, window=True)
    detections = ca_cfar(power)
    peaks = find_peaks(detections, power)

    return power, peaks


def plot_detections(power, peaks, targets, snr_db, filename):
    """Plot the range-Doppler map with true targets and CFAR detections."""
    plt.figure(figsize=(9, 5))
    extent = [range_axis[0], range_axis[-1], velocity_axis[0], velocity_axis[-1]]
    plt.imshow(to_db(power), aspect="auto", origin="lower", extent=extent, cmap="viridis")
    plt.colorbar(label="Power (dB)")

    plt.scatter([R for R, v in targets], [v for R, v in targets], s=150, facecolors="none", edgecolors="white", linewidths=1.5, label="True target")
    plt.scatter(range_axis[peaks[:, 1]], velocity_axis[peaks[:, 0]], marker="x", color="red", s=50, label="CFAR detection")

    plt.xlabel("Range (m)")
    plt.ylabel("Velocity (m/s)")
    plt.title(f"Range-Doppler map, SNR per sample = {snr_db} dB")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(figure_dir, filename), dpi=120)


def detection_rate_vs_snr(targets, snr_range_db, n_trials, rng):
    """Monte Carlo detection rate and false alarms per frame for each SNR value."""
    detection_rate = []
    false_alarms_per_frame = []

    for snr_db in snr_range_db:
        n_hits = 0
        n_false_alarms = 0
        for _ in range(n_trials):
            _, peaks = detect(simulate_scene(targets, snr_db, rng))
            hits, false_alarms = match_detections(peaks, targets)
            n_hits += sum(hits)
            n_false_alarms += false_alarms
        detection_rate.append(n_hits / (n_trials * len(targets)))
        false_alarms_per_frame.append(n_false_alarms / n_trials)

    return np.array(detection_rate), np.array(false_alarms_per_frame)


def plot_detection_rate(snr_range_db, detection_rate, filename):
    """Plot the detection rate against SNR per sample."""
    plt.figure(figsize=(7, 4))
    plt.plot(snr_range_db, detection_rate, marker="o")
    plt.xlabel("SNR per sample (dB)")
    plt.ylabel("Detection rate")
    plt.title(f"CA-CFAR detection rate, {len(targets)} targets, {n_trials} trials per point")
    plt.ylim(-0.02, 1.02)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(figure_dir, filename), dpi=120)



# Tests
def test_match_detections():
    """A peak on a target is a hit, a peak far away is a false alarm."""
    true_bins = target_bins(targets)
    peaks = np.array([np.round(true_bins[0]).astype(int), [5, 5]])

    hits, false_alarms = match_detections(peaks, targets)

    assert hits == [True, False, False], "Hits are incorrect."
    assert false_alarms == 1, "False alarm count is incorrect."


def test_detects_strong_targets():
    """All targets are found at high SNR."""
    rng = np.random.default_rng(seed=0)
    _, peaks = detect(simulate_scene(targets, -20, rng))
    hits, _ = match_detections(peaks, targets)

    assert all(hits), "Not all strong targets were detected."



if __name__ == "__main__":
    test_match_detections()
    test_detects_strong_targets()

    os.makedirs(figure_dir, exist_ok=True)
    rng = np.random.default_rng(seed=42)

    # Step 5: one frame, detections compared with the true targets
    power, peaks = detect(simulate_scene(targets, demo_snr_db, rng))
    hits, false_alarms = match_detections(peaks, targets)
    plot_detections(power, peaks, targets, demo_snr_db, "range_doppler_detections.png")
    print(f"SNR per sample {demo_snr_db} dB: hits per target {hits}, false alarms {false_alarms}")
    for velocity_bin, range_bin in peaks:
        print(f"  detection at {range_axis[range_bin]:7.1f} m, {velocity_axis[velocity_bin]:6.1f} m/s")

    # Step 6: detection rate against SNR
    detection_rate, false_alarms_per_frame = detection_rate_vs_snr(targets, snr_range_db, n_trials, rng)
    plot_detection_rate(snr_range_db, detection_rate, "detection_rate_vs_snr.png")
    print("SNR (dB)  detection rate  false alarms per frame")
    for snr_db, rate, fa in zip(snr_range_db, detection_rate, false_alarms_per_frame):
        print(f"{snr_db:8d}  {rate:14.2f}  {fa:22.2f}")

    plt.show()
