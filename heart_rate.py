"""Heart-rate estimation from a fingertip video (shared functions).

estimate_heart_rate(path) returns a dict with the heart rate from two
methods: peak counting and FFT.
"""
import cv2
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

TRIM_SECONDS = 2
LOW_HZ, HIGH_HZ = 0.7, 3.5   # 42-210 beats per minute


def read_red_signal(path):
    """Return (mean red value per frame, frames per second)."""
    video = cv2.VideoCapture(path)
    fps = video.get(cv2.CAP_PROP_FPS)
    red = []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        red.append(frame[:, :, 2].mean())
    return np.array(red), fps


def estimate_heart_rate(path):
    """Estimate heart rate (bpm) from one video with two methods."""
    red, fps = read_red_signal(path)
    trim = int(TRIM_SECONDS * fps)
    signal = red[trim:-trim]

    b, a = butter(3, [LOW_HZ, HIGH_HZ], btype="bandpass", fs=fps)
    clean = filtfilt(b, a, signal - signal.mean())

    peaks, _ = find_peaks(clean, distance=0.33 * fps, prominence=0.5 * clean.std())
    duration = len(clean) / fps
    bpm_peaks = len(peaks) / duration * 60

    power = np.abs(np.fft.rfft(clean, n=8192)) ** 2
    freqs = np.fft.rfftfreq(8192, d=1 / fps)
    band = (freqs >= LOW_HZ) & (freqs <= HIGH_HZ)
    bpm_fft = freqs[band][np.argmax(power[band])] * 60

    return {"bpm_peaks": bpm_peaks, "bpm_fft": bpm_fft, "duration_s": duration}