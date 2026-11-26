"""Step 2: estimate heart rate (beats per minute) from a fingertip video.

Pipeline: average red value per frame -> trim edges -> band-pass filter
-> heart rate by (A) peak counting and (B) FFT dominant frequency.
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks

VIDEO_PATH = "finger.mp4"
TRIM_SECONDS = 2          # drop the first/last seconds (finger placement/removal)
LOW_HZ, HIGH_HZ = 0.7, 3.5  # 42-210 beats per minute

# 1) Read the video: mean red value of each frame
video = cv2.VideoCapture(VIDEO_PATH)
fps = video.get(cv2.CAP_PROP_FPS)
red = []
while True:
    ok, frame = video.read()
    if not ok:
        break
    red.append(frame[:, :, 2].mean())   # OpenCV stores colors as B, G, R
red = np.array(red)

# 2) Trim the start and end
trim = int(TRIM_SECONDS * fps)
signal = red[trim:-trim]

# 3) Band-pass filter: keep only heart-rate frequencies
b, a = butter(3, [LOW_HZ, HIGH_HZ], btype="bandpass", fs=fps)
clean = filtfilt(b, a, signal - signal.mean())

# 4) Method A: count peaks (at least 0.33 s between beats = max 180 bpm)
peaks, _ = find_peaks(clean, distance=0.33 * fps, prominence=0.5 * clean.std())
duration = len(clean) / fps
bpm_peaks = len(peaks) / duration * 60

# 5) Method B: FFT, the strongest rhythm in the heart-rate band
power = np.abs(np.fft.rfft(clean, n=8192)) ** 2
freqs = np.fft.rfftfreq(8192, d=1 / fps)
band = (freqs >= LOW_HZ) & (freqs <= HIGH_HZ)
bpm_fft = freqs[band][np.argmax(power[band])] * 60

print(f"Analyzed duration: {duration:.1f} s")
print(f"Beats found:       {len(peaks)}")
print(f"Heart rate (peaks): {bpm_peaks:.1f} bpm")
print(f"Heart rate (FFT):   {bpm_fft:.1f} bpm")

# 6) Plot
time = np.arange(len(clean)) / fps
plt.plot(time, clean, color="red")
plt.plot(time[peaks], clean[peaks], "kx")
plt.xlabel("Time (s)")
plt.title(f"Heart rate: {bpm_fft:.0f} bpm")
plt.show()