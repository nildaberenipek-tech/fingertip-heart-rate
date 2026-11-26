"""Step 4: web demo. Upload a fingertip video and see the heart rate."""
import tempfile
import streamlit as st
from heart_rate import estimate_heart_rate, read_red_signal

st.title("Fingertip Heart Rate")
st.write(
    "Cover the phone's main camera with your fingertip, turn the flashlight on, "
    "record 25 seconds without moving, then upload the video. "
    "This is a student project, not a medical device."
)

uploaded = st.file_uploader("Upload a video", type=["mp4", "mov"])

if uploaded is not None:
    # Save the upload to a temporary file so OpenCV can read it
    suffix = "." + uploaded.name.split(".")[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        path = tmp.name

    with st.spinner("Analyzing..."):
        result = estimate_heart_rate(path)
        red, fps = read_red_signal(path)

    st.metric("Heart rate (FFT)", f"{result['bpm_fft']:.0f} bpm")
    st.caption(f"Peak counting: {result['bpm_peaks']:.0f} bpm · "
               f"analyzed {result['duration_s']:.1f} s")
    st.line_chart(red, x_label="Frame", y_label="Mean red value")