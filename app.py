import base64
from pathlib import Path

import av
import streamlit as st
import streamlit.components.v1 as components
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from detector import Detector

st.set_page_config(page_title="Drowsiness Detection and Alert System", page_icon="👁️", layout="wide")
st.title("👁️ Drowsiness Detection and Alert System")
st.caption("Live, on-device webcam monitoring for eye closure and yawning. No video is saved.")

with st.sidebar:
    st.header("Detection settings")
    ear_threshold = st.slider("EAR threshold", 0.12, 0.40, 0.22, 0.01,
                              help="Eyes below this ratio are considered closed; adjust for your face and camera.")
    closure_seconds = st.slider("Eye closure duration (seconds)", 0.5, 5.0, 2.0, 0.1)
    mar_threshold = st.slider("MAR threshold", 0.25, 0.90, 0.50, 0.01,
                              help="A mouth above this ratio is considered yawning.")
    audio_enabled = st.checkbox("Enable audio alerts", True)
    show_landmarks = st.checkbox("Show facial landmarks", True)
    st.info("Click Test alarm once to allow sound. Your browser may require an additional click on its media controls.")

if "detector" not in st.session_state:
    st.session_state.detector = Detector()
detector = st.session_state.detector
detector.set_settings((ear_threshold, closure_seconds, mar_threshold, show_landmarks))

alarm = base64.b64encode((Path(__file__).parent / "assets" / "alarm.wav").read_bytes()).decode()


def play_alarm(loop=False):
    # The audio lives in the browser, not in the video-processing thread.
    components.html(
        f'<audio controls autoplay {"loop" if loop else ""} '
        f'src="data:audio/wav;base64,{alarm}"></audio>', height=55
    )


def video_callback(frame):
    image = frame.to_ndarray(format="bgr24")
    image = detector.process(image, *detector.get_settings())
    return av.VideoFrame.from_ndarray(image, format="bgr24")


@st.fragment(run_every=1.0)
def monitoring():
    # Refresh the camera component together with its status during WebRTC negotiation.
    video_column, dashboard_column = st.columns([3, 2], gap="large")
    with video_column:
        st.subheader("Live webcam")
        try:
            context = webrtc_streamer(
                key="drowsiness-camera",
                mode=WebRtcMode.SENDRECV,
                video_frame_callback=video_callback,
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
            )
        except Exception as exc:
            st.error(f"Webcam unavailable: {exc}. Check camera permissions and HTTPS/localhost access.")
            context = None
        st.caption("Allow camera access when prompted. If video does not start, check browser permissions and close other camera apps.")

    with dashboard_column:
        st.subheader("Monitoring dashboard")
        test_alarm = st.button("🔊 Test alarm", disabled=not audio_enabled)
        active = context is not None and context.state.playing
        snapshot = detector.get_snapshot() if active else None
        if snapshot is None:
            st.info("Waiting for webcam — press START and grant camera access.")
        elif snapshot.status == "No face detected":
            st.warning("No face detected — move into view of the camera.")
        elif snapshot.drowsy:
            st.error("🔴 Drowsiness Detected — open your eyes and take a break.")
        elif snapshot.status.startswith("Warning"):
            st.warning("🟡 Warning — Eyes Closing or Yawning")
        elif snapshot.ear is not None:
            st.success("🟢 Alert — Eyes Open")
        else:
            st.info("Looking for a face…")
        left, right = st.columns(2)
        with left:
            st.metric("Eye Aspect Ratio (EAR)", f"{snapshot.ear:.3f}" if snapshot and snapshot.ear is not None else "—")
            st.metric("Blink count", snapshot.blinks if snapshot else 0)
            st.metric("Drowsiness alerts", snapshot.alerts if snapshot else 0)
        with right:
            st.metric("Mouth Aspect Ratio (MAR)", f"{snapshot.mar:.3f}" if snapshot and snapshot.mar is not None else "—")
            st.metric("Yawn count", snapshot.yawns if snapshot else 0)
            st.metric("Status", snapshot.status if snapshot else "Waiting for webcam")
        if audio_enabled and snapshot and snapshot.drowsy:
            play_alarm(loop=True)

        if test_alarm:
            st.caption("If your browser blocks autoplay, press play on the audio control below.")
            play_alarm()


monitoring()

st.divider()
st.caption("Experimental academic project only — not a certified driver safety system. Never rely on it to decide whether it is safe to drive.")
