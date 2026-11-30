# Drowsiness Detection and Alert System

A small Streamlit app that estimates eye closure (EAR) and yawns (MAR) from webcam face landmarks. Continuous eye closure triggers an on-screen warning and a looping browser alarm; a short closure counts as a blink. Counts reset when the app session restarts. No footage is recorded or uploaded by this app (WebRTC transmits camera frames for processing in the running Streamlit server).

## Install and run

Use Python 3.12 (64-bit). From this directory:

```bash
py -3.12 -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL, click **START**, and allow camera access. Click **Test alarm** to enable/check browser sound; if autoplay is blocked, use the audio player's Play button. Adjust EAR and MAR thresholds in the sidebar to suit your camera, lighting, and face. The yellow state indicates closed eyes before the duration threshold or a yawn; red indicates sustained eye closure. Missing face has its own warning and resets the closure timer and alarm. Audio stops when eyes reopen or the face disappears. Blink and yawn counts increment once per closure/opening event.

For Streamlit Community Cloud, deploy this folder as the app repository with `app.py` as the entrypoint and Python 3.12 selected. Keep `packages.txt` in the repository root: it installs the Linux OpenCV library (`libgl1`) required by the hosted environment. Camera access needs HTTPS (provided by Community Cloud) or localhost. Allow camera permissions in your browser and close other apps using the camera. Community Cloud processes WebRTC frames on its server; for local-only processing, run the app locally. Some networks require a TURN server for WebRTC connectivity; this minimal app does not configure one. Browsers may block automatic alarm playback until you interact with the page/audio player.

**Experimental academic project, not a certified driver safety system. Never rely on it to determine fitness to drive.**
