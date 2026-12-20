# Lip-reading PoC

A proof-of-concept page that opens the camera, watches English lip
movements, and writes the recognized text into a text box. Recognition uses
**video only**. The microphone is never requested, and audio is never sent to
the model.

The static UI is hosted on **GitHub Pages**. Recognition still runs in the
original Python pipeline on your machine: the page posts frames to a local
server at `http://127.0.0.1:8765`.

Live page: [https://7audio.github.io/lipread/](https://7audio.github.io/lipread/)

> **First-time setup:** open [Settings → Pages](https://github.com/7audio/lipread/settings/pages), set **Source** to **GitHub Actions**, then re-run the failed *Deploy GitHub Pages* workflow (or push any commit to `main`). This agent could not enable Pages via the API.


The recognition engine lives in `vsr/` and does not depend on the web page, so
the same pipeline can later be called from a Linux desktop application.

## Quick start

### 1. Run the local recognition server

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_assets.py
python server.py
```

The server listens on `http://127.0.0.1:8765`. Keep this terminal open.

You need Linux, Python 3.12+, a webcam for live use, and the system libraries
MediaPipe expects (`libegl1`, `libgl1`, `libglib2.0-0`).

### 2. Open the GitHub Pages UI

Open [https://7audio.github.io/lipread/](https://7audio.github.io/lipread/).

1. Confirm the **Local recognition server** field is `http://127.0.0.1:8765`
   (or change it and click **Use server**).
2. Allow the camera when the browser asks.
3. If Chrome asks for **local network / private network** access for this site,
   allow it so the HTTPS page can talk to your local server.
4. Wait until the status chips say the camera is live and the model is loaded.
5. Press **Start utterance**, silently mouth a short English sentence, then
   press **Stop and read lips**.
6. The recognized text appears in the text box.

**Run sample clip** sends a public talking-face video through the same local
pipeline (no live person needed).

### Optional: open the UI from the local server

While `python server.py` is running you can also use
`http://127.0.0.1:8765/`. That serves the same `web/` files without GitHub
Pages.

## How recognition works

The page records camera frames at 25 fps while an utterance is in progress.
Start/stop is used because this model is trained on complete utterances, not
on a continuous stream. Those frames are posted to the local server. Nothing
is sent to a third-party speech API.

On the server, `vsr.LipReader` does four steps:

1. **Face detection.** MediaPipe BlazeFace finds the face and four stable
   points: right eye, left eye, nose tip, and mouth centre.
2. **Mouth crop.** Missed detections are interpolated, landmarks are smoothed,
   and each frame is aligned to the Auto-AVSR mean face. A 96×96 mouth patch
   is cut and centre-cropped to 88×88 grayscale.
3. **Visual speech model.** An int8 ONNX export of Auto-AVSR
   `LRS3_V_WER19.1` reads the crop sequence. Input shape is
   `[1, 1, T, 88, 88]`. The network is visual-only: it never sees audio.
4. **CTC decode.** Greedy decoding turns the frame-level scores into English
   SentencePiece tokens. The model emits uppercase text.

## Model weights and licenses

| Item | Choice |
| --- | --- |
| Model | Auto-AVSR visual-only, LRS3, checkpoint `LRS3_V_WER19.1` |
| Runtime form | `eschmechel/auto-avsr-lrs3-vsr-int8-onnx` (`lipread_ctc.int8.onnx`) |
| Face detector | MediaPipe BlazeFace short-range, with full-range fallback |

**Weights are not committed to this public repository.**
`scripts/download_assets.py` fetches them onto your machine at runtime.

- Auto-AVSR **code** is Apache-2.0.
- The **pretrained weights** inherit the LRS3 training terms and are for
  **research and non-commercial use only**. The quantized ONNX copy carries
  the same restriction (`license_name: lrs3-research-non-commercial` on the
  Hugging Face model card).
- MediaPipe Face Detector assets come from Google’s public MediaPipe model
  storage and are loaded by the MediaPipe runtime. MediaPipe code is
  Apache-2.0.

Do not ship this checkpoint in a commercial product without a differently
licensed model.

## Pages ↔ local server

The GitHub Pages origin is `https://7audio.github.io`. The local FastAPI
server enables CORS for that origin and answers Chrome’s
`Access-Control-Request-Private-Network` preflights.

Browsers treat `http://127.0.0.1` / `http://localhost` as potentially
trustworthy, so an HTTPS page may call the local HTTP server. Chrome may
still show a **local network access** permission prompt; the page explains
what to do if the server looks unreachable.

## Project layout

```
vsr/                     reusable lip-reading pipeline (Python)
server.py                local JSON API + optional static file host
web/                     static camera page (deployed to GitHub Pages)
scripts/download_assets.py
samples/                 silent public test clip
models/                  downloaded weights (not committed)
.github/workflows/       GitHub Pages deploy on pushes to main
```

## Tests

```bash
source .venv/bin/activate
python -m pytest tests -q
```

`tests/test_decode.py` checks CTC decoding.
`tests/test_sample_recognition.py` runs the real model on the silent sample
clip (after assets are downloaded).

## Privacy

The browser asks only for video. Frames go to `127.0.0.1` on your computer,
where this app crops the mouth and runs the model. No cloud speech service is
used.
