# SignAura — Maroon Reels Edition

Static website (no build step). Reels-style vertical swipe, 3D hand, maroon neon design.

## Run
Camera needs HTTPS or localhost, so do NOT double-click index.html. In this folder run:
    python3 -m http.server 8000
then open http://localhost:8000  (phone: use the deployed https link, e.g. GitHub Pages / Netlify).
Hand-landmark runtime and fonts load from the internet (jsdelivr, Google), so the first load needs a connection.

## Features
- Live camera with landmark overlay, real-time class code + confidence + top-3, smoothing
- Snapshot and gallery photo word/sign conversion. Nothing is uploaded; video input is currently disabled while image translation is prioritized.
- Tap-to-open tools: sentence builder, speak (Bengali voice), copy, history (saved on device), practice mode, confidence guard slider
- EN / বাং toggle, progress bar, dots, keyboard arrows

## Models
The original alphabet model (`signaura-bengali-gru-v1.bin` + `.json`) remains available and intentionally exposes numeric class codes because its supplied artifact has no verified letter map.

Photo and snapshot mode uses the official RSBdSL38 FP32 TFLite image CNN: 10,874 still images, 38 canonical Bangla sign classes, 36 signers/volunteers, and expert-validated labels. The local evaluation is 96.736% on the 1,103-image test split; the paper reports 96.37% single-run and 95.72% ± 0.54% multi-seed. The source is [Mendeley RSBdSL38](https://data.mendeley.com/datasets/tgvmb2jsdb), DOI `10.17632/tgvmb2jsdb.2`, under CC BY-NC 4.0. This is static sign/letter-group recognition, not continuous word or sentence translation. Video frames are not used in this new photo model.

For the requested Bangla-English word output, gallery and snapshot mode first uses a separately trained 14-class MobileNetV3-Small ONNX CNN. It was trained from 6,465 still images in the CC BY 4.0 [14-word Mendeley dataset](https://data.mendeley.com/datasets/kyb87r9x2w/1). The exported browser model measured 82.06% accuracy on 1,299 validation images; its safety gate accepted 35.80% of validation images at 98.06% accepted precision. Images below the confidence/margin gate show “Not sure” instead of a forced word. The 14 supported labels are I, You, Sir, Packet, Biscuit, Eat, One, Two, Three, Four, Five, Weight, Money, and I love you, each with a Bengali label. It is not a general-purpose translator for arbitrary words.

Dataset attribution: RSBdSL38 authors and contributors, Mendeley DOI `10.17632/tgvmb2jsdb.2`, CC BY-NC 4.0. The earlier 51-word Figshare artifact remains documented as a legacy experiment only.

## Retrain for higher accuracy
The shipped RSBdSL38 asset is the official static-image TFLite model; the browser resizes each uploaded image to 224×224 and runs inference locally. Any future retraining must preserve signer-aware evaluation and the CC BY-NC 4.0 attribution. Accuracy is reported only for the documented 38-class test split, not as a claim of arbitrary real-world sentence translation.

## original-react-source/
Your original React files, kept for reference.
