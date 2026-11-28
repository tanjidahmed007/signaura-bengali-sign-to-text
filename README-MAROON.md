# SignAura — Maroon Reels Edition

Static website (no build step). Reels-style vertical swipe, 3D hand, maroon neon design.

## Run
Camera needs HTTPS or localhost, so do NOT double-click index.html. In this folder run:
    python3 -m http.server 8000
then open http://localhost:8000  (phone: use the deployed https link, e.g. GitHub Pages / Netlify).
Hand-landmark runtime and fonts load from the internet (jsdelivr, Google), so the first load needs a connection.

## Features
- Live camera with landmark overlay, real-time class code + confidence + top-3, smoothing
- Snapshot, gallery photo, gallery video (12 frames sampled, probabilities averaged). Nothing is uploaded.
- Tap-to-open tools: sentence builder, speak (Bengali voice), copy, history (saved on device), practice mode, confidence guard slider
- EN / বাং toggle, progress bar, dots, keyboard arrows

## Model
Copy `signaura-bengali-gru-v1.bin` + `.json` into `models/` (see models/README.txt).
The label map is numeric 0-37, so the site shows class codes, not guessed Bengali letters.

## Retrain for higher accuracy
`training/train_signaura.py` (Kaggle/Colab): outlier removal -> stratified 70/10/20 split -> balance train set only -> GRU -> exports files for `models/`.
90%+ is a target, not guaranteed. Only the printed TEST accuracy (20% held out) is the real number.
Note: the dataset is static alphabet images; word/sentence signing (BdSLW60, IsharaKhobor) needs video sequences, which is a different model.

## original-react-source/
Your original React files, kept for reference.
