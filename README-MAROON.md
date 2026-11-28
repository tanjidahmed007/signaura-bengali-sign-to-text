# SignAura — Maroon Reels Edition

Static website (no build step). Reels-style vertical swipe, 3D hand, maroon neon design.

## Run
Camera needs HTTPS or localhost, so do NOT double-click index.html. In this folder run:
    python3 -m http.server 8000
then open http://localhost:8000  (phone: use the deployed https link, e.g. GitHub Pages / Netlify).
Hand-landmark runtime and fonts load from the internet (jsdelivr, Google), so the first load needs a connection.

## Features
- Live camera with landmark overlay, real-time class code + confidence + top-3, smoothing
- Snapshot and gallery photo word conversion. Nothing is uploaded; video input is currently disabled while image translation is prioritized.
- Tap-to-open tools: sentence builder, speak (Bengali voice), copy, history (saved on device), practice mode, confidence guard slider
- EN / বাং toggle, progress bar, dots, keyboard arrows

## Models
The original alphabet model (`signaura-bengali-gru-v1.bin` + `.json`) remains available and intentionally exposes numeric class codes because its supplied artifact has no verified letter map.

The site also includes `signaura-bangla-words-v1.json`, a compact browser model trained from 1,015 usable videos in the CC BY 4.0 [Word-Level Bangla Sign Language Video Dataset](https://figshare.com/articles/dataset/Word-Level_Bangla_Sign_Language_Gestures/26069647). It contains 51 labelled word meanings in Bengali and English. Gallery photo mode immediately shows the best word match in the selected language and marks low confidence so the user can provide a clearer image; live camera mode keeps the confidence guard.

Dataset attribution: Md Shahidul Islam, Mahidul Islam Bhuiyan, and Arnop Singh Durjoy, Figshare DOI `10.6084/m9.figshare.26069647`.

## Retrain for higher accuracy
`training/train_signaura.py` (Kaggle/Colab): outlier removal -> stratified 70/10/20 split -> balance train set only -> GRU -> exports files for `models/`.
90%+ is a target, not guaranteed. Only the printed TEST accuracy (20% held out) is the real number.
Note: the dataset is static alphabet images; word/sentence signing (BdSLW60, IsharaKhobor) needs video sequences, which is a different model.

## original-react-source/
Your original React files, kept for reference.
