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

The site uses `signaura-bangla-image-ensemble-v2.json`, a browser image pipeline trained from 1,015 usable labelled samples in the CC BY 4.0 [Word-Level Bangla Sign Language Video Dataset](https://figshare.com/articles/dataset/Word-Level_Bangla_Sign_Language_Gestures/26069647). It blends a class-balanced Logistic Regression model with a 75-tree ExtraTrees model over 63 normalized hand-landmark features. A compact 2-channel hand-heatmap CNN was also benchmarked: random holdout 63.57%, signer-held-out 11.22%, so it was not selected for production. The selected ensemble reached random holdout 68.97% and signer-held-out 23.37%; the UI keeps confidence metadata and image-mode best-match warnings rather than claiming unrestricted translation. Image/camera detection checks up to two hands and selects the largest detected hand, improving full-body and two-hand gallery photos without changing the one-hand training label space.

Dataset attribution: Md Shahidul Islam, Mahidul Islam Bhuiyan, and Arnop Singh Durjoy, Figshare DOI `10.6084/m9.figshare.26069647`.

## Retrain for higher accuracy
`training/train_signaura.py` (Kaggle/Colab): outlier removal -> stratified 70/10/20 split -> balance train set only -> GRU -> exports files for `models/`.
90%+ is a target, not guaranteed. Only the printed TEST accuracy (20% held out) is the real number.
Note: the dataset is static alphabet images; word/sentence signing (BdSLW60, IsharaKhobor) needs video sequences, which is a different model.

## original-react-source/
Your original React files, kept for reference.
