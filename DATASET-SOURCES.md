# SignAura model sources and scope

## New primary bilingual word-photo model

The word output path now uses a separately trained 14-class static-image CNN based on the **Real-Time Detection of Bangla Sign Language for Shopkeeper-Customer Communication** dataset. The source provides 6,480 still images covering 14 Bangla words/phrases with English meanings: I, You, Sir, Packet, Biscuit, Eat, One, Two, Three, Four, Five, Weight, Money, and I love you. The dataset page reports varied smartphones, lighting, backgrounds, and real-life conditions, and provides the paired Bangla/English meanings. It is available under CC BY 4.0 at [Mendeley DOI 10.17632/kyb87r9x2w.1](https://data.mendeley.com/datasets/kyb87r9x2w/1).

The local preparation retained 6,465 usable images across the 14 labelled folders. A MobileNetV3-Small transfer-learning CNN was trained with balanced sampling, augmentation without horizontal flips, and a deterministic 80/20 validation split. The exported browser ONNX model measured **82.06% top-1 accuracy** on the 1,299-image validation split. Its calibrated abstention rule reached **98.06% precision on accepted validation predictions at 35.80% coverage**. The website therefore shows a word only when the calibrated rule accepts it; otherwise it shows “Not sure” rather than presenting the top class as fact. This model knows only these 14 word/phrase classes and cannot translate arbitrary Bengali or English words from an unseen sign.

The browser assets are `client/public/models/signaura-bangla-word14-mobilenetv3.onnx`, `client/public/models/signaura-bangla-word14-labels.json`, and the local ONNX Runtime Web WASM asset under `client/public/ort/`. The model was retrained with exact-byte duplicate groups kept within one split, class-balanced sampling, stronger augmentation, label smoothing, and a deterministic StratifiedGroupKFold holdout. The duplicate-safe holdout top-1 is **85.23%**; the calibrated accepted subset reached **98.31% precision at 50.35% coverage**. Class-wise F1 ranged from 0.60 for `three` and 0.68 for `four` to 1.00 for `sir`; these weaker classes are intentionally covered by the Not-sure guard rather than claimed as perfect. The EDA and evaluation artifacts are under `training/reports/` and `training/reports/word14_eda.json`. The 40-word Mendeley image collection at [DOI 10.17632/g322h7dt96.1](https://data.mendeley.com/datasets/g322h7dt96/1) was inspected, but it contains only 375 usable images across 40 classes, so it is not mixed into the primary model until a stronger validation protocol is completed.

## Primary production photo model: RSBdSL38

Photo and snapshot mode now uses the official lightweight FP32 TFLite model from **RSBdSL38: A Robust Static Bangla Sign Language Dataset**.

- Dataset: https://data.mendeley.com/datasets/tgvmb2jsdb
- DOI: https://doi.org/10.17632/tgvmb2jsdb.2
- Official repository: https://github.com/saadbaust/rsbdsl38
- Paper: https://arxiv.org/abs/2608.06252
- License: **CC BY-NC 4.0**. This attribution is required and the dataset/model is not claimed to be commercially licensed.
- Contents: **10,874 still images**, 38 canonical Bangla sign classes, 36 volunteers/signers, and expert-validated labels. The archive is split into 8,685 train, 1,086 validation, and 1,103 test images.
- Browser asset: `client/public/models/signaura-rsbdsl38-fp32.tflite` with the verified output-order map in `client/public/models/signaura-rsbdsl38-labels-v1.json`.
- Input: one RGB still image resized to 224×224 and normalized by dividing pixels by 255. No video frames are used for this model.
- Official paper reports 96.37% in the single run and 95.72% ± 0.54% across multiple seeds. An independent local TFLite evaluation on the provided 1,103-image test split produced **96.736%** after correcting the Keras string-sorted class order.

The 38 output groups map to the Bengali sign alphabet/characters, including grouped forms such as `ই/ঈ`, `উ/ঊ`, `জ/য`, `ব/ভ`, `শ/স/ষ`, and vowel/diacritic signs. The model therefore recognizes a **single static sign/letter group**. It is not a continuous Bengali word, sentence, or unrestricted sign-language translation model. A photo prediction must be interpreted within those 38 classes; it cannot honestly invent a word meaning for an arbitrary image.

## BdSL47 RGB alphabet/digit CNN expansion

A new MobileNetV3-Small CNN was trained from the BdSL47 Zenodo archive at [https://zenodo.org/records/7067906](https://zenodo.org/records/7067906), with the paper at [https://pmc.ncbi.nlm.nih.gov/articles/PMC10700367/](https://pmc.ncbi.nlm.nih.gov/articles/PMC10700367/) and official code at [https://github.com/SMRayeed/BdSL47-Recognition](https://github.com/SMRayeed/BdSL47-Recognition). Only the archive's RGB `Input Images` were used; MediaPipe output images and CSVs were excluded. The local audit found 32,200 valid 640x480 images, zero corrupt files, 47 numeric classes, 4,533 exact duplicate groups, and 9,108 duplicate copies beyond the first.

The new training run used balanced sampling, modest RGB augmentation, label smoothing, and a duplicate-group-safe StratifiedGroupKFold holdout. It trained from the extracted paths without making another dataset copy. On the 6,440-image holdout, raw top-1 accuracy was **94.97%** with macro F1 **95.25%**. The conservative confidence/margin guard achieved **98.05% precision at 92.19% accepted coverage** on that holdout. Class-wise F1 was strongest for many alphabet classes and weaker for some classes, including class 14 (0.77), 26 (0.81), 28 (0.78), and digit class 43 / digit 6 (0.83); these metrics are retained in `/home/ubuntu/signaura-data/bdsl47/bdsl47-rgb-model/evaluation.json`.

The browser assets are `client/public/models/signaura-bdsl47-rgb.onnx`, `client/public/models/signaura-bdsl47-labels.json`, and `client/src/maroon/bdsl47-onnx.js`. The website routes this head after the existing word14, RSBdSL38, and BDSL49 guarded image heads. The verified archive folder mapping is class 37 through 46 to digits 0 through 9, so those outputs receive Bangla and English digit text. The official archive/repository inspected alphabet folders only as `sign 00` through `sign 36` and did not expose a complete Bengali character-name map; therefore the website intentionally displays a transparent numeric alphabet-class label instead of guessing a Bengali character. This model is a static alphabet/digit recognizer, not unrestricted Bengali word or sentence translation.

## Legacy 51-word experiment

The repository retains the earlier landmark-based 51-word experiment for compatibility and comparison, but it is not the primary static-image CNN. It used the open **Word-Level Bangla Sign Language Video Dataset** by Md Shahidul Islam, Mahidul Islam Bhuiyan, and Arnop Singh Durjoy:

- Dataset: https://figshare.com/articles/dataset/Word-Level_Bangla_Sign_Language_Gestures/26069647
- DOI: https://doi.org/10.6084/m9.figshare.26069647
- License: CC BY 4.0
- 1,020 videos, two signers, 51 gestures. Only 1,015 representative frames had usable landmarks.
- Legacy export: `client/public/models/signaura-bangla-image-ensemble-v2.json`.
- Random held-out accuracy: 68.97%; signer-held-out accuracy: 23.37%. These results are not used to advertise the new RSBdSL38 model.

A separate 2-channel hand-heatmap CNN benchmark on sampled legacy frames reached 63.57% random holdout and 11.22% signer-held-out accuracy, so it was not shipped as production.

## Alphabet/sequence limitation

The older `signaura-bengali-gru-v1.*` artifacts remain available for the live landmark practice path and expose numeric classes because their supplied metadata did not provide a verified letter map. Live camera inference is retained as a legacy/experimental landmark path. Photo and snapshot inference use the static-image CNN above.

For broader continuous translation, a separately labelled static word-image or sequence dataset/model is required. Video-frame training is intentionally not part of the new image pipeline.
