# Dataset expansion research

## Verified candidate datasets

- **BDSL 49: A Comprehensive Dataset of Bengali Sign Language** — Mendeley Data, https://data.mendeley.com/datasets/k5yk4j8z8s/5. The dataset description says 14 Bangladeshi adults contributed images. It has a detection section and a recognition section, each with 14,714 images across 49 classes, for 29,428 images total. Recognition images are cropped signs; detection images include varied backgrounds and lighting. This is the best Bengali still-image expansion candidate.
- **BdSL47** — Mendeley Data, https://data.mendeley.com/datasets/pbb3w3f92y/1, DOI 10.17632/pbb3w3f92y.1. The description reports 47,000 RGB images over 47 Bangla signs (10 digits and 37 letters), with MediaPipe keypoint processing. This is useful for alphabet/digit coverage, not word translation.
- **ASL Alphabet Gestures** — Mendeley Data, https://data.mendeley.com/datasets/48dg9vhmyk/2, DOI 10.17632/48dg9vhmyk.2. The description reports 210,000 images across 28 ASL classes (A-Z, Delete, Space), with multiple angles/backgrounds and 3 contributors. License is CC BY 4.0. This can expand English alphabet/gesture support, but ASL is not English word semantics and must not be presented as Bengali signs.
- **American Sign Language Dataset** — Hugging Face, https://huggingface.co/datasets/akasheroor/American-Sign-Language-Dataset. Dataset card reports 108,618 videos and 2,208 ASL words, MIT license, but it is video, not still-image data, and the repository is about 54.3 GB. It is not suitable for the current image-only pipeline without a deliberate frame-extraction process; do not silently mix it into the image model.

## Important compatibility rule

Bangla Sign Language and American Sign Language are different languages. Their labels cannot be merged into one classifier as if the same hand shape has the same meaning. The safe architecture is separate Bengali and English/ASL modes, or a shared visual backbone with language-specific classification heads and explicit mode selection. English translation should be used only when the English/ASL class label is actually supported.

## Planned next training scope

Use BDSL49 recognition + detection images to expand Bengali static sign coverage, and use the CC BY 4.0 ASL alphabet images as a separate English alphabet mode. Keep the existing 14-word Bangla-English word model as the only word-level translation head until a word-level Bengali still-image dataset with reliable bilingual labels is added. Evaluate signer-held-out or contributor-held-out splits and retain abstention/Not sure behavior.

## Class mapping and model boundary

The original archive uses numeric folders. The documented reorganized BdSL49 dataset provides the mapping used by the training script: Bengali alphabet/sign classes, Bengali digits, and special signs including হসন্ত, space, ং, ঃ, and ঞ. Source: https://www.kaggle.com/datasets/hassan0008jhh/bdsl49-recognition-renamed-with-train-test-and-val. The resulting model is an alphabet/digit/special-sign recognizer. It must not be described as a 49-word translator; word-level Bengali output remains limited to the separately trained 14-class image model until a reliable larger Bengali word-image dataset is available.

The downloaded BDSL49 archive is CC BY 4.0 and contains the 14,714-image cropped recognition set used for training. The full archive also contains a 14,714-image full-frame detection set, which is retained locally but is not mixed into the cropped recognition classifier in this first expansion pass.
