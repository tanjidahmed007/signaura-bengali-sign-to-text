# SignAura translation model sources

## Word-level Bengali-English meanings

The 51-word meaning model uses the open **Word-Level Bangla Sign Language Video Dataset** by Md Shahidul Islam, Mahidul Islam Bhuiyan, and Arnop Singh Durjoy.

- Dataset page: https://figshare.com/articles/dataset/Word-Level_Bangla_Sign_Language_Gestures/26069647
- DOI: https://doi.org/10.6084/m9.figshare.26069647
- License: CC BY 4.0
- Dataset description: 51 unique Bangla sign gestures, 1,020 videos, two signers, ten repetitions per signer/class.
- Label file: `sign_labels.xlsx` from the dataset record.
- Training extraction: 1,015 videos contained a usable MediaPipe hand landmark at the representative frame; 5 were skipped.
- Export: `client/public/models/signaura-bangla-words-v1.json`
- Validation: random held-out accuracy 56.65%; signer-held-out accuracy 22.38%. The UI keeps a confidence guard and shows “try again” below threshold.

The dataset spreadsheet's two word columns have reversed headers in the published file. The exported model was checked against the actual values: class 1 is Bengali `বাজে গল্প বলা` and English `GOSSIP`.

## Alphabet model context

The original static alphabet artifact remains in the project as `signaura-bengali-gru-v1.*`. Its metadata contains 38 numeric classes (`0`–`37`) but no verified Bengali letter-name mapping, so the app continues to show numeric class codes for alphabet mode rather than guessing names.

The KU-BdSL source describes a static single-hand Bengali consonant dataset with 30 gesture classes covering 38 consonants and links to its Mendeley record:

- Article/data description: https://pmc.ncbi.nlm.nih.gov/articles/PMC10700577/
- Dataset record: https://data.mendeley.com/datasets/scpvm2nbkm/4

## Sequence-model limitation

The existing alphabet model has sequence length 1 and is not a word/sentence model. The new browser word model is a compact frame-level classifier whose predictions are averaged over sampled video frames. It supports the 51 labelled words from the open dataset; it does not claim unrestricted continuous sign-language sentence translation.

For broader continuous translation, a separately labelled sequence dataset/model is required. One relevant research source is BdSLW60, which reports 60 Bangla sign words and 9,307 video trials:

- Paper/dataset/code links: https://arxiv.org/abs/2402.08635
- Reference code: https://github.com/hasanssl/BdSLW60_Code
- The source notes that landmark extraction and sequence training are substantially heavier than the compact model used here.
