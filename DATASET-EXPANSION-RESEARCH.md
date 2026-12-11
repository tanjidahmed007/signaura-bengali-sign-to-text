

## BdSL47 download and local audit (2026-12-06)

- Zenodo record: https://zenodo.org/records/7067906
- Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC10700367/
- Official code repository: https://github.com/SMRayeed/BdSL47-Recognition
- The Zenodo record shows an open CC0-1.0 dataset record. The paper confirms 47 signs: 37 alphabet signs and 10 digits, 10 users, 640x480 RGB input images. It also states that alphabet signs are numbered 00 through 36 and digits are relabelled 37 through 46 in the merged dataset.
- The 2.7 GB RAR5 archive was downloaded to `/home/ubuntu/signaura-data/bdsl47/BdSL47.rar` and fully extracted with `unrar` to `/home/ubuntu/signaura-data/bdsl47/raw-unrar`.
- Input-only audit: 32,200 valid `Input Images` files; 0 corrupt images; every input image is 640x480; 4,533 exact SHA-256 duplicate groups; 9,108 duplicate copies beyond the first.
- The extracted archive also contains MediaPipe output images and CSVs. Those output artifacts are excluded from RGB input training to avoid duplicate leakage.
- Manifest: `/home/ubuntu/signaura-data/bdsl47/manifest.csv`; audit JSON: `/home/ubuntu/signaura-data/bdsl47/bdsl47_audit.json`.
- The official repository inspected uses numeric labels and does not provide a complete machine-readable Bengali label-name array. Do not invent Bengali names for numeric classes; use a verified mapping or show numeric/sign-group output.

Training rule: use duplicate-aware grouped splits and keep the stronger existing model if a new model does not improve held-out metrics. BdSL and ASL/English Sign Language labels must not be merged as one language.
