# SignAura delivery outcomes

## Real camera capture and live inference

- [x] After a user action, request real phone camera access through `navigator.mediaDevices.getUserMedia()` on HTTPS/localhost, show a live `<video>` preview, and never request permission on page load.
- [x] Stop all media tracks when capture stops, when a new stream replaces the old one, and when the component unmounts.
- [x] Extract 21 hand landmarks locally from live frames, run the existing trained 38-class GRU model, and show the numeric Bengali class code, confidence, and live status instead of a fake rotating demo phrase.
- [x] Handle unsupported browsers, insecure origins, permission denial, missing camera, model/WASM load failure, and frames without a detected hand with actionable messages.

## Snapshot and gallery conversion

- [x] Let a user capture a photo from the live camera, preview it, detect landmarks, and convert it through the same trained model.
- [x] Let a user choose an image from the phone gallery with an image file picker and convert it through the same local landmark + GRU pipeline.
- [x] Let a user choose an image from the phone gallery and immediately show the best Bengali or English word match without uploading the media; low confidence is visibly marked for a clearer retry.
- [x] Disable gallery video input while image translation is prioritized, and keep MediaPipe image-mode detection sequential with live camera inference.
- [x] Show processing, no-hand, prediction, confidence, and clear/reset states; keep all selected images local to the device.

## Polished interface and night mode

- [x] Keep the existing desktop research dashboard while making the capture surface the focal area, with responsive mobile controls and accessible labels.
- [x] Add a visually attractive night-mode toggle with `aria-pressed` state and persisted theme preference; provide a readable alternate theme without breaking the dark default.
- [x] Add a cohesive 3D visual layer across the dashboard with animated depth, aurora colour fields, holographic hand-stage rings, glass-like surfaces, richer cyan/violet accents, and reduced-motion fallbacks.

## Model transparency and delivery

- [x] Preserve the original `.pkl`, expose the browser-readable weight asset, and clearly state that the supplied artifact has numeric class labels rather than an alphabet/word mapping.
- [x] Pass TypeScript checks, normal static build, GitHub Actions static build, preview inspection, model-asset smoke checks, and remote MediaPipe endpoint checks before committing/pushing the intended change to `origin/main`.

## Maroon Reels edition integration

- [x] Integrate the uploaded `SignAura-Maroon.zip` visual system as the final frontend, including responsive Reels-style sections, maroon/neon styling, interactive 3D hand canvas, camera capture, snapshot, image conversion, sentence tools, night mode, practice flow, and model-transparency messaging while retaining the trained browser model assets.
- [x] Bundle the Maroon stylesheet through Vite, remove unused duplicate public modules, and verify the static output and model assets under `dist/public`.
- [x] Add a translation-output bar below the media controls with persistent English/Bangla options, apply the selected format to detected codes and sentence tools, and connect it to the verified 51-word meaning model.
- [x] Add a locally-run 51-word Bengali-English image model trained from the CC BY 4.0 open word-video dataset; apply the selected Logistic + 75-tree ExtraTrees ensemble to snapshots and gallery photos, while retaining the original numeric alphabet model. Photo mode always shows the best match and labels low confidence.
- [x] Benchmark a compact hand-heatmap CNN with multi-frame extraction and class-balanced training; retain it as a documented benchmark because signer-held-out accuracy (11.22%) was below the selected ensemble (23.37%).
