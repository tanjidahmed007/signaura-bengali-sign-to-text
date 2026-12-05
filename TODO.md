# SignAura delivery outcomes

## Real camera capture and live inference

- [x] After a user action, request real phone camera access through `navigator.mediaDevices.getUserMedia()` on HTTPS/localhost, show a live `<video>` preview, and never request permission on page load.
- [x] Stop all media tracks when capture stops, when a new stream replaces the old one, and when the component unmounts.
- [x] Extract 21 hand landmarks locally from live frames, run the existing trained 38-class GRU model, and show the numeric Bengali class code, confidence, and live status instead of a fake rotating demo phrase.
- [x] Handle unsupported browsers, insecure origins, permission denial, missing camera, model/WASM load failure, and frames without a detected hand with actionable messages.

## Snapshot and gallery conversion

- [x] Let a user capture a photo from the live camera, preview it, detect landmarks, and convert it through the same trained model.
- [x] Let a user choose an image from the phone gallery with an image file picker and convert it locally without uploading the media.
- [x] Use the official RSBdSL38 static-image TFLite CNN for gallery photos and camera snapshots, returning a Bengali sign/letter group plus English label and confidence.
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
- [x] Add a translation-output bar below the media controls with persistent English/Bangla options and apply it to detected sign/letter groups and sentence tools.
- [x] Integrate the 10,874-image, 38-class, 36-signer RSBdSL38 model (CC BY-NC 4.0); document the 96.736% local test accuracy on 1,103 test images and clearly state that it recognizes static sign/letter groups, not words or sentences.
- [x] Train and integrate a separate 14-class Bangla-English static word CNN from 6,465 still images (CC BY 4.0); exported ONNX validation accuracy 82.06%, with a 98.06%-precision abstention gate at 35.80% validation coverage.
- [x] Make gallery/snapshot word output conservative: only accepted predictions are shown as words; uncertain or unsupported images show “Not sure”.
- [x] Keep the earlier 51-word landmark ensemble as legacy/experimental documentation rather than presenting its 23.37% signer-held-out result as the new image model.
- [x] Benchmark a compact hand-heatmap CNN with multi-frame extraction and class-balanced training; retain it as a documented benchmark because signer-held-out accuracy (11.22%) was below the selected ensemble (23.37%).
