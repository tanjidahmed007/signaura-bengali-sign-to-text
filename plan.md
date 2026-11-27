# SignAura camera inference upgrade

## Implementation approach

SignAura stays a static Vite + React site. The camera and gallery flows use the browser's `getUserMedia()` and file input APIs. MediaPipe Tasks Vision Hand Landmarker extracts 21 hand landmarks locally in the browser. The existing Keras artifact is preserved as the source of truth and exported into a compact browser-readable Float32 binary; a small TypeScript runtime ports its exact two-layer `GRU(reset_after=true)` + softmax forward pass for the stored `sequence_length: 1` and 63-value landmark input. No frames or images are uploaded.

The UI will support: explicit camera permission, live video preview, stop/cleanup, snapshot capture, phone gallery upload, image preview, landmark detection, local prediction, confidence, error/unsupported-origin states, and a night-mode toggle persisted in localStorage. Because the supplied model's label map contains numeric strings `0`–`37` only, results are presented as Bengali numeric class codes (`শ্রেণি XX`) rather than guessed Bengali letters or words.

## Project structure

- `client/src/App.tsx`: dashboard shell, controls, camera lifecycle, gallery/capture state, and presentation.
- `client/src/model.ts`: browser loader and deterministic GRU/softmax inference over the exported artifact.
- `client/src/vision.ts`: MediaPipe Hand Landmarker setup, landmark normalization, and image/video helpers.
- `client/src/styles.css`: responsive dashboard styling, live preview overlays, state feedback, and light/night themes.
- `client/public/models/`: original `.pkl` plus browser inference binary/metadata.
- `client/public/manus-routes.json`: static route declaration.

## Design

Candidate styles (tail probabilities):
- Editorial cyber-botanical lab — 0.07
- Quiet glass observatory — 0.06
- Neon arcade dashboard — 0.04

Chosen: **Editorial cyber-botanical lab**. The interface keeps the existing luminous research-poster direction but makes the live camera the focal instrument: dark forest surfaces, mint signal lines, amber capture accents, and restrained depth. Principles: local-first transparency, legible evidence, calm motion, and mobile-first controls. Color uses mint for verified/local states, amber for capture and caution, and a softened dawn theme for users who prefer light mode. The layout uses an asymmetric instrument panel rather than a generic centered grid. Signature elements are the scanline, landmark constellation, and compact telemetry labels. Motion is slow and purposeful; reduced-motion users receive static states. Typography pairs Space Grotesk with IBM Plex Mono and Noto Sans Bengali. Brand essence: a trustworthy Bengali sign interpretation workbench for camera-first assistive experiments; clear, local, measured.

Brand voice: direct and honest — “Hold one hand inside the frame.” / “This model returns a numeric class code; confirm the meaning before sharing.” The wordmark retains the existing SA signal mark.

## Material constraints

MediaPipe's WASM runtime and Hand Landmarker task are loaded by the browser from public CDNs; the page remains static and camera access requires a secure origin (HTTPS or localhost). If a browser blocks WASM/model loading, the UI reports the error instead of showing a fake prediction. The original `.pkl` remains downloadable for reproducibility.
