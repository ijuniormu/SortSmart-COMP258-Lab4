# Member 4 — Frontend test checklist

Mark each item after personally testing it. Save screenshots as evidence; do not claim tests were completed without running them.

- [ ] `npm install` completes in the project folder.
- [ ] `npm run dev` opens the SortSmart website.
- [ ] Page shows Group 5 and the correct team member names.
- [ ] Classify button is disabled before selecting a file.
- [ ] Selecting a JPG/PNG shows an image preview.
- [ ] Selecting an unsupported file shows a clear error.
- [ ] Selecting an image larger than 5 MB shows a clear error.
- [ ] Clicking Classify shows loading and then results (demo mode = fixed sample only).
- [ ] All six class probabilities are displayed.
- [ ] AI guidance is visually separate from the classification.
- [ ] Keyboard Tab navigation and visible focus work.
- [ ] Layout works on narrow/mobile browser width.
- [ ] `npm run build` completes successfully.
- [ ] With real backend connected: real images produce real predictions (coordinate with Member 3).
- [ ] With real backend connected: errors and GenAI failure fallback work (coordinate with Member 5).

## Screenshot evidence to collect

1. Initial upload/empty state
2. Uploaded image preview
3. Classification result and probability bars (label DEMO if demo mode)
4. Separate guidance panel (label DEMO if demo mode)
5. Invalid upload error
6. Terminal showing successful production build

## Short description for your group

I implemented the SortSmart React/Vite frontend, including accessible image upload, preview, prediction display, confidence bars, clear loading/error states, and a separate AI-guidance panel. I will test it with the real backend once Members 3 and 5 provide their endpoints.
