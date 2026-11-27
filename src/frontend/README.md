# SortSmart — COMP258 Neural Networks — Group 5

**Member 4: Sadaf Darwish — Frontend & Accessibility Engineer**

Team members: Michael Del Rosario, Sadaf Darwish, Akinola Adebayo, Irhagi Junior Muderhwa, Amirreza Naseri Dalfard.

## Quick start (Windows / Visual Studio Code)

1. Extract the ZIP file.
2. In VS Code choose **File → Open Folder** and select the **SortSmart_Group5_Member4** folder that directly contains `package.json`.
3. Open **Terminal → New Terminal**.
4. Run `npm install` (first time only; requires internet to download project dependencies).
5. Run `npm run dev`.
6. Open the local URL displayed in the terminal, usually `http://127.0.0.1:5173/`.
7. Stop the development server with Ctrl+C.

**You do not need to install another application** if VS Code and Node.js/npm are already installed. `npm install` is still needed once to download this React/Vite project's packages. Do not type two commands on the same line.

## Demo mode versus real backend

By default, demo mode is enabled and returns **the same plastic prediction (82%) for every uploaded image**. This is **NOT actual image classification** and should not be presented as real model evidence.

When the backend is ready:

1. Copy `.env.example` to `.env` in the same folder as `package.json`.
2. Set `VITE_DEMO_MODE=false` and `VITE_API_BASE_URL=http://127.0.0.1:8000` (adjust the URL if the backend uses another port).
3. Restart `npm run dev`.
4. Ask Member 3 to allow CORS from `http://127.0.0.1:5173`.

Expected `POST /predict`: multipart/form-data, image field named `file`, returns:

```json
{"class":"plastic","confidence":0.82,"probabilities":{"cardboard":0.03,"glass":0.02,"metal":0.02,"paper":0.04,"plastic":0.82,"trash":0.07}}
```

Expected `POST /explain`: JSON `{"class":"plastic","confidence":0.82}`; returns JSON `{"guidance":"..."}`.

**Coordinate these API contracts with Members 3 and 5; their actual implementation may differ.** Do not place API keys in frontend files.

## Frontend features

- JPG/PNG upload, 5 MB client-side size limit, image preview
- Classify button, busy/loading state, clear errors and empty state
- Six class probabilities and low-confidence warning below 60%
- Separate guidance card and API-failure fallback
- Keyboard accessible input and button, labels, focus indicators, contrast, text-based status
- Group 5 credits and Member 4 attribution

## Verify

Run `npm run build` to check that the production frontend compiles. See `FRONTEND_TEST_CHECKLIST.md` for manual tests. End-to-end functionality cannot be confirmed until the real backend and trained model are integrated.
