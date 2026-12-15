# BloodCell AI – Intelligent Blood Cell Detection System

*Development of a Blood Cell Detection and Analysis System Using Digital Image Processing.*

BloodCell AI is an educational biomedical image-processing web app built with **Python, OpenCV, NumPy, Streamlit, Matplotlib and Pillow**. Upload a microscopic blood smear image and the app runs a real OpenCV pipeline to detect and count visible cell-like objects.

> **Disclaimer:** This application is developed for educational and research demonstration purposes only. Detected object counts are approximate and are not clinically validated. This system must not be used for medical diagnosis or treatment decisions. Detected *image objects* are not medically classified blood cells.

## Features
- Upload JPG / JPEG / PNG, preview, see dimensions, remove or replace the image
- Clear error messages for wrong file types, empty or corrupted files
- Pipeline: RGB→Grayscale → Gaussian blur → Otsu threshold → Morphological opening → Contours → Area filter → Green bounding boxes
- Dashboard: original, grayscale, noise-reduced, binary and final detection images; estimated count; dimensions; status
- Sidebar settings: min/max area, blur kernel, morphology kernel and iterations, box thickness, polarity auto-correction, reset button
- Download the detection image and a 5-panel pipeline figure (PNG)
- Responsive layout, navy / white / cyan medical theme

## Project structure
```
bloodcell-ai/
├── app.py              # Streamlit interface
├── processing.py       # OpenCV image-processing functions (no UI code)
├── make_sample.py      # creates a synthetic demo image
├── sample/sample_smear.png
├── requirements.txt
├── .streamlit/config.toml
└── README.md
```

## Run locally
```bash
git clone https://github.com/<your-username>/bloodcell-ai.git
cd bloodcell-ai
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501.

## Deploy: GitHub
1. Create a new **public** repository named `bloodcell-ai` on https://github.com/new (do not add a README – this project has one).
2. In the project folder:
```bash
git init
git add .
git commit -m "BloodCell AI: initial commit"
git branch -M main
git remote add origin https://github.com/<your-username>/bloodcell-ai.git
git push -u origin main
```

## Deploy: public website (Streamlit Community Cloud, free)
1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Repository: `<your-username>/bloodcell-ai` · Branch: `main` · Main file path: `app.py`.
4. (Optional) choose a custom subdomain, e.g. `bloodcell-ai`.
5. Click **Deploy**. After a few minutes you get a public link like `https://bloodcell-ai.streamlit.app`, which works on mobile browsers.

`opencv-python-headless` is used in `requirements.txt` because the cloud server has no display; do not replace it with `opencv-python`.

## Sample demonstration workflow
1. Open the app → **Home** → click **Get Started**.
2. On **Analyze**, upload `sample/sample_smear.png` (or any real smear image).
3. Note the original preview and dimensions, then click **Process image**.
4. Review the five stages. With default settings the sample image gives **45** detected objects (45 cells were drawn).
5. In the sidebar set **Minimum object area** to 2000 and watch the count drop (24 on the sample), showing the area filter at work.
6. Click **Reset settings**, then **Download detection image**.
7. Open **Methodology** and **About** to explain the workflow and objectives in your presentation.

## Known limitations (be upfront in your report)
- Otsu thresholding is global; uneven staining or illumination reduces accuracy.
- Touching or overlapping cells merge into one object, causing undercounting.
- Debris, stain precipitate or white blood cells can be counted as objects; no cell-type classification is performed.
- Images larger than 1600 px on the long side are downscaled for processing, so area thresholds apply to the processed size.

## Future scope
RBC / WBC classification, platelet identification, machine-learning classifiers, watershed-based separation of overlapping cells, advanced microscopic analysis.
