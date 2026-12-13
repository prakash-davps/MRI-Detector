BRAIN MRI CHECKER - PROJECT FILES
For education and demo only. Not a medical diagnosis.

FILES
index.html                      The one-click website. Upload this to Netlify.
brain_mri_app_standalone.html   Same app with a manual model picker. Open it in Chrome on a phone.
train_model_v2.py               Training script. Paste it into Google Colab (T4 GPU) and run.
brain_mri_flowchart.png         Flow chart for the school project.
brain_mri.onnx                  NOT INCLUDED. Colab creates it when training finishes.

STEP 1 - Make the model (once)
1. Open colab.research.google.com, tap New notebook.
2. Runtime > Change runtime type > T4 GPU > Save.
3. Paste all text from train_model_v2.py into the code box and tap the play button.
4. Wait 15 to 20 minutes. brain_mri.onnx downloads at the end.

STEP 2 - Publish the site (once)
1. Put index.html and brain_mri.onnx in one folder. The model file must be named exactly brain_mri.onnx.
2. Zip the two files together (zip the files, not a folder).
3. Upload the zip at app.netlify.com/drop, then tap Make public.

STEP 3 - Use it on any phone or tablet
1. Open your Netlify link in Chrome (Safari on iPhone).
2. Wait for "Model ready".
3. Tap "Choose MRI image and analyze".

NO INTERNET LINK? Open brain_mri_app_standalone.html in Chrome, choose brain_mri.onnx in box 1 and an MRI image in box 2.
The app needs internet each time to load its analysis engine.
