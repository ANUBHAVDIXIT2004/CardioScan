# CardioScan

    frontend/   index.html, style.css, app.js, images/
    backend/    app.py (server), model.py + preprocess.py (copied from the notebook)
    model/      ecg_model.pt   <- put your .pt file HERE

## Run

1. Copy your trained file to `cvd-app/model/ecg_model.pt` (exact name).
2. Python 3.10 or newer. In the `cvd-app` folder, double-click `run.bat` (Windows)
   or run `sh run.sh` (Mac/Linux). Or by hand:

       pip install -r backend/requirements.txt
       uvicorn app:app --app-dir backend

3. Open http://localhost:8000

The first start downloads the base ResNet50 and ViT weights (internet needed once).
Look for "Model loaded" in the terminal.

## Problems

- "Model file ... is missing": the .pt is not at model/ecg_model.pt.
- Error mentioning missing/unexpected keys or "weights_only": the .pt was not saved with
  `torch.save(model.state_dict(), ...)`. Re-save it that way from Colab.
- Opening frontend/index.html directly only shows a demo result. Use http://localhost:8000.
