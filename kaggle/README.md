# Training v5 → v6 → v7 on Kaggle

`train_v5_v6_v7_kaggle.ipynb` runs all three stages on Kaggle's free GPU. Kaggle
keeps running it after you close the browser, as long as you start it with
**Save Version → "Save & Run All (Commit)"**.

Kaggle stops each run after 12 hours, so the notebook:

- stops by itself after ~11 hours, with progress saved
- saves progress to a **private Hugging Face repo** (`Hieule1/face-emotion-retrain`)
  about every 30 minutes, at the end of each phase, and when it stops
- downloads that progress at the start of the next run and continues

Keep re-running **Save & Run All** until the log says all of v5, v6 and v7 are finished.
The final weights end up in the Hugging Face repo (`v5/`, `v6/`, `v7/`).

## Setup (once)

1. Kaggle → **Create → New Notebook → File → Import Notebook**, and upload
   `train_v5_v6_v7_kaggle.ipynb`.
2. Phone-verify your Kaggle account (needed for GPU and Internet).
3. In the notebook's right-hand panel: **Accelerator → GPU T4 ×2** and **Internet → On**.
4. **Add-ons → Secrets**: add `HF_TOKEN`, a Hugging Face token with **write** access,
   and tick it for this notebook.
5. **Save Version → Save & Run All (Commit) → Save.**

## Optional: continue from your Colab v5 progress

Do this **before** the first Kaggle run. Otherwise Kaggle starts v5 from epoch 1.
Run it in a Colab notebook (CPU is enough). It needs a Colab secret `HF_TOKEN`
with write access.

```python
from google.colab import drive, userdata
from huggingface_hub import HfApi
drive.mount('/content/drive')
api = HfApi(token=userdata.get('HF_TOKEN'))
api.create_repo('Hieule1/face-emotion-retrain', private=True, exist_ok=True)
api.upload_folder(folder_path='/content/drive/MyDrive/face_emotion_retrain',
                  repo_id='Hieule1/face-emotion-retrain',
                  allow_patterns=['split.json', 'v5/*', 'v6/*', 'v7/*'])
```

The train/val/test split comes from the same sorted file list and seed on both
platforms, so Colab and Kaggle runs use the same test images.
