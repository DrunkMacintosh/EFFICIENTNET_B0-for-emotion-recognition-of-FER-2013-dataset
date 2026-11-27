# Retraining v5 → v6 → v7 on Google Colab

The v5–v7 weights (`face_emotion.pth`) were git-ignored and never pushed, so they
have to be rebuilt by re-running the training chain. Each version continues from
the previous one's weights.

Run the three notebooks in order. Each trains one stage and saves to the same
Google Drive folder (`MyDrive/face_emotion_retrain`):

| Notebook | Stage | Starts from | Original test acc |
|---|---|---|---|
| `1_train_v5.ipynb` | v5 | VGGFace2 pretrained backbone | 86.68% |
| `2_train_v6.ipynb` | v6 | v5 weights | 87.25% |
| `3_train_v7.ipynb` | v7 | v6 weights | 88.12% |

`train_face_emotion.py` is the training script; each notebook embeds a copy of it.

## How to run

1. Open `1_train_v5.ipynb` in Colab (*File → Open notebook → GitHub*, or upload it).
2. *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*.
3. If Colab cuts off, reopen the same notebook and *Run all* again. Step 5 shows the
   saved progress, and training continues from the last finished epoch.
4. When it reports the stage finished, move on to the next notebook.

## Differences from the original scripts

The hyperparameters are unchanged from `v5_.../`, `v6_.../` and `v7_.../INCEPTION_RESNET_V1.py`.
These things changed so the chain can run safely on a machine that may disconnect:

- **Resumable.** A full checkpoint is written to Drive after every epoch. After a
  disconnect, run the notebook again and it continues from the last finished epoch.
- **Explicit chain.** v6 loads `v5/face_emotion_v5.pth` and v7 loads `v6/face_emotion_v6.pth`.
  If that file is missing, the script stops with an error. The original scripts
  silently started from an untrained head instead.
- **No overwriting.** Each stage saves its own `face_emotion_<stage>.pth`.
- **Reproducible split.** File paths are sorted and seeds are fixed. The
  train/val/test split is saved to `split.json` and reused by every stage, so
  v5, v6 and v7 are always tested on the same images.

Results will be close to, but not exactly, the original 86.68% / 87.25% / 88.12%.
The original runs had no fixed seeds, and their exact split can't be recreated.

The `face_emotion_<stage>.pth` files have the same format as the original
`face_emotion.pth` (a `FaceEmotionNet` EMA state dict).
