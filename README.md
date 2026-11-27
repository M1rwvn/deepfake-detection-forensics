# Deepfake Detection (frame-level, PyTorch)

Scripts that turn videos into frames, train an image classifier to tell real faces from manipulated ones, and run the trained model on a new video or photo.

This repository holds only the scripts. It does not include a dataset, trained weights or recorded results.

## Dataset and credit

The dataset link saved in `matrial.txt` points to the **FaceForensics++** download page:
https://github.com/ondyari/FaceForensics/tree/master/dataset

FaceForensics++ is by Andreas Rössler, Davide Cozzolino, Luisa Verdoliva, Christian Riess, Justus Thies and Matthias Nießner (paper: https://arxiv.org/abs/1901.08971). Access to the data is by request through their form, so no video or frame from it is stored here. The dataset and its terms belong to its authors; this repository contains no FaceForensics++ code. An earlier version of this README was a copy of their project README. It has been replaced with this one.

## What each script does

| Script | What it does |
|---|---|
| `extract_frames.py` | Reads every video in a folder (mp4, avi, mov, mkv) and saves up to 296 evenly spaced frames per video as JPEG. Run it once on the real videos and once on the fake ones. |
| `train_model.py` | Trains a custom 4-block CNN (`SimpleCNN`) on frames in `real/` and `fake/` folders. 224x224 input, Adam at 0.001, batch 64, 30 epochs, 80/20 train/validation split. Needs a CUDA GPU. Saves the weights with the best validation accuracy. |
| `training.py` | Fine-tunes a pretrained ResNet-18 (2 output classes) on an ImageFolder dataset. 10 epochs, batch 32, 80/20 split. Saves the best weights by validation accuracy. |
| `test_video.py` | Runs the `SimpleCNN` weights on a video: samples every 5th frame (changeable), prints real/fake probability per frame, then the share of frames predicted fake. Over 50 percent fake prints "FAKE VIDEO". `--save_csv` writes per-frame results. |
| `video.py` | Runs a ResNet-18 model over a video frame by frame. Expects weights at `best_deepfake_detector.pth` and a file `test_video.mp4`. |
| `ph-testing.py` | Predicts real or fake for a single image with the ResNet-18 weights. |

## Run it

```bash
pip install -r requirements.txt   # torch, torchvision, tqdm, numpy, Pillow
```

`extract_frames.py` also needs `opencv-python`, which is not in `requirements.txt` yet.

1. Get the videos from the dataset authors and sort them into `real` and `fake` folders.
2. Edit the paths at the bottom of `extract_frames.py` and run it for each class.
3. Edit `DATA_DIR` and `MODEL_PATH` in `train_model.py` (or `training.py`) and run it.
4. Test a video: `python test_video.py --video path/to/video.mp4 --save_csv`

## Measured results

None are recorded in this repository. The training scripts print train loss and validation accuracy for every epoch, but those numbers were not saved here. Treat the models as an unevaluated prototype until results are added.

## Known limits

- Paths in the scripts are hard-coded Windows paths (`E:\...`) and must be edited.
- Predictions are per frame. The video verdict is a simple majority vote over sampled frames.
- `ph-testing.py` uses the label order Fake, Real, the opposite of `video.py`. Check the order against your training folders before trusting a result.
- The validation split is random over frames, so frames from one video can land in both train and validation. That inflates validation accuracy.

## License

MIT, see `LICENSE`. FaceForensics++ is licensed separately by its authors.
