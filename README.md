# Sign language recognition with a BiLSTM: a 250-sign study and a 6-sign learning app

Deep Learning course project · Amith Kandhi Manjunatha Reddy, Swetha Suravajjula

Both parts use the same idea: **MediaPipe** turns every video frame into hand (and body) landmarks, and a
**Bidirectional LSTM with attention, written from scratch in PyTorch**, classifies the 30-frame sequence.

- **Part 1 · The study (notebooks 01–04).** The Kaggle *Google – Isolated Sign Language Recognition* dataset:
  ~94k clips of **250 ASL signs** by 21 people. Preprocessing, the BiLSTM, 4 comparison architectures and
  4 ablations, all tested on **3 signers the models never saw**.
- **Part 2 · The application (notebooks 05–08).** Six signs from the [LearnSign](https://github.com/amithkm9/LearnSign-next)
  app, **one, two, three, A, B, C**: we record our own dataset, train the same BiLSTM on it, compare models on it,
  and use it in a webcam app that teaches and quizzes the signs.

```mermaid
flowchart LR
    cam["📷 Video / webcam<br/>a few seconds"] --> mp["MediaPipe Holistic<br/>51 points per frame"]
    mp --> prep["Normalize<br/>resample to 30 frames"]
    prep --> model["BiLSTM + attention"]
    model --> k["Part 1: 250 Kaggle signs<br/>unseen signers"]
    model --> app["Part 2: 6 LearnSign signs<br/>✅ correct · 🤔 unsure · ❌ looked like …"]
```

## Quick start

Needs Python ≥ 3.12, [uv](https://docs.astral.sh/uv/) and a webcam. Our recordings and both trained models are in the
repository, so nothing has to be trained or downloaded by hand.

```bash
git clone <this repository> && cd <its folder>
uv sync                 # installs everything (uv.lock)
uv run pytest           # 31 tests, a few seconds
uv run jupyter lab      # then open notebooks/
```

| I want to … | open | needs |
|---|---|---|
| try the Learn + Quiz app with our trained model | `08_quiz_app`, Run All (step by step below) | a webcam (the MediaPipe model is already in `models/`) |
| retrain the BiLSTM on our recordings | `06_train_bilstm` (~10 s), then `08` | nothing else |
| compare the 5 models on our recordings | `07_compare_models` (~1 min) | nothing else |
| add my own recordings | `05_collect_data` with a new `SIGNER` number, then `06`, then `08` | a webcam |
| see the Kaggle study's results | `04_kaggle_experiments`, Run All | nothing else: it uses the finished runs in `runs/kaggle/` |
| run the whole Kaggle study | `01` → `02` → `03` → `04` | a Kaggle account and ~95 GB of disk space (see Setup) |

The model in the repository was trained on one person's hands. It works best for that person; for other people,
record a few of them with notebook 05 and retrain with notebook 06.

## Run the app, step by step

1. **Install uv** (once): `brew install uv`, or `curl -LsSf https://astral.sh/uv/install.sh | sh`.
2. **Get the project and its packages:**
   ```bash
   git clone https://github.com/amithkm9/Deep_Learning_Project.git
   cd Deep_Learning_Project
   uv sync                 # creates .venv with Python ≥ 3.12 and every package
   uv run pytest           # optional: 31 tests should pass
   ```
3. **Open the notebook:** `uv run jupyter lab`, then `notebooks/08_quiz_app.ipynb` → *Run → Run All Cells*.
   In VS Code instead: open the notebook and pick the kernel `.venv/bin/python` (top right).
4. **The app opens in a new browser tab** at `http://127.0.0.1:7860` (if nothing opens, click the link the notebook
   prints). Allow camera access when the browser asks.
5. **Learn tab:** choose a sign (one, two, three, A, B, C). The video shows how to sign it next to your webcam.
   Press record, hold the sign up: it records 3 seconds and stops by itself. A **green** banner means correct,
   **red** means wrong (it says which sign it looked like), amber means unsure, grey means no hand was seen.
6. **Quiz tab:** the six signs in random order without the video; the first clear try counts, and the score and
   the signs to practise are shown at the end.
7. **Stop it:** run the notebook's last cell (`app.close(); holistic.close()`), or restart the kernel.

| problem | fix |
|---|---|
| `no trained model yet: run notebook 06 first` | `runs/custom/bilstm_attention/model.pt` is missing: run notebook 06 (~10 s) |
| the webcam stays black or the browser shows no camera | macOS: System Settings → Privacy & Security → Camera, allow your browser (and Terminal / VS Code) |
| `ModuleNotFoundError` | the notebook is not on the project's kernel: start Jupyter with `uv run jupyter lab`, or pick `.venv` in VS Code |
| a sign is often read as another | the model knows one person's hands: hold the whole hand in the picture, turned the way the video shows it; or record yourself with notebook 05 and retrain with 06 |

## Notebooks: run them in this order

`00` is the shared introduction. Each part can be run on its own.

| # | notebook | what it does | when to run |
|---|---|---|---|
| 00 | `00_webcam_mediapipe` | one webcam photo → MediaPipe landmarks → the numbers each part's model reads | once, to understand the input |
| | **Part 1 · Kaggle study** | | |
| 01 | `01_kaggle_data` | downloads the Kaggle data (needs a Kaggle login) and explores 2,000 clips | once |
| 02 | `02_kaggle_preprocessing` | 94k parquet files → one `.npz`; normalization and augmentation shown; the signer split | once |
| 03 | `03_kaggle_bilstm` | the LSTM cell by hand, checked against PyTorch; BiLSTM + attention; trains it (loads it if trained) | once (~20 min on a laptop GPU) |
| 04 | `04_kaggle_experiments` | 4 comparison models + 4 ablations, tested once on the unseen signers; error analysis, attention | once (finished runs are reused; without the Kaggle data it shows their results and skips the error analysis) |
| | **Part 2 · Application** | | |
| 05 | `05_collect_data` | records people copying the LearnSign videos; saves the dataset | once **per person**, then its last section |
| 06 | `06_train_bilstm` | trains the BiLSTM on our recordings, plots training curves, tests it, saves it | after every new recording session |
| 07 | `07_compare_models` | trains 5 architectures + a no-time baseline on the same data and folds | for the report; after new data |
| 08 | `08_quiz_app` | opens the Learn + Quiz app with the model from 06 | any time after 06 |

```mermaid
flowchart TD
    subgraph p1 ["Part 1 · Kaggle study"]
        kag["Kaggle asl-signs<br/>data/raw/asl-signs (57 GB)"]
        knpz[("data/processed/<br/>landmarks_kaggle.npz + split")]
        nb3k["03 · train the BiLSTM"]
        nb4k["04 · comparison + ablations<br/>tested on 3 unseen signers"]
        kruns["runs/kaggle/"]
        kag --> knpz --> nb3k --> kruns --> nb4k
    end
    subgraph p2 ["Part 2 · Application"]
        vids["LearnSign reference videos<br/>data/raw/reference_videos"]
        rec["05 · record people<br/>data/raw/custom/pNN/sign/seq_NN.npy"]
        npz[("data/processed/<br/>landmarks_custom.npz")]
        nb6["06 · train the BiLSTM"]
        nb7["07 · compare models<br/>5-fold"]
        run["runs/custom/bilstm_attention/"]
        app["08 · Gradio app<br/>Learn tab + Quiz tab"]
        vids --> rec --> npz --> nb6 --> run --> app
        npz --> nb7
        vids --> app
    end
```

# Part 1 · The Kaggle study (250 signs)

## Data and preprocessing (notebooks 01, 02)

The [Kaggle competition data](https://www.kaggle.com/competitions/asl-signs): 94,477 clips, 250 signs, 21 signers,
one parquet file per clip with 543 MediaPipe points per frame. We keep the **2 hands + 9 upper-body points**
(nose, mouth, shoulders, elbows, wrists) and drop the 468 face points: `(T, 51, 3)` per clip, NaN where a hand is
not detected. All clips are stored as one compact `.npz` (`data/processed/landmarks_kaggle.npz`).

- **Body normalization:** centre on the mean shoulder midpoint, divide by the shoulder width: the same numbers
  for every person and camera distance, and the movement of the hands relative to the body is kept.
- **30 frames** by resampling; 51 points × 3 = **153 numbers** per frame.
- **Augmentation (training only):** non-uniform time warp, left/right mirror (hands and body points swap sides,
  so left- and right-handed signers look alike), rotation ±15° / zoom ±10%, random frame dropout.
- **Split by person, not by clip:** 15 signers train, 3 validation (early stopping), **3 test** (used once, in
  notebook 04). Accuracy on the test signers is what a new person can expect.

## Results (notebook 04, test signers never seen in training)

Every model: same data, same recipe (AdamW, one-cycle cosine LR, label smoothing 0.1, gradient clipping 1.0,
up to 60 epochs, early stopping on the validation signers), **~0.84M parameters**. Chance level is 0.004 (1/250).

| run | what changes | top-1 | top-5 | macro F1 | CPU ms / clip |
|---|---|---|---|---|---|
| `bilstm_attention` | **the proposed model** | 0.540 | 0.781 | 0.529 | 1.9 |
| *comparison models* | | | | | |
| `cnn1d` | 1D convolutions over time, no recurrence | **0.556** | **0.810** | **0.546** | 0.4 |
| `bigru_attention` | GRU instead of LSTM | 0.551 | 0.797 | 0.539 | 2.0 |
| `lstm_one_way` | forwards only | 0.534 | 0.782 | 0.525 | 1.0 |
| `bilstm_no_attention` | frame average instead of attention | 0.524 | 0.775 | 0.513 | 1.6 |
| *ablations (one ingredient removed)* | | | | | |
| `wrist_normalization` | hands relative to their wrist (the proposal's idea) | 0.537 | 0.795 | 0.526 | 1.8 |
| `no_pose` | no body points (126 inputs) | 0.530 | 0.784 | 0.518 | 1.7 |
| `no_normalization` | raw MediaPipe coordinates | 0.519 | 0.767 | 0.506 | 1.7 |
| `no_augmentation` | no augmentation | 0.480 | 0.732 | 0.464 | 1.7 |

- **Augmentation is the biggest single ingredient** (−6 points without it); normalization is next (−2).
- The **1D-CNN and the GRU are slightly better** than the BiLSTM and the CNN is 5× faster; with one seed the
  differences between architectures (±2 points) are close to run-to-run noise.
- Attention helps a little (+1.6 points); the backward direction (+0.6) and the body points (+1.0) add less.
- Figures: `outputs/results_kaggle.png`, `outputs/attention_kaggle.png`.

# Part 2 · The application (6 LearnSign signs)

## The data (notebook 05)

The person watches the LearnSign video of a sign, presses SPACE, and after a 3-second countdown the webcam
records until 30 frames show a hand. The clip replays and is kept (**K**) or redone (**D**). 20 clips per sign.
People do not need to know sign language: they copy the video, which is exactly what the app's users do.

Each clip is saved as `(T, 51, 3)`: x, y, z of 21 left-hand, 21 right-hand and 9 upper-body points per frame.
The model uses only the hand; the body points are kept for drawing and for checking the recordings.
**Now:** 1 person × 6 signs × 20 clips = 120 clips.

| sign | how to sign it (shown in the app) |
|---|---|
| one | index finger up; the other fingers folded, thumb over them |
| two | index and middle finger up in a V |
| three | thumb, index and middle finger up |
| A | a fist, thumb against the side of the index finger |
| B | flat hand, fingers together pointing up, thumb folded across the palm |
| C | fingers and thumb curved into a C |

## The model

```mermaid
flowchart LR
    inp["Input<br/>30 frames × 126"] --> d["Dense 128<br/>+ LayerNorm"]
    d --> b1["BiLSTM<br/>128 ↔ 128"]
    b1 --> dr["Dropout 0.3"]
    dr --> b2["BiLSTM<br/>128 ↔ 128"]
    b2 --> att["Attention<br/>one weight per frame"]
    att --> fc["Dense 256 ReLU<br/>+ Dropout"]
    fc --> out["6 logits<br/>softmax"]
```

- **LSTM written from scratch** (`slr/model.py`) from the gate equations; the tests check that it gives exactly
  the same output as PyTorch's `nn.LSTM` with copied weights.
- **Bidirectional:** one LSTM reads the 30 frames forwards, one backwards; each frame sees before and after.
- **Attention pooling:** a score per frame, softmax over time, weighted average of the frames.
The same architecture as Part 1, with a 126-number input instead of 153 and 6 outputs instead of 250.

- **Input:** the hand seen in more frames, each frame centred on the wrist and scaled by hand size, resampled
  to 30 frames, always in the same slot (2 slots × 21 × 3 = 126 numbers, the other slot stays empty).
  Mirror augmentation flips the hand inside that slot, so left- and right-handed people and the browser's
  mirrored webcam all work. 774,279 parameters. Why not Part 1's input: these 6 signs are still handshapes,
  and the app must not depend on where the learner sits, so only the hand shape is kept.

## Training (notebook 06)

```mermaid
flowchart LR
    data["All clips"] --> tr["Train 70%<br/>augmented every epoch"]
    data --> va["Validation 15%<br/>picks the best epoch"]
    data --> te["Test 15%<br/>used once, at the end"]
    tr --> fit["AdamW · one-cycle LR<br/>label smoothing 0.1<br/>early stopping"]
    va -.-> fit
    fit --> te
```

- The split is made **per person and sign**, so every sign is in every part.
- **Augmentation:** non-uniform time warp, left/right mirror, rotation ±15° and zoom ±10%, random frame dropout.
  The mirror matters: the browser records a mirror image, so the app's C is the mirror of the recorded C. Before the
  mirror was fixed (it used to move the hand into the other slot, where the app never puts it) the app read C as B.
- **Early stopping:** at most 60 epochs; stops after 15 epochs without a better validation accuracy and keeps the best.
- **`TEST_PERSON`:** with 2 or more people recorded, set it to one person's number. That person is then left out of
  training and is the whole test set: the accuracy a new user can expect.

**Current result** (1 person, `TEST_PERSON = None`): best epoch 16, validation accuracy 0.944 (17 / 18), test
accuracy 0.889 (16 / 18 clips), the same on the mirrored test clips, 1.9 ms per clip on CPU. 18 clips is a small
test: 5-fold cross-validation in notebook 07 gives this model **0.917 ± 0.03**. Record more people for a
meaningful number.

Figures in `outputs/`: `training_curves.png`, `confusion_matrix.png`, `attention.png`.

## Comparing models (notebook 07)

Same clips, same input, same training recipe and the same 5 cross-validation folds for every model (every clip
is tested once); the neural models all have ~0.75–0.78M parameters.

| model | what it tests | accuracy (1 person, 5 folds) |
|---|---|---|
| `cnn1d` | convolutions over time, no recurrence | 0.958 ± 0.03 |
| `average_hand_logreg` | logistic regression on the average hand shape, **no time at all** | 0.950 ± 0.04 |
| `bigru_attention` | GRU instead of LSTM | 0.942 ± 0.04 |
| `bilstm_attention` | our main model | 0.917 ± 0.03 |
| `bilstm_no_attention` | frame average instead of attention | 0.908 ± 0.05 |
| `lstm_one_way` | forwards only | 0.908 ± 0.05 |

Almost every mistake of every model is **two ↔ three** (they differ only by the thumb); all 10 mistakes of the
main model are between these two. With one person and std ≈ 0.04 the differences between models are small, and the
no-time baseline being as good as any says these signs are mostly a still handshape. Set `SPLIT = "people"` once
more people are recorded. Figures: `outputs/model_comparison.png`, `outputs/confusion_matrices_all.png`.

## The app (notebook 08)

Opens in its own browser tab and fits a laptop screen.

- **1 · Learn:** choose a sign; the LearnSign video loops **next to your webcam**, with a tip below.
  Press record and sign: it records **3 seconds** (red frame with a countdown) and stops by itself. The result
  appears as a **green** banner when correct, **red** when wrong (with the sign it looked like), amber when unsure.
- **2 · Quiz:** the signs in random order, no video. A wrong answer shows the video; the score and the signs to
  practise are shown at the end.

```mermaid
stateDiagram-v2
    [*] --> Ask: Show me B
    Ask --> Judge: record 3 s, sign
    Judge --> Ask: no hand or unsure, try again (not scored)
    Judge --> Right: first clear try correct, +1
    Judge --> Wrong: first clear try wrong, video shown
    Right --> Ask: Next sign
    Wrong --> Ask: Next sign
    Ask --> Ask: Show me how, no point
    Ask --> Score: after the last sign
    Score --> Ask: Start again
```

## Project structure

```
├── notebooks/                 00 intro · 01–04 Part 1 (Kaggle) · 05–08 Part 2 (app), see the table above
├── slr/                       code shared by the notebooks of both parts
│   ├── features.py            normalization (body / wrist), resampling to 30 frames, augmentation
│   ├── model.py               LSTM / GRU from scratch, BiLSTM, attention, 1D-CNN
│   ├── train.py               training loop, metrics, timing
│   ├── data.py                reading the Kaggle parquet files, the .npz format, signer split, PyTorch Dataset
│   ├── webcam.py              webcam capture and MediaPipe Holistic
│   ├── collect.py             recording our dataset and building it
│   ├── quiz.py                the Gradio Learn + Quiz app
│   └── viz.py                 drawing landmarks and hand paths
├── tests/test_slr.py          31 unit tests (layers vs PyTorch, features of both parts, Kaggle reader, quiz rules)
├── data/
│   ├── raw/asl-signs/         Kaggle data, extracted (57 GB; not in git; notebook 01 downloads it, only 01–02 read it)
│   ├── raw/custom/            our recordings: pNN/sign/seq_NN.npy
│   ├── raw/reference_videos/  LearnSign "how to sign it" videos (downloaded)
│   └── processed/             landmarks_kaggle.npz + split_kaggle.json, landmarks_custom.npz
├── models/                    MediaPipe Holistic model (downloaded)
├── runs/kaggle/               Part 1: the 9 trained runs (model, config, history, test results)
├── runs/custom/bilstm_attention/   Part 2: the trained model, used by the app
├── runs/compare/              notebook 07's models per model and fold (a cache: notebook 07 rebuilds it)
├── outputs/                   figures of both parts (notebook 00's webcam snapshots are kept out of git)
├── report/                    the project report (CVPR format, 5-page limit): main.tex, sec/, main.pdf;
│                              make_figures.py makes its figures and tables from runs/
├── slides/                    sign_language_project.pptx: an 11-slide presentation of the project
├── Sign Language Project - Presentation and Demo.mp4   recorded talk (8:32): Part 1, Part 2, the live app demo
│                              and how we recorded our dataset; has chapters
├── pyproject.toml, uv.lock    dependencies (uv)
└── Project_Proposal.pdf       the original course proposal (Part 1)
```

## Setup

Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # install everything
uv run jupyter lab      # then open notebooks/: 00, then Part 1 (01 → 04) and/or Part 2 (05 → 08)
uv run pytest           # tests
```

**The report** (`report/main.pdf`, CVPR author-kit format): after re-running experiments, regenerate its figures
and tables, then build it with [tectonic](https://tectonic-typesetting.github.io/), which downloads the LaTeX
packages it needs:

```bash
uv run python report/make_figures.py    # figures + tables from runs/ (needs the Kaggle .npz for Figure 2)
cd report && tectonic -X compile main.tex
```

- **Camera (macOS):** allow camera access for the app running Jupyter (System Settings → Privacy &
  Security → Camera).
- **Kaggle (Part 1):** `uv run kaggle auth login` once, and accept the competition rules on kaggle.com;
  notebook 01 then downloads the data (~37 GB zip, 57 GB extracted) and notebook 02 builds the 1 GB `.npz`. The
  Kaggle data is not in this repository (the competition rules do not allow sharing it). Notebooks 03 and 04 reuse
  the trained runs in `runs/kaggle/`; delete a run's folder to train it again.
- **After recording more people:** run notebook 05's last section, then 06, then 08 (and 07).
- **After changing the code:** restart the notebook's kernel, so it loads the new `slr/` code.

## Change log

**2026-12-17**
- Narrowed the project from the 250 Kaggle ASL signs to the 6 LearnSign signs; the Kaggle notebooks, data
  (~91 GB) and models were removed.
- New dataset recorded with our own webcam tool (notebook 02): p01, 120 clips.
- Notebook 03 trains the BiLSTM + attention on our recordings only; notebook 04 is the Learn + Quiz app using
  that model. The old LearnSign model, its training clips and the comparison with it were removed.
- Notebook 05 compares 5 architectures and a no-time baseline on the same data and folds.

**2026-12-18**
- Fixed: the app read C as B. The browser records a mirror image, and the mirror augmentation moved the hand into
  the other hand slot, so the model never saw a mirrored hand where the app puts it. Now the hand is flipped in
  its own slot; the BiLSTM went from 0.867 to 0.917 (5-fold) and the app's C is recognised (94%).
- App: recording stops by itself after 3 seconds (red frame, countdown); results show as a bright green (correct),
  red (wrong), amber (unsure) or grey (no hand) banner.
- Cleanup: only the input the model uses is left in the code (one hand, wrist normalization, 126 numbers); the
  unused body normalization, pose features, unused helpers and the `ipywidgets` package were removed, and
  notebook 01 now shows the real model input. Predictions are identical before and after.

**2026-12-18 (later)**
- The project is now in two parts: Part 1 is the Kaggle 250-sign study again (notebooks 01–04, restored with
  their processed data, the 9 trained runs and figures), Part 2 is the 6-sign app (notebooks 05–08, renumbered from
  02–05). The webcam introduction is notebook 00 and shows both inputs (153 and 126 numbers).
- The code serves both parts: body normalization, body points and the hand-swapping mirror are back as the
  defaults (Part 1); Part 2 asks for wrist normalization, no body points and the in-slot mirror explicitly.
  Part 2's predictions are unchanged. Kaggle reading, the signer split, top-5 accuracy and the `kaggle`, `pyarrow`
  and `tqdm` packages are back; tests for both parts (31).
- Notebooks 03 and 04 load the finished Kaggle runs instead of training again; notebook 02 skips extraction when
  the `.npz` exists. The 37 GB Kaggle zip stays deleted (the extracted data is kept).
- README: a Quick start (what runs straight after cloning, and what needs the Kaggle download).
- Notebook 04 works without the Kaggle data: the results table and chart come from the finished runs in
  `runs/kaggle/`; the error analysis needs the data and is skipped without it.
- Project report in `report/` (CVPR author-kit, 4 pages + references): datasets, method, the Kaggle comparison
  and ablations, and the LearnSign-6 app with the mirror finding. Its figures and tables are generated from the
  saved runs by `report/make_figures.py`; every reference was checked against its publisher or arXiv record.
- Report: an overview figure in the Method section, above the architecture diagram (a real test clip: its landmarks, preprocessing, the model and its actual top-5
  prediction) and an architecture diagram (the BiLSTM unrolled over time, attention pooling, classifier, tensor
  shapes); shorter abstract. Still within 5 pages (references start on page 5).
- Git: `.gitignore` leaves out the Kaggle raw data and `landmarks_kaggle.npz` (rebuilt by notebooks 01–02),
  `.venv`, caches and the webcam snapshots; pushed to GitHub.
- Slides: `slides/sign_language_project.pptx`, an 11-slide presentation (problem, pipeline and model; Part 1 in six slides: data,
  preprocessing and augmentation, inside the model, training, results and ablations, model comparison and errors;
  the LearnSign app; what we learned about deep learning; takeaways) with speaker notes; numbers and figures taken from the report.

**2026-12-20**
- Video: `Sign Language Project - Presentation and Demo.mp4`, the recorded talk edited into one video: title cards,
  the pauses and the "thank you" between the parts cut, 15 s of our dataset recording added before the closing,
  even loudness and chapters.
- README: a step-by-step "Run the app" section with a troubleshooting table; the MediaPipe model is in the
  repository, so nothing is downloaded on the first run.
- Cleanup: the extracted Kaggle data (53 GB, never in git) moved to the Trash; only notebooks 01–02 read it, and
  `landmarks_kaggle.npz` is kept, so notebooks 03–04, the report and its figures still run. Also moved: test/lint
  caches, `__pycache__` and notebook 00's webcam snapshots (it writes them again), and an unused constant in
  `slr/features.py`. `runs/compare/` (notebook 07's cache, also read by `report/make_figures.py`) restored.
