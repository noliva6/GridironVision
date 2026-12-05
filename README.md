# GridironVision

**PyTorch capstone | Nathan Oliva | INFO-6147 - Deep Learning with PyTorch**

GridironVision predicts six NFL receiving-route classes from a normalized 224 × 224 pre-snap football formation image using ResNet-18 transfer learning. A four-tab Gradio interface displays ranked route scores, route templates, model performance, football analytics and automatic prediction-specific football facts from Google Gemini.

[Open the project notebook in Google Colab](https://colab.research.google.com/github/noliva6/GridironVision/blob/main/CapstoneProject_Nathan_Oliva.ipynb)

## Start here

- [Notebook source](CapstoneProject_Nathan_Oliva.ipynb) — complete numbered implementation (Sections 1–11).
- [Project navigation and run guide](docs/PROJECT_GUIDE.md) — which sections to run, where to find the evidence, and how to launch the interface.
- [Standalone UI](app.py) — the same four-tab Gradio experience and automatic Gemini facts.
- [Dependencies](requirements.txt) — Python packages required by the application.
- [Result tables and figures](assets/) — permitted aggregate evaluation and football analytics.

**To demonstrate a saved project:** restore the prepared data and selected weights in Colab, then run Section 10 only. Use Section 10.3.2 to open the GridironVision browser tab. Do not run the training cells or repeat the final held-out inference just to launch the application.


## Verified recorded results

| Experiment | Best epoch | Validation accuracy | Validation macro F1 |
|---|---:|---:|---:|
| Frozen backbone, 5 epochs | 5 | 26.85% | 0.1954 |
| Classifier-only continuation to 10 epochs | 10 | 25.83% | 0.2210 |
| Partial fine-tuning (final stage + classifier) | 3 | 26.61% | **0.2481** |

The partial fine-tuned model (run `partial_finetune_20261202_184840_228398`) was selected **only** on validation macro F1. Early stopping stopped after 7 additional epochs.

| Final held-out test metric | Value |
|---|---:|
| Images | 1,420 |
| Accuracy | 25.21% |
| Macro precision | 0.2535 |
| Macro recall | 0.2714 |
| Macro F1 | 0.2303 |
| Weighted F1 | 0.2327 |
| Top-2 accuracy | 44.65% |
| Top-3 accuracy | 60.35% |

The majority test baseline was 28.03% accuracy / 0.0730 macro F1. Uniform-random test macro F1 was 0.1587. The selected model improved route-balanced performance but not majority accuracy. The earlier classifier-only model scored 0.2380 test macro F1; the validation advantage of fine-tuning was not confirmed on test (paired 95% CI -0.0330 to 0.0185, McNemar p = 0.116). These are modest, exploratory results; image-level statistical tests may overstate precision because samples within games are correlated.

See [aggregate result tables](assets/final_summary.csv), [experiment comparison](assets/experiment_comparison.csv), [per-route results](assets/test_classification_report.csv), and [statistical tests](assets/statistical_tests.csv).

![Aggregate test confusion matrices](assets/test_confusion_matrices.png)

![Aggregate route analytics](assets/route_analytics.png)

## Data and reproducibility

- Source: [NFL Big Data Bowl 2021](https://www.kaggle.com/competitions/nfl-big-data-bowl-2021), 2018 season tracking data (weeks 1–3).
- The study builds 9,222 labeled formations from 45 games. It splits by game: 31 games / 6,532 train images; 7 / 1,270 validation; 7 / 1,420 test. No games or sample IDs overlap.
- Classes in model order: GO, HITCH, CROSS, OUT, IN, POST. Training and inference use the same RGB resizing and ImageNet normalization.
- This is a **code-only public notebook** plus aggregate result assets. The private course submission notebook includes the original saved outputs. Raw competition data, individual formation images, predictions, and checkpoints are not distributed here. Obtain the source data individually under the [competition rules](https://www.kaggle.com/competitions/nfl-big-data-bowl-2021/rules).

### Reproduce in Google Colab

1. Choose a GPU runtime (T4 was used). Mount your own Google Drive.
2. Download the dataset from Kaggle after accepting its terms. Extract `games.csv`, `players.csv`, `plays.csv`, `week1.csv`, `week2.csv`, and `week3.csv` into `MyDrive/nfl-big-data-bowl-2021`. Install the dependencies if Colab does not already provide them.
3. For a fresh reproduction, use a new project directory (set the environment variable `GRIDIRONVISION_PROJECT_ROOT` before running; optional `GRIDIRONVISION_RAW_DATA` overrides the raw-data location). Run Sections 1–8, then 9.3–9.6, 10, and 11. Skip Section 9.2: it is an archival record, not another test run. Results can differ across software/hardware.
4. For a prepared project folder with the original saved dataset archive, split manifests, checkpoints and evaluation figures, run Section 1.1, Sections 6.1–6.5, then Section 10 only. The demo restores the selected checkpoint strictly and does **not** retrain or repeat the full test evaluation.
5. Set `GEMINI_API_KEY` in Colab Secrets with notebook access if desired. The app works without the key, with a clearly labeled built-in facts panel.
6. Click the private **Launch GridironVision** link in Section 10.3.2; the embedded interface is the fallback. The session must remain connected.

### Standalone Gradio app

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GRIDIRONVISION_CHECKPOINT=/path/to/best_model.pth
# Set GEMINI_API_KEY securely in your environment if using Gemini.
python app.py
```

The checkpoint must be generated or obtained through your own authorized project run. Optionally set `GRIDIRONVISION_IMAGE_ROOT` and `GRIDIRONVISION_SPLITS` to enable the prepared held-out sample picker. Image upload works without those optional folders. No public sharing link is enabled.

## Football facts and scope

Click **Predict route** once; the app displays probabilities and automatically replaces the football facts for that prediction. Gemini receives only the predicted classes, scores, route definitions, training prevalence, and available non-identifying sample metadata. It does not receive the image, a player identifier, or the secret key. Its output is labeled AI-generated and is explanatory, not an additional route classifier. Built-in facts remain available when the API is unavailable.

Only pre-snap positions are used. A single formation cannot reveal the actual play call. Model scores are not calibrated probabilities. Illustrated routes are templates, not tracked movement. The project is an academic, non-commercial prototype.

## References and AI disclosure

- [ResNet-18 model card (Hugging Face)](https://huggingface.co/microsoft/resnet-18)
- [PyTorch transfer learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
- [Gradio documentation](https://www.gradio.app/docs)
- [Gemini API documentation](https://ai.google.dev/gemini-api/docs)

The student's core PyTorch implementation and Section 8.2 exercise are retained. AI assistance was used for interface development, notebook organization, debugging, verification and documentation; Google Gemini generates the football facts. The public repo is for academic review and does not provide a license to the NFL competition data.
