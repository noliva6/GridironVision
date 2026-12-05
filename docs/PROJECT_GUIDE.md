# GridironVision — Project navigation

The [main notebook](../CapstoneProject_Nathan_Oliva.ipynb) is the source of truth for implementation. Its numbered Markdown headings and detailed table of contents identify the code, checks, and recorded experiment evidence.

## Notebook section map

| Section | What to find | When to use it |
| --- | --- | --- |
| 1 | Drive setup and source dataset verification | Mount Drive; prepare a new dataset |
| 2 | Exploratory data analysis | Review route, formation and tracking data |
| 3 | Data preparation and coordinate normalization | Reproduce labeled samples |
| 4 | Formation image generation and backup | Build a new prepared dataset |
| 5 | Game-level splitting and PyTorch inputs | Review split, labels and preprocessing |
| 6 | GPU, dataset restore, ResNet-18 setup | Restore a saved project |
| 7 | Original classifier-only training | Historical experiment / new reproduction only |
| 8 | Fine-tuning, continuation and verification | Historical experiments / new reproduction only |
| 9 | Evaluation, analytics, statistics and limitations | Review saved evidence; final selection |
| 10 | Model restoration, Gradio and Gemini | Verify and demonstrate the finished app |
| 11 | Final metrics and project exports | Find supporting evidence and submission locations |

## Launch with saved project artifacts

1. Open the notebook in Colab and connect a GPU runtime.
2. Mount Drive (1.1) and restore prepared artifacts through 6.1–6.5.
3. Run 10.1 (selected model), 10.2 (interface), 10.3.1 (handler verification), and 10.3.2 (private launch).
4. Click **Launch GridironVision**. Keep the Colab runtime connected. The embedded copy is the fallback.

The public repository is not a live application host. For local operation, see the [README](../README.md); the selected checkpoint and prepared data must be obtained through an authorized run. Gemini is optional, and built-in facts are available if the key or provider is unavailable.

## Evidence map

| Evidence | Public file |
| --- | --- |
| Final summary | [final_summary.csv](../assets/final_summary.csv) |
| Experiment comparison | [experiment_comparison.csv](../assets/experiment_comparison.csv) |
| Classification report | [test_classification_report.csv](../assets/test_classification_report.csv) |
| Confusion matrices | [test_confusion_matrices.png](../assets/test_confusion_matrices.png) |
| Per-route results plot | [test_per_route_performance.png](../assets/test_per_route_performance.png) |
| Confidence analysis | [test_accuracy_by_confidence.csv](../assets/test_accuracy_by_confidence.csv) |
| Statistical analysis | [statistical_tests.csv](../assets/statistical_tests.csv) |
| Route analytics | [route_analytics.png](../assets/route_analytics.png) |
| Illustrative route shapes | [route_templates.png](../assets/route_templates.png) |

The private course submission includes the notebook with stored outputs, its rendered code-and-results PDF, the project report PDF, and the PowerPoint to be added by the student. Raw competition data, individual sample images, predictions, checkpoints and API keys are not published.
