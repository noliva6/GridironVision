"""GridironVision standalone Gradio app (selected ResNet-18 route classifier).

Usage:
    export GRIDIRONVISION_CHECKPOINT=path/to/best_model.pth
    export GEMINI_API_KEY=your_key      # optional, enables the AI explanation
    python app.py
    python app.py --selftest path/to/formation_image.png
"""
#import model, interface, plotting and file configuration dependencies
import json
from pathlib import Path
import pandas as pd
import os
import sys

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision import transforms
from transformers import ResNetForImageClassification

#define the six output labels in the trained numerical order
ROUTE_NAMES = ["GO", "HITCH", "CROSS", "OUT", "IN", "POST"]
#describe each route in football terms
ROUTE_GUIDE = {
    "GO": "The receiver runs vertically downfield.",
    "HITCH": "The receiver runs upfield, stops, and turns back toward the quarterback.",
    "CROSS": "The receiver runs across the field toward the opposite side.",
    "OUT": "The receiver breaks toward the sideline.",
    "IN": "The receiver breaks toward the middle of the field.",
    "POST": "The receiver breaks diagonally toward the goalposts.",
}
#illustrative route shapes (lateral yards, downfield yards), not tracked movement
ROUTE_SHAPES = {
    "GO": [(0, 0), (0, 18)],
    "HITCH": [(0, 0), (0, 8), (-1, 6)],
    "CROSS": [(0, 0), (0, 3), (14, 7)],
    "OUT": [(0, 0), (0, 9), (9, 9)],
    "IN": [(0, 0), (0, 9), (-9, 9)],
    "POST": [(0, 0), (0, 9), (6, 18)],
}
#list preferred text models without storing an api credential
GEMINI_PREFERRED_MODELS = ["gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemini-3.5-flash"]
#resolve the selected checkpoint and optional prepared-data folders
CHECKPOINT = os.environ.get("GRIDIRONVISION_CHECKPOINT", "best_model.pth")
results_dir = analytics_dir = Path(__file__).resolve().parent / "assets"
route_names = ROUTE_NAMES
image_dataset_path = Path(os.environ.get("GRIDIRONVISION_IMAGE_ROOT", "gridironvision_dataset"))
splits_root = Path(os.environ.get("GRIDIRONVISION_SPLITS", "splits"))
#initialize an optional held-out sample picker and training prevalence data
sample_lookup = {}
train_df = None
#use the local training manifest when present; otherwise use aggregate training counts
if (splits_root / "train_manifest.csv").is_file():
    train_df = pd.read_csv(splits_root / "train_manifest.csv")
    training_counts = train_df["route"].value_counts().to_dict()
    training_total = len(train_df)
else:
    counts = pd.read_csv(results_dir / "training_route_frequency.csv")
    training_counts = dict(zip(counts["route"], counts["count"]))
    training_total = int(counts["count"].sum())
#enable labeled examples only when their local images and manifest are available
if (splits_root / "test_manifest.csv").is_file() and image_dataset_path.is_dir():
    test_df = pd.read_csv(splits_root / "test_manifest.csv")
    sample_parts = [group.sample(min(8, len(group)), random_state=42) for _, group in test_df.groupby("route")]
    sample_pool = pd.concat(sample_parts).sort_values("sampleId")
    sample_lookup = {
        str(row.sampleId) + " | " + str(row.position) + " | " + str(row.offenseFormation): row
        for row in sample_pool.itertuples() if (image_dataset_path / row.imageFile).is_file()
    }
NL = chr(10)

#select gpu inference when available, otherwise use cpu
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#reuse the same image normalization as the trained model
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


#strictly load the saved six-class model weights
def load_model(path):
    """Build ResNet-18 with a six-class head and load the saved checkpoint strictly."""
    model = ResNetForImageClassification.from_pretrained(
        "microsoft/resnet-18", num_labels=6, ignore_mismatched_sizes=True
    )
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval()


model = None


#convert one image into six normalized model scores
def predict_probabilities(image):
    tensor = transform(image.convert("RGB").resize((224, 224))).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(pixel_values=tensor).logits
    probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
    return {name: float(value) for name, value in zip(ROUTE_NAMES, probabilities)}


#draw the two leading illustrative receiving-route templates
def route_template_figure(probabilities):
    ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    fig, ax = plt.subplots(figsize=(4.2, 4.6))
    ax.set_facecolor("#1f5e2e")
    for yard in range(0, 25, 5):
        ax.axhline(yard, color="white", alpha=0.25, linewidth=1)
    for rank, (name, value) in enumerate(ranked[:2]):
        xs, ys = zip(*ROUTE_SHAPES[name])
        ax.plot(xs, ys, color=["#ffd54a", "#d9d9d9"][rank], linewidth=[4, 2][rank],
                linestyle=["-", "--"][rank], label=name + " " + format(value, ".0%"))
    ax.scatter([0], [0], s=90, color="white", zorder=5)
    ax.set_xlim(-12, 16)
    ax.set_ylim(-2, 21)
    ax.set_title("Illustrative route templates, not tracked movement", fontsize=9)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig



#build the football analysis explainer that uses the gemini api
import base64
import io
import os

import gradio as gr
from PIL import Image

GEMINI_PREFERRED_MODELS = ["gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemini-3.5-flash"]
NL = chr(10)

#embed an image in the page as base64 so it displays even through the colab proxy
def image_to_html(source, width="100%"):
    if isinstance(source, (str, Path)):
        data = Path(source).read_bytes()
    else:
        buffer = io.BytesIO()
        source.save(buffer, format="PNG")
        data = buffer.getvalue()
    return "<img src='data:image/png;base64," + base64.b64encode(data).decode() + "' style='width:" + width + "'>"

#read the gemini key from the environment or from colab secrets without printing it
def find_gemini_key():
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key
    try:
        from google.colab import userdata
        return userdata.get("GEMINI_API_KEY")
    except Exception:
        return None

#create the explainer function and report which gemini model was discovered
def build_gemini_explainer():
    api_key = find_gemini_key()
    if not api_key:
        return None, "No GEMINI_API_KEY secret was found."
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=api_key)
        available = [
            model_info.name.replace("models/", "")
            for model_info in client.models.list()
            if "generateContent" in (model_info.supported_actions or [])
        ]
    except Exception as error:
        return None, "Gemini could not be reached (" + type(error).__name__ + ")."
    candidates = [name for name in GEMINI_PREFERRED_MODELS if name in available]
    if not candidates:
        return None, "None of the preferred Gemini models are available."
    chosen = candidates[0]

    instructions = (
        "You are a football educator. Use the supplied route definitions and model scores to give "
        "three short, plain-language bullet points. Explain the leading and runner-up route mechanics "
        "and one useful football concept relevant to those routes. Use receiver position and formation "
        "only if supplied. If an actual route is present, do not confuse it with the prediction. "
        "Do not claim to see the image, invent a play call, defensive coverage, player movement, "
        "causal reasoning or unverified statistics. Do not present confidence as real-world certainty. "
        "Do not repeat the separate training-data statistic; the app displays it directly."
    )

    #use the first available gemini model and fall back locally if the request fails
    def explain(context):
        global gemini_status
        #send only the relevant prediction fields and route definitions
        payload = {
            key: context[key] for key in ("predicted_route", "top_three", "all_probabilities",
                "receiver_position", "offensive_formation", "actual_route", "training_reference")
            if key in context
        }
        payload["route_definitions"] = {
            item["route"]: ROUTE_GUIDE[item["route"]] for item in context["top_three"][:2]
        }
        prompt = "Facts from the GridironVision model: " + json.dumps(payload)
        last_error = None
        for model_name in candidates[:1]:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=instructions,
                        temperature=0.3,
                        max_output_tokens=420,
                        thinking_config=types.ThinkingConfig(thinking_level="minimal"),
                        http_options=types.HttpOptions(timeout=15000),
                    ),
                )
                text = (response.text or "").strip()
                if text:
                    gemini_status = model_name
                    return text
            except Exception as error:
                last_error = error
        raise RuntimeError("all Gemini attempts failed") from last_error

    return explain, chosen

gemini_explainer, gemini_status = build_gemini_explainer()
print("Gemini explainer ready, model:" if gemini_explainer else "Gemini explainer unavailable:", gemini_status)

#calculate a grounded training-set fact for the current leading prediction
def training_reference(context):
    route = context["predicted_route"]
    subset = None
    scope = "all training images"
    training_frame = globals().get("train_df")
    if training_frame is not None and context.get("receiver_position") and context.get("offensive_formation"):
        chosen = training_frame[
            (training_frame["position"] == context["receiver_position"]) &
            (training_frame["offenseFormation"] == context["offensive_formation"])
        ]
        if len(chosen) >= 20:
            subset = chosen
            scope = context["receiver_position"] + " in " + context["offensive_formation"]
    if subset is not None:
        count, total = int((subset["route"] == route).sum()), int(len(subset))
    else:
        count, total = int(training_counts.get(route, 0)), int(training_total)
    return {"route": route, "count": count, "total": total, "scope": scope}

#format the verified training-set prevalence for the current route
def training_fact(context):
    fact = context["training_reference"]
    if fact["total"] == 0:
        return "Training prevalence is unavailable in this installation."
    return (
        "**Training-data fact:** " + fact["route"] + " occurred in "
        + str(fact["count"]) + " of " + str(fact["total"]) + " training examples ("
        + format(fact["count"] / fact["total"], ".1%") + "; " + fact["scope"] + ")."
    )

#provide local route mechanics and prevalence when gemini is unavailable
def fallback_summary(context):
    first, second = context["top_three"][:2]
    return (
        "- **" + first["route"] + " (" + format(first["probability"], ".1%") + "):** "
        + ROUTE_GUIDE[first["route"]] + NL
        + "- **" + second["route"] + " (" + format(second["probability"], ".1%") + "):** "
        + ROUTE_GUIDE[second["route"]] + NL + NL + training_fact(context)
        + NL + NL + "_Scores are uncalibrated model estimates, not confirmation of the actual route._"
    )

#predict one sample or uploaded image and collect everything the interface shows
def run_prediction(sample_label, uploaded_image):
    #distinguish a user upload from a labeled held-out sample
    row = None
    if uploaded_image is not None:
        image = uploaded_image.convert("RGB")
        source = "Uploaded image (no actual route available)"
    else:
        if sample_label not in sample_lookup:
            raise gr.Error("Choose a test sample or upload a formation image.")
        row = sample_lookup[sample_label]
        image = Image.open(image_dataset_path / row.imageFile).convert("RGB")
        source = "Held-out test sample " + str(row.sampleId)
    #rank the six scores for the selected formation
    probabilities = predict_probabilities(image)
    ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    #collect non-identifying prediction context for the facts panel
    context = {
        "predicted_route": ranked[0][0],
        "top_three": [{"route": name, "probability": round(value, 4)} for name, value in ranked[:3]],
        "all_probabilities": {name: round(value, 4) for name, value in probabilities.items()},
        "image_source": source,
    }
    detail = ["**Source:** " + source]
    #add position, formation and actual route only for a known sample
    if row is not None:
        context["receiver_position"] = str(row.position)
        context["offensive_formation"] = str(row.offenseFormation)
        context["pre_snap_position_relative_to_ball_yards"] = {
            "x": round(float(row.relativeX), 1), "y": round(float(row.relativeY), 1)
        }
        context["actual_route"] = str(row.route)
        detail.append("**Receiver position:** " + str(row.position) + " | **Formation:** " + str(row.offenseFormation))
        verdict = "correct" if str(row.route) == ranked[0][0] else "incorrect"
        detail.append("**Actual route:** " + str(row.route) + " (model top-1 is " + verdict + ")")
    #attach the training-only prevalence and build the prediction display
    context["training_reference"] = training_reference(context)
    detail.append("**Predicted route:** " + ranked[0][0] + " - " + ROUTE_GUIDE[ranked[0][0]])
    table = [[rank + 1, name, format(value, ".1%")] for rank, (name, value) in enumerate(ranked)]
    figure = route_template_figure(probabilities)
    plt.close(figure)
    return image_to_html(image, "260px"), probabilities, table, figure, (NL + NL).join(detail), context, fallback_summary(context)

#ask gemini for additional facts only for the current successful prediction
def run_explanation(context):
    if not context:
        return "Choose or upload an image and select Predict route."
    if gemini_explainer is None:
        return "**Built-in football facts (Gemini is not available).**" + NL + NL + fallback_summary(context)
    try:
        text = gemini_explainer(context)
    except Exception:
        return "**Built-in football facts (Gemini request failed).**" + NL + NL + fallback_summary(context)
    return (
        "**Gemini-generated football insight (" + gemini_status + ")**" + NL + NL + text
        + NL + NL + training_fact(context)
        + NL + NL + "_AI-generated from model scores and provided metadata, not tracked movement. "
        + "Scores are uncalibrated estimates; the real route is unknown for uploads._"
    )

#stream the prediction first, then replace only its matching facts panel
def predict_and_show_facts(sample_label, uploaded_image):
    #one click owns the panel until complete; clear prior facts immediately
    yield "", {}, [], None, "Predicting route...", "Preparing football facts...", gr.update(interactive=False)
    try:
        image, probabilities, table, figure, detail, context, _ = run_prediction(sample_label, uploaded_image)
    except Exception:
        yield "", {}, [], None, "Choose a test sample or upload a valid formation image.", "No prediction available.", gr.update(interactive=True)
        return
    #display current predictions and immediate built-in facts before the api response
    yield image, probabilities, table, figure, detail, "Generating new football facts with Gemini... " + NL + NL + fallback_summary(context), gr.update(interactive=False)
    #replace only the facts panel with the matching response and enable the button
    yield gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), run_explanation(context), gr.update(interactive=True)

#load the saved evaluation tables and figures for the other tabs
summary_table = pd.read_csv(results_dir / "final_summary.csv")
frequency_table = pd.read_csv(analytics_dir / "route_frequency.csv")

BANNER_CSS = (
    "<style>.gv-banner{background:linear-gradient(135deg,#0b3d1e,#1f7a3a);border-bottom:4px solid #ffd54a;"
    "padding:18px 22px;border-radius:10px;color:#fff}.gv-banner h1{margin:0;font-size:2rem;letter-spacing:1px}"
    ".gv-banner p{margin:4px 0 0;color:#e9f5e9}</style>"
    "<div class='gv-banner'><h1>GridironVision</h1><p>Pre-snap formation images, ResNet-18 route prediction, "
    "and AI football analysis.</p></div>"
)

ABOUT_TEXT = NL.join([
    "### About this project",
    "GridironVision classifies the route of a receiver from a 224x224 pre-snap formation image (GO, HITCH, CROSS, OUT, IN, POST).",
    "- **Data:** NFL Big Data Bowl 2021, 2018 season weeks 1-3, 9,222 images from 45 games split by game (train 6,532 / validation 1,270 / test 1,420).",
    "- **Model:** ResNet-18 transfer learning; the selected model is the partial fine-tune (final residual stage plus classifier), chosen by validation macro F1 only.",
    "- **Limits:** a single pre-snap image cannot reveal the play call, so the model is a modest predictor (test macro F1 about 0.23 versus about 0.16 for random guessing).",
    "- **AI disclosure:** Football Facts update automatically and are generated by Google Gemini from scores and non-identifying sample metadata when available. Built-in facts are used if the API is unavailable. The route diagrams are illustrative templates, not tracked movement.",
])

#assemble the gradio interface
with gr.Blocks(title="GridironVision", analytics_enabled=False) as preview_demo:
    gr.HTML(BANNER_CSS)
    with gr.Tab("Route prediction"):
        with gr.Row():
            with gr.Column(scale=1):
                sample_picker = gr.Dropdown(choices=list(sample_lookup), value=next(iter(sample_lookup), None), interactive=bool(sample_lookup), label="Held-out test sample (when prepared data are available)")
                upload_box = gr.Image(type="pil", label="Or upload a formation image", height=180)
                predict_button = gr.Button("Predict route", variant="primary")
                gr.Markdown("**Formation image given to the model**")
                formation_view = gr.HTML()
                detail_box = gr.Markdown()
            with gr.Column(scale=1):
                label_view = gr.Label(num_top_classes=6, label="Route probabilities")
                table_view = gr.Dataframe(headers=["Rank", "Route", "Probability"], interactive=False)
                template_view = gr.Plot(label="Illustrative route templates")
        #group the automatically refreshed facts panel below the model output
        with gr.Group():
            gr.Markdown("### Football Facts with Gemini")
            ai_box = gr.Markdown("Choose a sample or upload a formation, then select **Predict route**. Facts update automatically.", elem_id="football-facts")
        predict_button.click(
            predict_and_show_facts, [sample_picker, upload_box],
            [formation_view, label_view, table_view, template_view, detail_box, ai_box, predict_button],
            trigger_mode="once",
        )
    #display the saved validation and test evidence
    with gr.Tab("Model performance"):
        gr.Markdown("Selected model results (validation was used for selection; the test set was used once for reporting).")
        gr.Dataframe(value=summary_table, interactive=False)
        gr.HTML(image_to_html(results_dir / "test_confusion_matrices.png"))
        gr.HTML(image_to_html(results_dir / "test_per_route_performance.png"))
        gr.HTML(image_to_html(results_dir / "test_confidence_histogram.png"))
    #show the descriptive football analytics
    with gr.Tab("Route analytics"):
        gr.Dataframe(value=frequency_table, interactive=False)
        gr.HTML(image_to_html(analytics_dir / "route_analytics.png"))
        gr.HTML(image_to_html(analytics_dir / "route_templates.png"))
    #explain the project limitations and ai disclosure
    with gr.Tab("About"):
        gr.Markdown(ABOUT_TEXT)
#load the selected model and either run a self-test or open the private local app
if __name__ == "__main__":
    model = load_model(CHECKPOINT)
    #check one image and the training-fact output without opening the interface
    if "--selftest" in sys.argv:
        sample = Image.open(sys.argv[sys.argv.index("--selftest") + 1])
        result = run_prediction(None, sample)
        assert abs(sum(result[1].values()) - 1.0) < 1e-4
        assert "Training-data fact" in result[6]
        print({name: round(value, 4) for name, value in result[1].items()})
        print("selftest ok, gemini:", gemini_status)
    else:
        preview_demo.launch(server_name="127.0.0.1", share=False, inbrowser=True)
