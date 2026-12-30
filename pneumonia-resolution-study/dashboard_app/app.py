"""Read-only Flask dashboard for the saved PneumoniaMNIST research outputs."""

from __future__ import annotations

from pathlib import Path

from flask import Flask, abort, render_template, request, send_file

from data import load_dashboard_data


APP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = APP_DIR.parent / "results"
FIGURE_DIR = RESULTS_DIR / "stage13_visualisations" / "figures_fixed"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
DATA = load_dashboard_data(RESULTS_DIR)


@app.template_filter("format_number")
def format_number(value):
    return f"{int(value):,}"

NAV = [
    ("home", "Overview", "⌂"),
    ("models", "Model comparison", "◫"),
    ("resolution", "Resolution analysis", "▥"),
    ("corruption", "Corruption analysis", "◌"),
    ("statistics", "Statistical analysis", "∑"),
    ("visualisations", "Visualisations", "▧"),
    ("findings", "Findings & limits", "✳"),
    ("prediction", "Live X-ray prediction", "⌖"),
]


def page(name: str, title: str, **context):
    return render_template(f"{name}.html", page=name, title=title, nav=NAV, data=DATA, **context)


@app.get("/")
def home():
    return page("home", "Research overview")


@app.get("/models")
def models():
    return page("models", "Model comparison")


@app.get("/resolution")
def resolution():
    return page("resolution", "Resolution analysis")


@app.get("/corruption")
def corruption():
    return page("corruption", "Corruption analysis")


@app.get("/statistics")
def statistics():
    return page("statistics", "Statistical analysis")


@app.get("/visualisations")
def visualisations():
    return page("visualisations", "Research visualisations")


@app.get("/findings")
def findings():
    return page("findings", "Findings and limitations")


@app.get("/prediction")
def prediction():
    return page("prediction", "Live X-ray prediction")


@app.post("/prediction")
def predict():
    upload = request.files.get("xray")
    choice = request.form.get("model", "")
    resolution_value = request.form.get("resolution", "")
    allowed_choices = {"custom_cnn", "mobilenet", "all"}
    if choice not in allowed_choices:
        return page("prediction", "Live X-ray prediction", error="Choose a supported model configuration.", selected_model="all", selected_resolution=resolution_value)
    if not upload or not upload.filename:
        return page("prediction", "Live X-ray prediction", error="Select a PNG or JPG image to continue.", selected_model=choice, selected_resolution=resolution_value)
    if choice != "all" and resolution_value not in {"28", "64", "128"}:
        return page("prediction", "Live X-ray prediction", error="Select an input resolution of 28, 64, or 128 pixels.", selected_model=choice, selected_resolution=resolution_value)
    try:
        from inference import predict_uploaded_image

        results = predict_uploaded_image(upload.stream, upload.filename, choice, resolution_value)
    except ValueError as exc:
        return page("prediction", "Live X-ray prediction", error=str(exc), selected_model=choice, selected_resolution=resolution_value)
    except Exception as exc:  # Keep model/dependency/device failures understandable in the UI.
        app.logger.exception("X-ray inference failed")
        return page("prediction", "Live X-ray prediction", error=f"Inference could not complete: {exc}", selected_model=choice, selected_resolution=resolution_value)
    return page("prediction", "Live X-ray prediction", results=results, uploaded_name=upload.filename, selected_model=choice, selected_resolution=resolution_value)


@app.errorhandler(413)
def upload_too_large(_error):
    return page("prediction", "Live X-ray prediction", error="The selected file is larger than the 10 MB upload limit.", selected_model="all", selected_resolution="")


@app.get("/research-figure/<filename>")
def research_figure(filename: str):
    # Only the six known Stage 13 PNG/PDF pairs can be served from the results tree.
    if filename not in DATA["figure_files"]:
        abort(404)
    path = (FIGURE_DIR / filename).resolve()
    if path.parent != FIGURE_DIR.resolve() or not path.is_file():
        abort(404)
    return send_file(path, conditional=True)


@app.get("/health")
def health():
    return {"status": "ok", "mode": "read-only", "clean_models": len(DATA["models"]), "corruption_conditions": len(DATA["corruptions"])}


if __name__ == "__main__":
    # Local demonstration only. Flask's debugger/reloader remain disabled.
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
