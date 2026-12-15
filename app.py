import os
import pickle
from flask import Flask, redirect, render_template, request, url_for
import numpy as np

app = Flask(__name__)
app.secret_key = "amstt_super_secret"

MODEL_PATH = "model.pkl"
ENCODER_PATH = "encoder.pkl"

model = None
encoder = None

try:
  if os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH):
    with open(MODEL_PATH, "rb") as f:
      model = pickle.load(f)
    with open(ENCODER_PATH, "rb") as f:
      encoder = pickle.load(f)
    print(">>> Model and Encoder loaded automatically! <<<")
except Exception as e:
  print(f">>> Error loading model: {e} <<<")

@app.route("/", methods=["GET", "POST"])
def index():
  global model, encoder
  if request.method == "POST":
    model_file = request.files.get("model")
    encoder_file = request.files.get("encoder")
    if model_file and encoder_file:
      model = pickle.loads(model_file.read())
      encoder = pickle.loads(encoder_file.read())
      return redirect(url_for("hud"))
  return render_template("index.html")

@app.route("/hud")
def hud():
  global model, encoder
  if model is None or encoder is None:
    return redirect(url_for("index"))
  return render_template("hud.html")

@app.route("/predict", methods=["POST"])
def predict():
  try:
    data = request.get_json()
    landmarks = data.get("landmarks", [])
    
    if not landmarks:
      return "STANDBY|0|NO SUBJECT", 200

    if model is not None and encoder is not None:
      # Direct raw feature mapping as expected by standard pose models
      X_live = np.array(landmarks, dtype=np.float32).reshape(1, -1)

      probs = model.predict_proba(X_live)[0]
      best_idx = int(np.argmax(probs))
      winner = str(encoder.classes_[best_idx]).upper()
      confidence = float(probs[best_idx]) * 100
      
      return f"{winner}|{int(confidence)}|AI MODEL", 200
    else:
      return "STANDBY|0|NO MODEL", 200

  except Exception as e:
    print(f"Backend AI Error: {e}")
    return "ERROR|0|INTERNAL ERROR", 200

if __name__ == "__main__":
  app.run(debug=True, port=5000)