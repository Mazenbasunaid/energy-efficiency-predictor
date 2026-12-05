from pathlib import Path

import pandas as pd
import joblib
import tensorflow as tf
from flask import Flask, request, render_template_string

MODELS_DIR = Path(__file__).resolve().parent / "models"

scaler = joblib.load(MODELS_DIR / "scaler_nn.joblib")               # the StandardScaler from training
model = tf.keras.models.load_model(MODELS_DIR / "nn_model.keras")   # the trained neural network

app = Flask(__name__)

HTML_PAGE = """
<!doctype html>
<html>
  <head>
    <title>Energy Efficiency - Heating Load Predictor (Flask)</title>
    <style>
      body { font-family: Arial, sans-serif; margin: 40px; }
      label { display: block; margin-top: 10px; }
      input { width: 200px; padding: 4px; }
      .btn { margin-top: 15px; padding: 6px 12px; }
      .prediction { margin-top: 20px; font-weight: bold; }
    </style>
  </head>
  <body>
    <h1>Energy Efficiency - Heating Load Predictor</h1>
    <p>Enter building parameters and click <b>Predict</b> to estimate the heating load (Y1).</p>

    <form method="post">
      <label>X1: Relative compactness
        <input type="number" step="any" name="x1" value="0.98" required>
      </label>

      <label>X2: Surface area
        <input type="number" step="any" name="x2" value="514.5" required>
      </label>

      <label>X3: Wall area
        <input type="number" step="any" name="x3" value="294.0" required>
      </label>

      <label>X4: Roof area
        <input type="number" step="any" name="x4" value="110.25" required>
      </label>

      <label>X5: Overall height
        <input type="number" step="any" name="x5" value="7.0" required>
      </label>

      <label>X6: Orientation
        <input type="number" step="any" name="x6" value="2" required>
      </label>

      <label>X7: Glazing area
        <input type="number" step="any" name="x7" value="0.00" required>
      </label>

      <label>X8: Glazing area distribution
        <input type="number" step="any" name="x8" value="0" required>
      </label>

      <button type="submit" class="btn">Predict</button>
    </form>

    {% if prediction is not none %}
      <div class="prediction">
        Predicted heating load (Y1): {{ prediction }}
      </div>
    {% endif %}
  </body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        try:
            x1 = float(request.form["x1"])
            x2 = float(request.form["x2"])
            x3 = float(request.form["x3"])
            x4 = float(request.form["x4"])
            x5 = float(request.form["x5"])
            x6 = float(request.form["x6"])
            x7 = float(request.form["x7"])
            x8 = float(request.form["x8"])

            # build a one-row DataFrame with the same column names used in training
            X_new = pd.DataFrame(
                [[x1, x2, x3, x4, x5, x6, x7, x8]],
                columns=["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"],
            )

            # apply the same scaler we used during training
            X_new_scaled = scaler.transform(X_new)

            # predict using the neural network
            y_pred = model.predict(X_new_scaled, verbose=0)[0, 0]

            # round the result for nicer display
            prediction = round(float(y_pred), 2)
        except (KeyError, ValueError):
            # error message
            prediction = "Something went wrong. Please check your inputs."
    return render_template_string(HTML_PAGE, prediction=prediction)

if __name__ == "__main__":
    app.run()
