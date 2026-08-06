from flask import Flask, request, jsonify, render_template
import os
import numpy as np
import base64
import io
import joblib
import tensorflow as tf
from PIL import Image, ImageOps
from skimage.feature import hog

app = Flask(__name__)

base_dir = os.path.dirname(os.path.abspath(__file__))

# ===== LOAD ALL MODELS =====
svm_model = joblib.load(os.path.join(base_dir, 'model', 'linear_svm_calibrated.pkl'))
knn_model = joblib.load(os.path.join(base_dir, 'model', 'pca_knn.pkl'))
knn_pca   = joblib.load(os.path.join(base_dir, 'model', 'pca_knn_pca.pkl'))
cnn_model = tf.keras.models.load_model(os.path.join(base_dir, 'model', 'cnn_final.keras'))

# ===== LABELS =====
HIRA_LABELS = {
    0:  "A (あ)",  1:  "I (い)",   2:  "U (う)",   3:  "E (え)",   4:  "O (お)",
    5:  "KA (か)", 6:  "KI (き)",  7:  "KU (く)",  8:  "KE (け)",  9:  "KO (こ)",
    10: "SA (さ)", 11: "SHI (し)", 12: "SU (す)",  13: "SE (せ)",  14: "SO (そ)",
    15: "TA (た)", 16: "CHI (ち)", 17: "TSU (つ)", 18: "TE (て)",  19: "TO (と)",
    20: "NA (な)", 21: "NI (に)",  22: "NU (ぬ)",  23: "NE (ね)",  24: "NO (の)",
    25: "HA (は)", 26: "HI (ひ)",  27: "FU (ふ)",  28: "HE (へ)",  29: "HO (ほ)",
    30: "MA (ま)", 31: "MI (み)",  32: "MU (む)",  33: "ME (め)",  34: "MO (も)",
    35: "YA (や)", 36: "YU (ゆ)",  37: "YO (よ)",
    38: "RA (ら)", 39: "RI (り)",  40: "RU (る)",  41: "RE (れ)",  42: "RO (ろ)",
    43: "WA (わ)", 44: "WI (ゐ)",  45: "WE (ゑ)",  46: "WO (を)",
    47: "N (ん)",
    48: "ゝ (iteration mark)"
}

# ===== DECODE =====
def decode_image(image_data):
    if "," in image_data:
        image_data = image_data.split(",")[1]
    img_bytes = base64.b64decode(image_data)
    img = Image.open(io.BytesIO(img_bytes)).convert('L')
    return img


# ===== SHARED HELPER =====
def center_stroke(img):
    img = ImageOps.invert(img)
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
    img = ImageOps.expand(img, border=4, fill=0)
    return img


# ===== PREPROCESSING PER MODEL =====

def preprocess_svm(img):
    img = img.convert("L")
    img = center_stroke(img)
    img = img.resize((28, 28), Image.LANCZOS)

    img_array = np.array(img).astype("float32") / 255.0

    img_array = np.where(img_array < 0.1, 0, img_array)

    features = hog(
        img_array,
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        visualize=False
    ).reshape(1, -1)

    print("SVM HOG feature shape:", features.shape)
    return features


def preprocess_knn(img):
    img = img.convert("L")
    img = center_stroke(img)
    img = img.resize((28, 28), Image.LANCZOS)

    img_array = np.array(img).flatten().reshape(1, 784).astype("float32") / 255.0

    print("KNN flat feature shape:", img_array.shape)
    return img_array


def preprocess_cnn(img):
    img = img.convert("L")
    img = center_stroke(img)
    img = img.resize((28, 28), Image.LANCZOS)

    img_array = np.array(img).astype("float32") / 255.0
    img_array = img_array[..., np.newaxis]    # (28, 28, 1)
    img_array = np.expand_dims(img_array, 0)  # (1, 28, 28, 1)

    print("CNN input shape:", img_array.shape,
          "| min:", img_array.min(), "| max:", img_array.max())
    return img_array


# ===== ROUTES =====
@app.route("/")
def home():
    return render_template("home.html")

@app.route('/demo')
def write_demo():
    return render_template('write.html')

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "No image data provided"}), 400

    selected_model = data.get("model", "svm")
    img = decode_image(data["image"])

    probabilities = None

    if selected_model == "svm":
        features = preprocess_svm(img)
        probabilities = svm_model.predict_proba(features)[0]

    elif selected_model == "knn":
        features = preprocess_knn(img)
        features_pca = knn_pca.transform(features)
        probabilities = knn_model.predict_proba(features_pca)[0]

    elif selected_model == "cnn":
        features = preprocess_cnn(img)
        output = cnn_model.predict(features)
        probabilities = output[0]

    else:
        return jsonify({"error": f"Unknown model: {selected_model}"}), 400

    top3_indices = np.argsort(probabilities)[-3:][::-1]

    top3_predictions = []
    for idx in top3_indices:
        if idx == 48:
            continue
        label_text = HIRA_LABELS.get(idx, f"Unknown ({idx})")
        confidence = float(probabilities[idx]) * 100
        top3_predictions.append({
            "prediction": int(idx),
            "label": label_text,
            "confidence": round(confidence, 2)
        })

    print(f"[{selected_model.upper()}] Top 3 Predictions: {top3_predictions}")

    return jsonify({
        "predictions": top3_predictions,
        "model": selected_model
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=True)