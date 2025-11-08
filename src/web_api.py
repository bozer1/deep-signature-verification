# src/web_api.py
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import cv2, os
from model import SiameseNetwork

# Flask setup
app = Flask(__name__, static_folder="static")
CORS(app)

# Model yükle
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SiameseNetwork().to(device)
model.load_state_dict(torch.load("signature_model.pth", map_location="cpu"))
model.eval()

transform = T.Compose([
    T.ToTensor(),
    T.Resize((155, 220)),
])

def verify_signatures(path1, path2, threshold=0.4):
    img1 = cv2.imread(path1, cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(path2, cv2.IMREAD_GRAYSCALE)

    if img1 is None or img2 is None:
        return {"error": "Görseller okunamadı."}

    img1, img2 = transform(img1).unsqueeze(0).to(device), transform(img2).unsqueeze(0).to(device)

    with torch.no_grad():
        out1, out2 = model(img1, img2)
        distance = F.pairwise_distance(out1, out2).item()

    result = "Benzer" if distance < threshold else "Farklı"
    return {"distance": round(distance, 3), "result": result}

# --- API endpoint ---
@app.route("/verify", methods=["POST"])
def verify():
    if "img1" not in request.files or "img2" not in request.files:
        return jsonify({"error": "İki dosya yüklenmeli."}), 400

    img1 = request.files["img1"]
    img2 = request.files["img2"]

    os.makedirs("uploads", exist_ok=True)
    path1 = os.path.join("uploads", img1.filename)
    path2 = os.path.join("uploads", img2.filename)
    img1.save(path1)
    img2.save(path2)

    result = verify_signatures(path1, path2)
    return jsonify(result)

# --- Arayüzü aç ---
@app.route("/")
def index():
    return send_from_directory("../static", "index.html")

if __name__ == "__main__":
    app.run(debug=True)
