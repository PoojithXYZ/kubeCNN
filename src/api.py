from fastapi import FastAPI, UploadFile, File
from PIL import Image, ImageOps, ImageStat
from numpy import save
from torchvision import transforms
import torch

from src.model import DigitClassifier

app = FastAPI()

device = "cpu"

model = DigitClassifier()
model.load_state_dict(torch.load("model.pth", map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])

@app.get("/")
def root():
    return {"status": "ok"}

from torchvision.utils import save_image

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    pil_image = Image.open(file.file)
    pil_image = pil_image.convert("L")
    mean_brightness = ImageStat.Stat(pil_image).mean[0]
    if mean_brightness > 127:
        pil_image = ImageOps.invert(pil_image)
    
    image = transform(pil_image)
    image = image.unsqueeze(0)
    save_image(image, "mnist.png")
    with torch.no_grad():
        prediction = model(image)
        prediction = prediction.argmax(dim=1).item()
    return {"digit": prediction}

