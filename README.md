# Chest X-ray Pneumonia Screening (Streamlit)

Upload a chest X-ray (DICOM, PNG or JPG) and the app returns the predicted class and the probability of pneumonia.
Model: ImageNet-pre-trained ResNet18, last block fine-tuned with a deeper head, trained on the RSNA Pneumonia Detection Challenge subset (128x128 grayscale).
Educational demo only; not a medical device.

## Files
- `app.py` - Streamlit front end
- `model_def.py` - model definition and image loading shared with the training notebook
- `best_model.pt`, `model_meta.json` - serialized weights and settings
- `requirements.txt`, `Dockerfile` - dependencies and container

## Run locally
```
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
streamlit run app.py
```

## Run with Docker
```
docker build -t pneumonia-app .
docker run -p 8501:8501 pneumonia-app
```
Open http://localhost:8501

## Run in GitHub Codespaces
Open the repository in a Codespace, run the two local commands above (or the Docker commands), then open the forwarded port 8501 from the Ports tab.
