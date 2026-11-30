import streamlit as st
import torch
from torchvision import models
from PIL import Image
import pandas as pd

# Step 1: Page title and layout
st.set_page_config(page_title="Image Classifier (ResNet18)", layout="centered")
st.title("Image Classification with ResNet18")
st.write("Upload an image and the model will predict what is in it.")

# Step 3: Use CPU only
device = torch.device("cpu")


# Step 4: Load pre-trained ResNet18 and set to evaluation mode
@st.cache_resource
def load_model():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.to(device)
    model.eval()
    return model, weights


model, weights = load_model()

# Step 5: Preprocessing recommended for the ResNet18 weights
preprocess = weights.transforms()
class_names = weights.meta["categories"]

# Step 6: Upload image
uploaded_file = st.file_uploader("Choose an image (JPG or PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Show the image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Step 7: Convert to tensor and run inference without gradient
    input_tensor = preprocess(image)          # shape: [3, 224, 224]
    input_batch = input_tensor.unsqueeze(0)   # shape: [1, 3, 224, 224]
    input_batch = input_batch.to(device)

    with torch.no_grad():
        output = model(input_batch)           # raw scores (logits)

    # Step 8: Softmax and top-5 predictions
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top5_prob, top5_idx = torch.topk(probabilities, 5)

    results = []
    for i in range(5):
        results.append({
            "Class": class_names[top5_idx[i].item()],
            "Probability": top5_prob[i].item(),
        })
    df = pd.DataFrame(results)

    st.subheader("Top-5 Predictions")
    df_display = df.copy()
    df_display["Probability"] = (df_display["Probability"] * 100).round(2).astype(str) + " %"
    st.table(df_display)

    # Step 9: Bar chart of probabilities
    st.subheader("Prediction Probabilities")
    st.bar_chart(df.set_index("Class")["Probability"])

    # Step 10: Short explanation of the process
    with st.expander("Process path (how the system works)"):
        st.write("""
        1. The image is uploaded and converted to RGB.
        2. It is resized (256), center-cropped (224x224) and normalized using ImageNet mean and std.
        3. The image becomes a tensor of shape [1, 3, 224, 224] (batch, channels, height, width).
        4. The pre-trained ResNet18 (18 layers, trained on ImageNet with 1000 classes) runs on CPU in eval mode.
        5. torch.no_grad() is used because we only predict, not train.
        6. Softmax converts the 1000 output scores into probabilities that add up to 1.
        7. The 5 highest probabilities are shown as a table and a bar chart.
        """)
else:
    st.info("Please upload an image to start.")
