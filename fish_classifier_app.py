
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import pickle
import json
import os
import plotly.graph_objects as go
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Fish Species Classifier",
    page_icon="🐟",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 15px;
        border: 2px solid #dee2e6;
        text-align: center;
    }
    .confidence-high { color: #28a745; font-weight: bold; }
    .confidence-medium { color: #ffc107; font-weight: bold; }
    .confidence-low { color: #dc3545; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_metadata():
    """Load the trained model and metadata"""
    try:
        # Load metadata
        with open('saved_models/model_metadata.json', 'r') as f:
            metadata = json.load(f)

        # Load class labels
        with open('saved_models/class_labels.pkl', 'rb') as f:
            class_labels = pickle.load(f)

        # Load model
        model_path = f"saved_models/{metadata['model_name']}_final.h5"
        model = load_model(model_path)

        return model, class_labels, metadata
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None

def preprocess_image(image, target_size=(224, 224)):
    """Preprocess image for prediction"""
    if image.mode != 'RGB':
        image = image.convert('RGB')

    image = image.resize(target_size)
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def predict_fish(model, image, class_labels):
    """Predict fish species"""
    processed_image = preprocess_image(image)
    predictions = model.predict(processed_image)

    predicted_idx = np.argmax(predictions[0])
    confidence = float(predictions[0][predicted_idx])
    predicted_class = class_labels[predicted_idx]

    return predicted_class, confidence, predictions[0]

def main():
    st.markdown('<h1 class="main-header">🐟 Fish Species Classifier</h1>', 
                unsafe_allow_html=True)

    # Load model
    model, class_labels, metadata = load_model_and_metadata()

    if model is None:
        st.error("Model not found! Please ensure model files are in saved_models directory.")
        return

    # Sidebar info
    with st.sidebar:
        st.header("📊 Model Info")
        if metadata:
            st.metric("Model", metadata['model_name'])
            st.metric("Accuracy", f"{metadata['test_accuracy']:.1%}")
            st.metric("Classes", metadata['num_classes'])

    # Main interface
    st.header("Upload Fish Image")
    uploaded_file = st.file_uploader(
        "Choose an image file", 
        type=['jpg', 'jpeg', 'png'],
        help="Upload a clear image of a fish"
    )

    if uploaded_file is not None:
        col1, col2 = st.columns([1, 2])

        with col1:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)

        with col2:
            with st.spinner('Analyzing image...'):
                predicted_class, confidence, all_predictions = predict_fish(
                    model, image, class_labels
                )

            # Display prediction
            confidence_class = ("confidence-high" if confidence >= 0.8 
                              else "confidence-medium" if confidence >= 0.5 
                              else "confidence-low")

            st.markdown(f"""
            <div class="prediction-box">
                <h2>🐟 Predicted Species</h2>
                <h1 style="color: #1f77b4;">{predicted_class}</h1>
                <h3>Confidence: <span class="{confidence_class}">{confidence:.1%}</span></h3>
            </div>
            """, unsafe_allow_html=True)

            # Confidence chart
            if len(class_labels) <= 20:  # Only show if not too many classes
                top_5_idx = np.argsort(all_predictions)[-5:][::-1]
                top_5_classes = [class_labels[i] for i in top_5_idx]
                top_5_conf = [all_predictions[i] * 100 for i in top_5_idx]

                fig = px.bar(
                    x=top_5_conf, y=top_5_classes, orientation='h',
                    title='Top 5 Predictions',
                    labels={'x': 'Confidence (%)', 'y': 'Species'}
                )
                st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()
