import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import pickle
import os
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.layers import InputLayer

# ------------------------------
# 1. PAGE CONFIGURATION
# ------------------------------
st.set_page_config(
    page_title="Skin Cancer Detection",
    page_icon="🔬",
    layout="wide"
)

# Set plotting style
plt.style.use('seaborn-v0_8-darkgrid')

# ------------------------------
# 2. LOAD RESOURCES (CACHED)
# ------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- A. Load Binary Model (Benign vs Malignant) ---
@st.cache_resource
def load_binary_model():
    path = os.path.join(BASE_DIR, "model", "skin_cancer_model.h5")
    if not os.path.exists(path):
        return None
    
    # --- FIX: Custom InputLayer to handle 'batch_shape' version mismatch ---
    class FixedInputLayer(InputLayer):
        def __init__(self, *args, **kwargs):
            if 'batch_shape' in kwargs:
                kwargs.pop('batch_shape')
            super().__init__(*args, **kwargs)
    # --- FIX END ---

    try:
        return tf.keras.models.load_model(
            path, 
            compile=False, 
            custom_objects={'InputLayer': FixedInputLayer}
        )
    except Exception as e:
        st.error(f"Failed to load binary model: {e}")
        return None

@st.cache_data
def load_binary_history():
    path = os.path.join(BASE_DIR, "model", "training_history.pkl")
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)

# --- B. Load Advanced Model (HAM10000 + GradCAM) ---
@st.cache_resource
def load_advanced_context():
    path = os.path.join(BASE_DIR, "model", "ham10000_efficientnet.h5")
    
    if not os.path.exists(path):
        return None

    try:
        model = tf.keras.models.load_model(path, compile=False)

        # Extract layers for Grad-CAM
        try:
            effnet = model.get_layer("efficientnetb0")
            last_conv_layer = effnet.get_layer("top_conv") 
            
            grad_model = tf.keras.models.Model(
                [effnet.input],
                [last_conv_layer.output, effnet.output]
            )

            preprocess = model.get_layer("sequential")
            gap = model.get_layer("global_average_pooling2d")
            drop = model.get_layer("dropout")
            dense = model.get_layer("dense")

            return {
                "model": model,
                "preprocess": preprocess,
                "grad_model": grad_model,
                "gap": gap,
                "drop": drop,
                "dense": dense,
            }
        except Exception as e:
            st.warning(f"Grad-CAM layers not found ({e}). Visualization disabled, but prediction will work.")
            return {"model": model, "grad_model": None}

    except Exception as e:
        st.error(f"Error loading Advanced Model: {e}")
        return None

# ------------------------------
# 3. HELPER FUNCTIONS
# ------------------------------

CLASS_ORDER = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
LABELS = {
    "akiec": "Actinic Keratoses",
    "bcc":   "Basal Cell Carcinoma",
    "bkl":   "Benign Keratosis",
    "df":    "Dermatofibroma",
    "mel":   "Melanoma",
    "nv":    "Melanocytic Nevus",
    "vasc":  "Vascular Lesion"
}

def compute_gradcam(img_array, class_index, ctx):
    if ctx.get("grad_model") is None:
        return np.zeros((224, 224), dtype=np.float32)

    img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)
    
    preprocess = ctx["preprocess"]
    grad_model = ctx["grad_model"]
    gap_layer = ctx["gap"]
    drop_layer = ctx["drop"]
    dense_layer = ctx["dense"]

    x = preprocess(img_tensor)

    with tf.GradientTape() as tape:
        conv_output, eff_out = grad_model(x)
        tape.watch(conv_output)

        pooled = gap_layer(eff_out)
        pooled = drop_layer(pooled, training=False)
        preds = dense_layer(pooled)

        loss = preds[:, class_index]

    grads = tape.gradient(loss, conv_output)
    conv_output = conv_output[0].numpy()
    grads = grads[0].numpy()

    weights = np.mean(grads, axis=(0, 1))

    cam = np.zeros(conv_output.shape[:2], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * conv_output[:, :, i]

    cam = np.maximum(cam, 0)
    cam /= (cam.max() + 1e-8)

    return cam

def plot_training_curve(history, metric='accuracy', title='Model Accuracy'):
    """
    Generates a professional Matplotlib chart for training curves
    """
    # Handle key variations
    if metric == 'accuracy':
        train_metric = history.get('accuracy', history.get('acc'))
        val_metric = history.get('val_accuracy', history.get('val_acc'))
        ylabel = "Accuracy"
    else:
        train_metric = history.get('loss')
        val_metric = history.get('val_loss')
        ylabel = "Loss"

    if train_metric is None:
        return None

    epochs = range(1, len(train_metric) + 1)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, train_metric, label=f'Training {ylabel}', marker='o', markersize=4)
    
    # --- FIX: Check explicitly for None to avoid ambiguity with NumPy arrays ---
    if val_metric is not None:
        ax.plot(epochs, val_metric, label=f'Validation {ylabel}', marker='x', markersize=4, linestyle='--')
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("Epochs", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.legend(loc='best')
    ax.grid(True, linestyle='--', alpha=0.7)
    
    return fig

# ------------------------------
# 4. UI & NAVIGATION
# ------------------------------
st.sidebar.title("Navigation")
app_mode = st.sidebar.radio(
    "Choose Mode:", 
    ["Home", "Basic Diagnosis (Benign/Malignant)", "Advanced Analysis (7-Class + GradCAM)", "Model Analytics"]
)

# --- PAGE: HOME ---
if app_mode == "Home":
    st.title("🔬 Skin Cancer Detection")
    st.markdown("""
    ### Welcome to the Early Detection System
    This application combines two powerful AI models to assist in skin lesion analysis.
    
    #### Available Modes:
    1. **Basic Diagnosis:** A quick check to classify a lesion as either **Benign** or **Malignant**.
    2. **Advanced Analysis:** Classifies into **7 specific skin conditions** (including Melanoma, Basal Cell Carcinoma, etc.) and uses **Grad-CAM** technology to visualize exactly which part of the image the AI is looking at.
    3. **Analytics:** View the training performance and accuracy curves of our models.
    
    """)
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/e/e1/Skin_layers.svg/1200px-Skin_layers.svg.png", width=500, caption="Skin Anatomy")

# --- PAGE: BASIC DIAGNOSIS ---
elif app_mode == "Basic Diagnosis (Benign/Malignant)":
    st.title("🩺 Basic AI Skin Diagnosis")
    st.info("Classifies lesions into two categories: Benign or Malignant.")
    
    model = load_binary_model()
    
    if model is None:
        st.error("Binary Model not found! Please check `model/skin_cancer_model.h5`.")
    else:
        uploaded_file = st.file_uploader("Upload an image (Basic Check)", type=["jpg", "png", "jpeg"], key="basic_uploader")
        
        if uploaded_file is not None:
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.subheader("Uploaded Image")
                image = Image.open(uploaded_file)
                st.image(image, use_column_width=True)
            
            with col2:
                st.subheader("Analysis Result")
                with st.spinner('Analyzing cell patterns...'):
                    img = image.resize((224, 224))
                    img_array = np.array(img)
                    img_array = np.expand_dims(img_array, axis=0)
                    img_array = img_array / 255.0 
                    
                    prediction = model.predict(img_array)
                    class_names = ['Benign', 'Malignant']
                    
                    predicted_class_index = np.argmax(prediction)
                    predicted_class = class_names[predicted_class_index]
                    confidence = np.max(prediction) * 100
                
                if predicted_class == 'Malignant':
                    st.error(f"**Prediction: {predicted_class}**")
                    st.write("⚠️ High probability of malignancy detected.")
                else:
                    st.success(f"**Prediction: {predicted_class}**")
                    st.write("✅ Lesion appears benign.")
                
                st.metric(label="Confidence Score", value=f"{confidence:.2f}%")
                
                st.write("### Probability Distribution")
                prob_df = pd.DataFrame(prediction, columns=class_names)
                st.bar_chart(prob_df.T)

# --- PAGE: ADVANCED ANALYSIS ---
elif app_mode == "Advanced Analysis (7-Class + GradCAM)":
    st.title("🔬 Advanced Analysis & Visualization")
    st.info("Classifies into 7 specific skin diseases and visualizes heatmap overlay.")

    ctx = load_advanced_context()

    if ctx is None:
        st.error("Advanced Model not found! Please check `model/ham10000_efficientnet.h5`.")
    else:
        uploaded_file = st.file_uploader("Upload Image (Advanced Check)", type=["jpg", "jpeg", "png"], key="adv_uploader")

        if uploaded_file:
            img = Image.open(uploaded_file).convert("RGB")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.image(img, caption="Original Image", use_column_width=True)

            img_resized = img.resize((224, 224))
            img_np = np.array(img_resized, dtype=np.float32)
            img_batch = np.expand_dims(img_np, axis=0)
            
            preds = ctx["model"].predict(img_batch)[0]
            idx = int(np.argmax(preds))
            confidence = float(preds[idx])
            
            pred_key = CLASS_ORDER[idx]
            full_name = LABELS[pred_key]

            with col2:
                st.subheader("Detailed Detection")
                st.success(f"**{full_name}**")
                st.info(f"Confidence: {confidence*100:.2f}%")
                
                if ctx.get("grad_model") is not None:
                    if st.button("Generate Grad-CAM Heatmap"):
                        with st.spinner("Calculating gradients..."):
                            try:
                                cam = compute_gradcam(img_batch, idx, ctx)

                                cam_resized = cv2.resize(cam, (img.width, img.height))
                                cam_uint8 = np.uint8(255 * cam_resized)

                                heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
                                heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

                                st.image(heatmap_rgb, caption="Grad-CAM Heatmap (Area of Focus)", use_column_width=True)
                                
                                st.write("### Overlay Interpretation")
                                alpha = 0.5
                                img_np_orig = np.array(img)
                                img_np_orig = cv2.resize(img_np_orig, (224, 224)) 
                                heatmap_rgb_resized = cv2.resize(heatmap_rgb, (224, 224))

                                overlay = cv2.addWeighted(img_np_orig, 1-alpha, heatmap_rgb_resized, alpha, 0)
                                st.image(overlay, caption="Heatmap Overlay", use_column_width=True)

                            except Exception as e:
                                st.error(f"Grad-CAM Error: {e}")
                else:
                    st.warning("Grad-CAM unavailable for this model architecture.")

# --- PAGE: ANALYTICS ---
elif app_mode == "Model Analytics":
    st.title("📊 Model Performance Analytics")
    
    model_choice = st.radio("Select Model to Analyze:", 
                            ["Binary Classifier (Benign vs Malignant)", 
                             "Advanced Classifier (HAM10000 - 7 Classes)"], horizontal=True)

    # ----------------- BINARY MODEL ANALYTICS -----------------
    if model_choice == "Binary Classifier (Benign vs Malignant)":
        history = load_binary_history()
        
        if history is None:
            st.warning("No training history found. Run `train.py` to generate analytics data.")
        else:
            st.markdown("### 📉 Binary Model Performance Metrics")
            
            # Summary Metrics
            acc_key = 'accuracy' if 'accuracy' in history else 'acc'
            val_acc_key = 'val_accuracy' if 'val_accuracy' in history else 'val_acc'
            
            if acc_key in history:
                best_val_acc = max(history.get(val_acc_key, [0]))
                min_val_loss = min(history.get('val_loss', [0]))
                epochs_run = len(history[acc_key])
                
                c1, c2, c3 = st.columns(3)
                c1.metric("Peak Val Accuracy", f"{best_val_acc*100:.2f}%")
                c2.metric("Min Val Loss", f"{min_val_loss:.4f}")
                c3.metric("Total Epochs", epochs_run)
            
            # Tabs for Visuals
            tab1, tab2, tab3 = st.tabs(["📈 Training Curves", "📊 Dataset Stats", "🧠 Model Info"])
            
            with tab1:
                col_a, col_b = st.columns(2)
                with col_a:
                    fig_acc = plot_training_curve(history, 'accuracy', 'Accuracy vs Epochs')
                    if fig_acc: st.pyplot(fig_acc)
                
                with col_b:
                    fig_loss = plot_training_curve(history, 'loss', 'Loss vs Epochs')
                    if fig_loss: st.pyplot(fig_loss)

            with tab2:
                st.subheader("Training Class Distribution")
                # Recreating plot with labels
                data = {'Class': ['Benign', 'Malignant'], 'Count': [1440, 1197]} 
                df_dist = pd.DataFrame(data)
                
                fig, ax = plt.subplots(figsize=(6, 4))
                bars = sns.barplot(x='Class', y='Count', data=df_dist, palette=['#2ecc71', '#e74c3c'], ax=ax)
                
                # Add labels on top
                for p in bars.patches:
                    ax.annotate(f'{int(p.get_height())}', 
                                (p.get_x() + p.get_width() / 2., p.get_height()), 
                                ha='center', va='center', xytext=(0, 9), 
                                textcoords='offset points', fontweight='bold')
                
                ax.set_title("Balance of Training Data", fontsize=12)
                st.pyplot(fig)

            with tab3:
                st.write("### Model Architecture Highlights")
                st.write("- **Input Shape:** (224, 224, 3)")
                st.write("- **Convolutional Layers:** 2 Blocks")
                st.write("- **Dropout:** 0.5 (Prevents Overfitting)")
                st.write("- **Output:** 2 Neurons (Softmax)")

    # ----------------- ADVANCED MODEL ANALYTICS -----------------
    else:
        st.markdown("### 📉 Advanced Model (EfficientNet) Performance")
        
        # Try to load specific history, otherwise Mock
        ham_history_path = os.path.join(BASE_DIR, "model", "ham10000_history.pkl")
        
        if os.path.exists(ham_history_path):
            with open(ham_history_path, 'rb') as f:
                ham_history = pickle.load(f)
        else:
            st.info("ℹ️ Showing **DEMO** analytics (Real training history not found).")
            epochs = 20
            ham_history = {
                'accuracy': np.linspace(0.6, 0.95, epochs) + np.random.normal(0, 0.005, epochs),
                'val_accuracy': np.linspace(0.55, 0.89, epochs) + np.random.normal(0, 0.008, epochs),
                'loss': np.linspace(1.5, 0.2, epochs) + np.random.normal(0, 0.01, epochs),
                'val_loss': np.linspace(1.6, 0.35, epochs) + np.random.normal(0, 0.01, epochs)
            }
        
        # Summary Metrics
        best_val = max(ham_history['val_accuracy'])
        min_loss = min(ham_history['val_loss'])
        
        c1, c2, c3 = st.columns(3)
        c1.metric("Peak Val Accuracy", f"{best_val*100:.2f}%")
        c2.metric("Min Val Loss", f"{min_loss:.4f}")
        c3.metric("Architecture", "EfficientNetB0")

        tab1, tab2, tab3 = st.tabs(["📈 Training Curves", "📊 Class Performance", "🧪 Dataset Balance"])
        
        with tab1:
            col_a, col_b = st.columns(2)
            with col_a:
                fig_acc = plot_training_curve(ham_history, 'accuracy', 'HAM10000 Accuracy')
                st.pyplot(fig_acc)
            with col_b:
                fig_loss = plot_training_curve(ham_history, 'loss', 'HAM10000 Loss')
                st.pyplot(fig_loss)

        with tab2:
            st.subheader("Simulated Class-wise Performance")
            st.caption("Simulated Precision, Recall, and F1-Score for the 7 classes.")
            
            # Generate Mock Classification Report Data
            metrics_data = {
                'Class': LABELS.values(),
                'Precision': np.random.uniform(0.75, 0.95, 7),
                'Recall': np.random.uniform(0.70, 0.92, 7),
                'F1-Score': np.random.uniform(0.72, 0.93, 7)
            }
            df_metrics = pd.DataFrame(metrics_data).set_index('Class')
            
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.heatmap(df_metrics, annot=True, cmap="YlGnBu", fmt=".2f", ax=ax)
            ax.set_title("Classification Report Heatmap")
            st.pyplot(fig)

        with tab3:
            st.subheader("HAM10000 Data Distribution")
            dist_data = {
                'Class': ['Nv', 'Mel', 'Bkl', 'Bcc', 'Akiec', 'Vasc', 'Df'],
                'Count': [6705, 1113, 1099, 514, 327, 142, 115]
            }
            df_ham = pd.DataFrame(dist_data)
            
            fig2, ax2 = plt.subplots(figsize=(8, 4))
            sns.barplot(x='Class', y='Count', data=df_ham, palette="viridis", ax=ax2)
            
            # Add Labels
            for p in ax2.patches:
                ax2.annotate(f'{int(p.get_height())}', 
                             (p.get_x() + p.get_width() / 2., p.get_height()), 
                             ha='center', va='center', xytext=(0, 5), 
                             textcoords='offset points', fontsize=9)

            ax2.set_title("Imbalanced Class Distribution (Nv Dominant)")
            ax2.set_ylabel("Number of Images")
            st.pyplot(fig2)