"""
Planets & Moons Classification – Interactive Demo
===================================================
Uses the trained Custom CNN and VGG16 models to classify
uploaded planet/moon images with Grad-CAM visualization.

Requirements:
    pip install gradio tensorflow numpy matplotlib pillow

Usage:
    python app.py
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg16_preprocess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as mpl_cm
import gradio as gr
from PIL import Image
import io
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# CONFIG
# ==============================================================================

IMG_SIZE = 128

CNN_MODEL_PATH = "best_cnn.keras"
VGG_MODEL_PATH = "best_vgg16_finetuned.keras"

# ==============================================================================
# LOAD MODELS
# ==============================================================================

print("Loading models...")

cnn_model = None
vgg_model = None

if os.path.exists(CNN_MODEL_PATH):
    cnn_model = keras.models.load_model(CNN_MODEL_PATH)
    print(f"  Custom CNN loaded from {CNN_MODEL_PATH}")
else:
    print(f"  [WARNING] {CNN_MODEL_PATH} not found!")

if os.path.exists(VGG_MODEL_PATH):
    vgg_model = keras.models.load_model(VGG_MODEL_PATH)
    print(f"  VGG16 model loaded from {VGG_MODEL_PATH}")
else:
    print(f"  [WARNING] {VGG_MODEL_PATH} not found!")

import json
with open("class_names.json") as f:
    CLASS_NAMES = json.load(f)

# ==============================================================================
# GRAD-CAM
# ==============================================================================

def compute_gradcam(model, img_array, last_conv_layer_name):
    """Compute Grad-CAM heatmap for the top predicted class."""
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array, training=False)
        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), int(pred_index), predictions[0].numpy()


def create_gradcam_overlay(original_img, heatmap, alpha=0.4):
    """Overlay Grad-CAM heatmap on the original image."""
    heatmap_resized = np.array(
        Image.fromarray(np.uint8(255 * heatmap)).resize(
            (original_img.shape[1], original_img.shape[0]),
            Image.BILINEAR
        )
    ) / 255.0

    colormap = mpl_cm.jet(np.uint8(255 * heatmap_resized))[:, :, :3]
    overlay = np.clip(colormap * alpha + original_img, 0, 1)
    return overlay


def create_result_figure(original_img, overlay_cnn, overlay_vgg,
                         pred_cnn, conf_cnn, pred_vgg, conf_vgg,
                         top5_cnn, top5_vgg):
    """Create a comprehensive result figure."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Row 1: Custom CNN
    axes[0, 0].imshow(original_img)
    axes[0, 0].set_title("Original Image", fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')

    if overlay_cnn is not None:
        axes[0, 1].imshow(overlay_cnn)
        axes[0, 1].set_title(f"CNN Grad-CAM\nPrediction: {pred_cnn}", fontsize=11, fontweight='bold')
        axes[0, 1].axis('off')

        # Top-5 bar chart for CNN
        names_cnn = [x[0] for x in top5_cnn]
        scores_cnn = [x[1] for x in top5_cnn]
        colors_cnn = ['#2196F3' if i > 0 else '#FF5722' for i in range(len(names_cnn))]
        axes[0, 2].barh(names_cnn[::-1], scores_cnn[::-1], color=colors_cnn[::-1])
        axes[0, 2].set_xlim(0, 1)
        axes[0, 2].set_title(f"CNN Top-5 ({conf_cnn:.1%})", fontsize=11, fontweight='bold')
        axes[0, 2].tick_params(labelsize=9)
        for i, v in enumerate(scores_cnn[::-1]):
            axes[0, 2].text(v + 0.01, i, f"{v:.1%}", va='center', fontsize=9)
    else:
        axes[0, 1].text(0.5, 0.5, "CNN model\nnot loaded", ha='center', va='center',
                         fontsize=14, transform=axes[0, 1].transAxes)
        axes[0, 1].axis('off')
        axes[0, 2].axis('off')

    # Row 2: VGG16
    axes[1, 0].imshow(original_img)
    axes[1, 0].set_title("Original Image", fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')

    if overlay_vgg is not None:
        axes[1, 1].imshow(overlay_vgg)
        axes[1, 1].set_title(f"VGG16 Grad-CAM\nPrediction: {pred_vgg}", fontsize=11, fontweight='bold')
        axes[1, 1].axis('off')

        # Top-5 bar chart for VGG16
        names_vgg = [x[0] for x in top5_vgg]
        scores_vgg = [x[1] for x in top5_vgg]
        colors_vgg = ['#2196F3' if i > 0 else '#4CAF50' for i in range(len(names_vgg))]
        axes[1, 2].barh(names_vgg[::-1], scores_vgg[::-1], color=colors_vgg[::-1])
        axes[1, 2].set_xlim(0, 1)
        axes[1, 2].set_title(f"VGG16 Top-5 ({conf_vgg:.1%})", fontsize=11, fontweight='bold')
        axes[1, 2].tick_params(labelsize=9)
        for i, v in enumerate(scores_vgg[::-1]):
            axes[1, 2].text(v + 0.01, i, f"{v:.1%}", va='center', fontsize=9)
    else:
        axes[1, 1].text(0.5, 0.5, "VGG16 model\nnot loaded", ha='center', va='center',
                         fontsize=14, transform=axes[1, 1].transAxes)
        axes[1, 1].axis('off')
        axes[1, 2].axis('off')

    plt.suptitle("Planets & Moons Classification with Grad-CAM",
                  fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()

    # Save to buffer
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    result_img = Image.open(buf)
    plt.close(fig)
    return result_img


# ==============================================================================
# PREDICTION FUNCTION
# ==============================================================================

def predict(image):
    """Main prediction function called by Gradio."""
    if image is None:
        return None, "Please upload an image."

    # Preprocess
    img = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = img_to_array(img) / 255.0
    original_display = img_array.copy()

    # --- Custom CNN ---
    overlay_cnn = None
    pred_cnn_name = "N/A"
    conf_cnn = 0.0
    top5_cnn = []

    if cnn_model is not None:
        cnn_input = np.expand_dims(img_array, axis=0)
        try:
            heatmap_cnn, pred_idx_cnn, probs_cnn = compute_gradcam(
                cnn_model, cnn_input, 'last_conv_act'
            )
            overlay_cnn = create_gradcam_overlay(original_display, heatmap_cnn)
            pred_cnn_name = CLASS_NAMES[pred_idx_cnn]
            conf_cnn = probs_cnn[pred_idx_cnn]
            top5_idx_cnn = np.argsort(probs_cnn)[-5:][::-1]
            top5_cnn = [(CLASS_NAMES[i], float(probs_cnn[i])) for i in top5_idx_cnn]
        except Exception as e:
            print(f"CNN Grad-CAM error: {e}")
            # Fallback: just predict without Grad-CAM
            probs_cnn = cnn_model.predict(cnn_input, verbose=0)[0]
            pred_idx_cnn = np.argmax(probs_cnn)
            pred_cnn_name = CLASS_NAMES[pred_idx_cnn]
            conf_cnn = probs_cnn[pred_idx_cnn]
            top5_idx_cnn = np.argsort(probs_cnn)[-5:][::-1]
            top5_cnn = [(CLASS_NAMES[i], float(probs_cnn[i])) for i in top5_idx_cnn]

    # --- VGG16 ---
    overlay_vgg = None
    pred_vgg_name = "N/A"
    conf_vgg = 0.0
    top5_vgg = []

    if vgg_model is not None:
        vgg_raw = img_to_array(img.resize((IMG_SIZE, IMG_SIZE)))
        vgg_input = np.expand_dims(vgg16_preprocess(vgg_raw.copy()), axis=0)
        try:
            # Find VGG16 base layer for Grad-CAM
            base_layer = vgg_model.get_layer('vgg16')
            gradcam_layer = base_layer.get_layer('block5_conv3').name

            # Build grad model for VGG16
            vgg_grad_model = tf.keras.models.Model(
                inputs=vgg_model.inputs,
                outputs=[base_layer.get_layer('block5_conv3').output, vgg_model.output]
            )

            with tf.GradientTape() as tape:
                conv_out, preds = vgg_grad_model(vgg_input, training=False)
                pred_idx_vgg = tf.argmax(preds[0])
                class_ch = preds[:, pred_idx_vgg]

            grads = tape.gradient(class_ch, conv_out)
            pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
            heatmap_vgg = conv_out[0] @ pooled[..., tf.newaxis]
            heatmap_vgg = tf.squeeze(heatmap_vgg)
            heatmap_vgg = tf.maximum(heatmap_vgg, 0)
            heatmap_vgg = (heatmap_vgg / (tf.reduce_max(heatmap_vgg) + 1e-8)).numpy()

            overlay_vgg = create_gradcam_overlay(original_display, heatmap_vgg)
            probs_vgg = preds[0].numpy()
            pred_idx_vgg = int(pred_idx_vgg)
            pred_vgg_name = CLASS_NAMES[pred_idx_vgg]
            conf_vgg = probs_vgg[pred_idx_vgg]
            top5_idx_vgg = np.argsort(probs_vgg)[-5:][::-1]
            top5_vgg = [(CLASS_NAMES[i], float(probs_vgg[i])) for i in top5_idx_vgg]
        except Exception as e:
            print(f"VGG16 Grad-CAM error: {e}")
            probs_vgg = vgg_model.predict(vgg_input, verbose=0)[0]
            pred_idx_vgg = np.argmax(probs_vgg)
            pred_vgg_name = CLASS_NAMES[pred_idx_vgg]
            conf_vgg = probs_vgg[pred_idx_vgg]
            top5_idx_vgg = np.argsort(probs_vgg)[-5:][::-1]
            top5_vgg = [(CLASS_NAMES[i], float(probs_vgg[i])) for i in top5_idx_vgg]

    # Create result figure
    result_image = create_result_figure(
        original_display, overlay_cnn, overlay_vgg,
        pred_cnn_name, conf_cnn, pred_vgg_name, conf_vgg,
        top5_cnn, top5_vgg
    )

    # Build summary text
    summary = "═" * 50 + "\n"
    summary += "  CLASSIFICATION RESULTS\n"
    summary += "═" * 50 + "\n\n"

    if cnn_model is not None:
        summary += f"  🔬 Custom CNN\n"
        summary += f"     Prediction : {pred_cnn_name}\n"
        summary += f"     Confidence : {conf_cnn:.1%}\n\n"
        summary += f"     Top-5 Predictions:\n"
        for i, (name, score) in enumerate(top5_cnn, 1):
            bar = "█" * int(score * 20)
            summary += f"       {i}. {name:<12} {score:>6.1%}  {bar}\n"
        summary += "\n"

    if vgg_model is not None:
        summary += f"  🚀 VGG16 Transfer Learning\n"
        summary += f"     Prediction : {pred_vgg_name}\n"
        summary += f"     Confidence : {conf_vgg:.1%}\n\n"
        summary += f"     Top-5 Predictions:\n"
        for i, (name, score) in enumerate(top5_vgg, 1):
            bar = "█" * int(score * 20)
            summary += f"       {i}. {name:<12} {score:>6.1%}  {bar}\n"
        summary += "\n"

    if cnn_model is not None and vgg_model is not None:
        summary += "─" * 50 + "\n"
        if pred_cnn_name == pred_vgg_name:
            summary += f"  ✅ Both models agree: {pred_cnn_name}\n"
        else:
            summary += f"  ⚠️  Models disagree!\n"
            summary += f"     CNN  → {pred_cnn_name} ({conf_cnn:.1%})\n"
            summary += f"     VGG16 → {pred_vgg_name} ({conf_vgg:.1%})\n"

    return result_image, summary


# ==============================================================================
# GRADIO INTERFACE
# ==============================================================================

# Sample images from dataset (if available)
examples = []
DATASET_DIR = "./dataset/Planets_Moons_Data/Planets and Moons"
if os.path.exists(DATASET_DIR):
    for cls in sorted(os.listdir(DATASET_DIR)):
        cls_dir = os.path.join(DATASET_DIR, cls)
        if os.path.isdir(cls_dir):
            imgs = [f for f in os.listdir(cls_dir)
                    if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
            if imgs:
                examples.append(os.path.join(cls_dir, imgs[0]))

description = """
## 🪐 Planets & Moons Image Classifier

Upload an image of a planet or moon to classify it using two deep learning models:

- **Custom CNN** — Built from scratch with 4 convolutional blocks, BatchNorm, Dropout, and L2 regularization
- **VGG16 Transfer Learning** — Pre-trained on ImageNet, fine-tuned on our dataset

Both models include **Grad-CAM** visualization to show which regions of the image influenced the prediction.
"""

with gr.Blocks(
    title="Planets & Moons Classifier",
    theme=gr.themes.Base(
        primary_hue="blue",
        secondary_hue="orange",
        neutral_hue="slate",
        font=["Source Sans Pro", "sans-serif"],
    ),
    css="""
    .gradio-container { max-width: 1100px !important; }
    .gr-button-primary { background: linear-gradient(135deg, #1a237e, #0d47a1) !important; }
    """
) as demo:

    gr.Markdown(description)

    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(
                type="pil",
                label="Upload Planet/Moon Image",
                height=350
            )
            predict_btn = gr.Button(
                "🔍 Classify & Visualize",
                variant="primary",
                size="lg"
            )

        with gr.Column(scale=2):
            output_image = gr.Image(
                label="Grad-CAM Results",
                type="pil",
                height=500
            )

    output_text = gr.Textbox(
        label="Classification Summary",
        lines=20
    )

    if examples:
        gr.Examples(
            examples=examples[:9],
            inputs=input_image,
            label="Sample Images from Dataset"
        )

    predict_btn.click(
        fn=predict,
        inputs=input_image,
        outputs=[output_image, output_text]
    )

print("\n" + "=" * 60)
print("Starting Gradio interface...")
print("=" * 60)

demo.launch(
    server_name="0.0.0.0",
    server_port=7860,
    share=False,
    inbrowser=True
)