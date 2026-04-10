import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as mpl_cm
import seaborn as sns

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg16_preprocess
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

import glob
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================

DATASET_DIR  = "./dataset/Planets_Moons_Data/Planets and Moons"
IMG_SIZE     = 128
BATCH_SIZE   = 16
EPOCHS       = 100          # EarlyStopping will stop training early if needed
L2_LAMBDA    = 0.001
DROPOUT_RATE = 0.4
SEED         = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

# ==============================================================================
# 2. DATASET LOADING & TRAIN / VAL / TEST SPLIT  (70 / 15 / 15)
# ==============================================================================

print("=" * 60)
print("LOADING DATASET...")
print("=" * 60)

if os.path.exists(DATASET_DIR):
    classes = sorted(os.listdir(DATASET_DIR))
    classes = [c for c in classes if os.path.isdir(os.path.join(DATASET_DIR, c))]
    print(f"\nClasses found ({len(classes)}): {classes}")
    for cls in classes:
        n = len(glob.glob(os.path.join(DATASET_DIR, cls, "*")))
        print(f"  {cls}: {n} images")
else:
    print(f"\n[WARNING] '{DATASET_DIR}' not found!")
    print("Please download the dataset from Kaggle and update the path.")
    print("https://www.kaggle.com/datasets/emirhanai/planets-and-moons-dataset-ai-in-space")
    classes = []

# Collect all file paths and class labels
all_files, all_labels = [], []
for cls in classes:
    files = glob.glob(os.path.join(DATASET_DIR, cls, "*"))
    all_files.extend(files)
    all_labels.extend([cls] * len(files))

# Stratified 70 / 15 / 15 split
train_files, temp_files, train_labels, temp_labels = train_test_split(
    all_files, all_labels, test_size=0.30, stratify=all_labels, random_state=SEED
)
val_files, test_files, val_labels, test_labels = train_test_split(
    temp_files, temp_labels, test_size=0.50, stratify=temp_labels, random_state=SEED
)

train_df = pd.DataFrame({'filename': train_files, 'class': train_labels})
val_df   = pd.DataFrame({'filename': val_files,   'class': val_labels})
test_df  = pd.DataFrame({'filename': test_files,  'class': test_labels})

print(f"\nTrain : {len(train_df)} | Val : {len(val_df)} | Test : {len(test_df)}")

# Helper: create a generator from a DataFrame
def make_gen(datagen, df, shuffle=True):
    return datagen.flow_from_dataframe(
        df, x_col='filename', y_col='class',
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=shuffle, seed=SEED
    )

# ---- Generators for Custom CNN  (rescaled to [0, 1]) ----
aug_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30, width_shift_range=0.2, height_shift_range=0.2,
    shear_range=0.15, zoom_range=0.2, horizontal_flip=True,
    brightness_range=[0.8, 1.2], fill_mode='nearest'
)
plain_datagen = ImageDataGenerator(rescale=1./255)

train_gen = make_gen(aug_datagen,   train_df, shuffle=True)
val_gen   = make_gen(plain_datagen, val_df,   shuffle=False)
test_gen  = make_gen(plain_datagen, test_df,  shuffle=False)

NUM_CLASSES = len(train_gen.class_indices)
class_names = list(train_gen.class_indices.keys())
print(f"Total classes: {NUM_CLASSES}  →  {class_names}")

# ---- Generators for VGG16  (VGG-style channel-centering) ----
aug_vgg_datagen = ImageDataGenerator(
    preprocessing_function=vgg16_preprocess,
    rotation_range=30, width_shift_range=0.2, height_shift_range=0.2,
    shear_range=0.15, zoom_range=0.2, horizontal_flip=True, fill_mode='nearest'
)
plain_vgg_datagen = ImageDataGenerator(preprocessing_function=vgg16_preprocess)

train_vgg_gen = make_gen(aug_vgg_datagen,   train_df, shuffle=True)
val_vgg_gen   = make_gen(plain_vgg_datagen, val_df,   shuffle=False)
test_vgg_gen  = make_gen(plain_vgg_datagen, test_df,  shuffle=False)


# ==============================================================================
# 3. CUSTOM CNN MODEL  (with Regularization)
# ==============================================================================

print("\n" + "=" * 60)
print("BUILDING CUSTOM CNN...")
print("=" * 60)

def build_cnn_model(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES):
    model = keras.Sequential(name="Planets_CNN_Regularized")

    # Block 1 – 32 filters
    model.add(layers.Conv2D(32, (3,3), padding='same',
                            kernel_regularizer=regularizers.l2(L2_LAMBDA),
                            input_shape=input_shape))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Conv2D(32, (3,3), padding='same',
                            kernel_regularizer=regularizers.l2(L2_LAMBDA)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D((2,2)))
    model.add(layers.Dropout(DROPOUT_RATE * 0.5))

    # Block 2 – 64 filters
    model.add(layers.Conv2D(64, (3,3), padding='same',
                            kernel_regularizer=regularizers.l2(L2_LAMBDA)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Conv2D(64, (3,3), padding='same',
                            kernel_regularizer=regularizers.l2(L2_LAMBDA)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D((2,2)))
    model.add(layers.Dropout(DROPOUT_RATE * 0.5))

    # Block 3 – 128 filters
    model.add(layers.Conv2D(128, (3,3), padding='same',
                            kernel_regularizer=regularizers.l2(L2_LAMBDA)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Conv2D(128, (3,3), padding='same',
                            kernel_regularizer=regularizers.l2(L2_LAMBDA)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D((2,2)))
    model.add(layers.Dropout(DROPOUT_RATE))

    # Block 4 – 256 filters  (last conv, named for Grad-CAM)
    model.add(layers.Conv2D(256, (3,3), padding='same',
                            kernel_regularizer=regularizers.l2(L2_LAMBDA)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Conv2D(256, (3,3), padding='same',
                            kernel_regularizer=regularizers.l2(L2_LAMBDA),
                            name='last_conv'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu', name='last_conv_act'))  # target for Grad-CAM

    # Classifier head
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dropout(DROPOUT_RATE))
    model.add(layers.Dense(256, kernel_regularizer=regularizers.l2(L2_LAMBDA)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Dropout(DROPOUT_RATE))
    model.add(layers.Dense(128, kernel_regularizer=regularizers.l2(L2_LAMBDA)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Dropout(DROPOUT_RATE * 0.75))
    model.add(layers.Dense(num_classes, activation='softmax'))

    return model

cnn_model = build_cnn_model()
cnn_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
cnn_model.summary()


# ==============================================================================
# 4. VGG16 TRANSFER LEARNING MODEL
# ==============================================================================

print("\n" + "=" * 60)
print("BUILDING VGG16 TRANSFER LEARNING MODEL...")
print("=" * 60)

def build_vgg16_model(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES):
    base = keras.applications.VGG16(
        weights='imagenet', include_top=False, input_shape=input_shape
    )
    base.trainable = False  # Frozen for Phase 1

    inputs = keras.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu',
                     kernel_regularizer=regularizers.l2(L2_LAMBDA))(x)
    x = layers.Dropout(DROPOUT_RATE)(x)
    x = layers.Dense(128, activation='relu',
                     kernel_regularizer=regularizers.l2(L2_LAMBDA))(x)
    x = layers.Dropout(DROPOUT_RATE * 0.75)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return keras.Model(inputs, outputs, name="VGG16_Transfer")

vgg_model = build_vgg16_model()
vgg_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
vgg_model.summary()


# ==============================================================================
# 5. CALLBACKS FACTORY
# ==============================================================================

def make_callbacks(ckpt_path, es_patience=15, lr_patience=7):
    return [
        EarlyStopping(monitor='val_loss', patience=es_patience,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=lr_patience,
                          min_lr=1e-7, verbose=1),
        ModelCheckpoint(ckpt_path, monitor='val_accuracy',
                        save_best_only=True, verbose=1)
    ]


# ==============================================================================
# 6. TRAIN CUSTOM CNN
# ==============================================================================

print("\n" + "=" * 60)
print("TRAINING CUSTOM CNN  (up to 100 epochs, EarlyStopping patience=15)...")
print("=" * 60)

cnn_history = cnn_model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    callbacks=make_callbacks('best_cnn.keras'),
    verbose=1
)


# ==============================================================================
# 7. TRAIN VGG16  –  Phase 1 (frozen base)  →  Phase 2 (fine-tune block5)
# ==============================================================================

print("\n" + "=" * 60)
print("TRAINING VGG16 – Phase 1: Classifier head only (frozen base)...")
print("=" * 60)

vgg_h1 = vgg_model.fit(
    train_vgg_gen,
    epochs=30,
    validation_data=val_vgg_gen,
    callbacks=make_callbacks('best_vgg16_phase1.keras', es_patience=10, lr_patience=5),
    verbose=1
)

# Unfreeze VGG16 block5, fine-tune with very low LR
print("\n" + "=" * 60)
print("TRAINING VGG16 – Phase 2: Fine-tuning block5...")
print("=" * 60)

base_vgg = vgg_model.get_layer('vgg16')
base_vgg.trainable = True
for layer in base_vgg.layers:
    layer.trainable = 'block5' in layer.name   # freeze blocks 1-4

vgg_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

vgg_h2 = vgg_model.fit(
    train_vgg_gen,
    epochs=EPOCHS,
    validation_data=val_vgg_gen,
    callbacks=make_callbacks('best_vgg16_finetuned.keras', es_patience=15, lr_patience=7),
    verbose=1
)


# ==============================================================================
# 8. TEST SET EVALUATION
# ==============================================================================

print("\n" + "=" * 60)
print("TEST SET EVALUATION")
print("=" * 60)

def evaluate_on_test(model, generator, model_name):
    generator.reset()
    y_pred_probs = model.predict(generator, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = generator.classes

    test_loss, test_acc = model.evaluate(generator, verbose=0)
    print(f"\n{model_name}:")
    print(f"  Test Accuracy : {test_acc*100:.2f}%")
    print(f"  Test Loss     : {test_loss:.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    return y_true, y_pred

cnn_y_true, cnn_y_pred = evaluate_on_test(cnn_model,  test_gen,     "Custom CNN")
vgg_y_true, vgg_y_pred = evaluate_on_test(vgg_model,  test_vgg_gen, "VGG16 Transfer Learning")


# ==============================================================================
# 9. VISUALIZATION  –  Training Curves + Confusion Matrices
# ==============================================================================

def plot_history(history, title, filename):
    _, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history.history['accuracy'],     label='Train', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val',   linewidth=2)
    axes[0].set_title(f'{title} – Accuracy', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy')
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history['loss'],     label='Train', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Val',   linewidth=2)
    axes[1].set_title(f'{title} – Loss', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss')
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved: {filename}")

plot_history(cnn_history, "Custom CNN", "cnn_training_history.png")

# Merge VGG16 phase-1 + phase-2 histories for a single plot
class _FakeHistory:
    def __init__(self, d): self.history = d

combined_vgg = _FakeHistory({
    k: vgg_h1.history[k] + vgg_h2.history[k]
    for k in ('accuracy', 'val_accuracy', 'loss', 'val_loss')
})
plot_history(combined_vgg, "VGG16 Transfer Learning (Phase1 + Phase2)", "vgg16_training_history.png")


def plot_confusion_matrix(y_true, y_pred, title, filename):
    cm_arr = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_arr, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Predicted', fontsize=12); plt.ylabel('True', fontsize=12)
    plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved: {filename}")

plot_confusion_matrix(cnn_y_true, cnn_y_pred,
                      "Confusion Matrix – Custom CNN (Test Set)", "cnn_confusion_matrix.png")
plot_confusion_matrix(vgg_y_true, vgg_y_pred,
                      "Confusion Matrix – VGG16 Transfer Learning (Test Set)", "vgg16_confusion_matrix.png")


# ==============================================================================
# 10. GRAD-CAM VISUALIZATION
# ==============================================================================

print("\n" + "=" * 60)
print("GRAD-CAM VISUALIZATION")
print("=" * 60)

def compute_gradcam(grad_model, img_array):
    """Compute Grad-CAM heatmap for the top predicted class."""
    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(img_array, training=False)
        pred_index    = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads       = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap     = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap     = tf.squeeze(heatmap)
    heatmap     = tf.maximum(heatmap, 0)
    heatmap     = heatmap / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), int(pred_index), float(tf.reduce_max(preds))


def overlay_gradcam(orig_img, heatmap, alpha=0.4):
    """Superimpose a Grad-CAM heatmap on top of the original [0,1] image."""
    heat_uint8    = np.uint8(255 * heatmap)
    jet_rgba      = mpl_cm.jet(heat_uint8)[:, :, :3]            # RGBA → RGB, [0,1]
    pil_heatmap   = keras.preprocessing.image.array_to_img(jet_rgba)
    pil_heatmap   = pil_heatmap.resize((orig_img.shape[1], orig_img.shape[0]))
    jet_resized   = img_to_array(pil_heatmap) / 255.0
    superimposed  = np.clip(jet_resized * alpha + orig_img, 0, 1)
    return superimposed


# Build Grad-CAM sub-models
cnn_grad_model = tf.keras.models.Model(
    inputs=cnn_model.inputs,
    outputs=[cnn_model.get_layer('last_conv_act').output, cnn_model.output]
)

base_for_gradcam = vgg_model.get_layer('vgg16')
vgg_grad_model   = tf.keras.models.Model(
    inputs=vgg_model.inputs,
    outputs=[base_for_gradcam.get_layer('block5_conv3').output, vgg_model.output]
)

# Sample one image per class from the test set
n_cols = min(NUM_CLASSES, 5)
n_rows = (NUM_CLASSES + n_cols - 1) // n_cols

fig_cnn, axes_cnn = plt.subplots(n_rows, n_cols * 2, figsize=(n_cols * 6, n_rows * 4))
fig_vgg, axes_vgg = plt.subplots(n_rows, n_cols * 2, figsize=(n_cols * 6, n_rows * 4))
axes_cnn = np.array(axes_cnn).reshape(n_rows, n_cols * 2)
axes_vgg = np.array(axes_vgg).reshape(n_rows, n_cols * 2)

for idx, cls in enumerate(class_names):
    cls_files = test_df[test_df['class'] == cls]['filename'].values
    if len(cls_files) == 0:
        continue
    img_path = cls_files[0]

    # Prepare image tensors
    orig_img    = img_to_array(load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))) / 255.0
    cnn_arr     = np.expand_dims(orig_img, axis=0)                          # [0, 1]
    vgg_raw     = img_to_array(load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE)))
    vgg_arr     = np.expand_dims(vgg16_preprocess(vgg_raw), axis=0)         # VGG-preprocessed

    heatmap_cnn, pred_cnn, conf_cnn = compute_gradcam(cnn_grad_model, cnn_arr)
    heatmap_vgg, pred_vgg, conf_vgg = compute_gradcam(vgg_grad_model, vgg_arr)

    overlay_cnn = overlay_gradcam(orig_img, heatmap_cnn)
    overlay_vgg = overlay_gradcam(orig_img, heatmap_vgg)

    row = idx // n_cols
    col = (idx % n_cols) * 2

    for axes, overlay, pred_idx, conf in [
        (axes_cnn, overlay_cnn, pred_cnn, conf_cnn),
        (axes_vgg, overlay_vgg, pred_vgg, conf_vgg),
    ]:
        axes[row, col].imshow(orig_img)
        axes[row, col].set_title(f"True: {cls}", fontsize=9)
        axes[row, col].axis('off')
        axes[row, col + 1].imshow(overlay)
        axes[row, col + 1].set_title(
            f"Pred: {class_names[pred_idx]}\n({conf:.1%})", fontsize=9)
        axes[row, col + 1].axis('off')

# Hide unused subplot cells
for idx in range(NUM_CLASSES, n_rows * n_cols):
    row = idx // n_cols
    col = (idx % n_cols) * 2
    for axes in (axes_cnn, axes_vgg):
        axes[row, col].axis('off')
        axes[row, col + 1].axis('off')

fig_cnn.suptitle("Grad-CAM – Custom CNN  (Original | Activation Heatmap)",
                  fontsize=13, fontweight='bold')
fig_cnn.tight_layout()
fig_cnn.savefig('gradcam_cnn.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: gradcam_cnn.png")

fig_vgg.suptitle("Grad-CAM – VGG16 Transfer Learning  (Original | Activation Heatmap)",
                  fontsize=13, fontweight='bold')
fig_vgg.tight_layout()
fig_vgg.savefig('gradcam_vgg16.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: gradcam_vgg16.png")


# ==============================================================================
# 11. FINAL SUMMARY
# ==============================================================================

print("\n" + "=" * 60)
print("FINAL COMPARISON SUMMARY")
print("=" * 60)

best_cnn_model = tf.keras.models.load_model('best_cnn.keras')
best_vgg_model = tf.keras.models.load_model('best_vgg16_finetuned.keras')

test_gen.reset();     _, cnn_test_acc = best_cnn_model.evaluate(test_gen,     verbose=0)
test_vgg_gen.reset(); _, vgg_test_acc = best_vgg_model.evaluate(test_vgg_gen, verbose=0)

print(f"\n  Custom CNN             :  Test Accuracy = {cnn_test_acc*100:.2f}%")
print(f"  VGG16 Transfer + FT   :  Test Accuracy = {vgg_test_acc*100:.2f}%")
print(f"\n  Best Val CNN           : {max(cnn_history.history['val_accuracy'])*100:.2f}%")
print(f"  Best Val VGG16 (Phase2): {max(vgg_h2.history['val_accuracy'])*100:.2f}%")
print(f"\n  CNN epochs run         : {len(cnn_history.history['loss'])}")
print(f"  VGG16 epochs run       : {len(vgg_h1.history['loss']) + len(vgg_h2.history['loss'])}")

print("\nREGULARIZATION TECHNIQUES USED:")
print(f"  1. L2 Weight Regularization (lambda={L2_LAMBDA})")
print(f"  2. Dropout (rate={DROPOUT_RATE})")
print(f"  3. Batch Normalization (after each Conv block)")
print(f"  4. Data Augmentation (rotation, shift, zoom, flip, brightness)")
print(f"  5. Early Stopping (patience=15)")
print(f"  6. Learning Rate Reduction on Plateau (patience=7, factor=0.5)")
print(f"  7. Global Average Pooling (instead of Flatten – fewer parameters)")
print(f"  8. Transfer Learning + Fine-Tuning (VGG16 ImageNet weights)")
print(f"  9. Grad-CAM visualization for model interpretability")
print(f" 10. Stratified Train/Val/Test split (70/15/15)")

# Outputs and some fixes coded with AI
