import gradio as gr
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Input
import numpy as np
import cv2


model = load_model(r"E:\multi-disease-chest-xray-classification-cnn-gradcam\multi_disease_model.keras")


last_conv_layer_name = None
for layer in reversed(model.layers):
    if isinstance(layer, tf.keras.layers.Conv2D):
        last_conv_layer_name = layer.name
        break

if not last_conv_layer_name:
    raise ValueError("No Conv2D layer found in the loaded model.")


IMG_SIZE = 224
img_input = Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="new_input_layer")

x_current = img_input
conv_output_for_grad = None

for layer in model.layers:
    x_current = layer(x_current)
    if layer.name == last_conv_layer_name:
        conv_output_for_grad = x_current


grad_model = Model(
    inputs=img_input,
    outputs=[conv_output_for_grad, x_current] 
)

class_labels = {0: 'COVID', 1: 'Normal', 2: 'Pneumonia', 3: 'TB'}


def predict_xray(img_pil):
    # Preprocess
    img_cv = np.array(img_pil)
    img_cv = cv2.resize(img_cv, (IMG_SIZE, IMG_SIZE))
    
  
    if len(img_cv.shape) == 2:
        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_GRAY2RGB)
    elif img_cv.shape[2] == 4: 
        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGBA2RGB)

    x = img_cv.astype('float32') / 255.0
    x = np.expand_dims(x, axis=0)

    
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(x)
        class_idx = np.argmax(predictions[0])
        loss = predictions[:, class_idx]

   
    output = conv_outputs[0]
    grads = tape.gradient(loss, conv_outputs)[0]

  
    gate_f = tf.cast(output > 0, 'float32')
    gate_r = tf.cast(grads > 0, 'float32')
    guided_grads = tf.cast(output > 0, 'float32') * tf.cast(grads > 0, 'float32') * grads

    weights = tf.reduce_mean(guided_grads, axis=(0, 1))
    cam = np.dot(output, weights)

    cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    cam = np.maximum(cam, 0)
    heatmap = cam / (np.max(cam) + 1e-10)

    
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    
   
    heatmap_color_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    

    superimposed_img = cv2.addWeighted(img_cv, 0.6, heatmap_color_rgb, 0.4, 0)

    label = class_labels[class_idx]
    confidence = f"{predictions[0][class_idx]*100:.2f}%"

    return label, confidence, superimposed_img

# 6️⃣ Gradio UI
interface = gr.Interface(
    fn=predict_xray,
    inputs=gr.Image(type="pil"),
    outputs=[
        gr.Textbox(label="Diagnosis"),
        gr.Textbox(label="Confidence"),
        gr.Image(label="Manual Trace Heatmap")
    ],
    title="Multi-Disease X-ray Classifier",
    description="Using Manual Layer Tracing for Grad-CAM Visualization."
)

if __name__ == "__main__":
    interface.launch()