import gradio as gr
from ultralytics import YOLO
from PIL import Image
import numpy as np

# Load the trained model
model = YOLO("model-detection.pt")

def detect_anomalies(image):
    """
    Detect solar panel anomalies in the uploaded image
    
    Args:
        image: PIL Image
    
    Returns:
        result_image: Annotated image with bounding boxes
        details: Text description of detections
        summary: Summary message
    """
    # Check if image is uploaded
    if image is None:
        return None, "⚠️ Please upload an image first!", "❌ No image uploaded"
    
    # Run prediction with fixed confidence threshold of 0.25
    results = model.predict(image, conf=0.25, verbose=False)
    
    # Get annotated image
    result_array = results[0].plot()
    result_img = Image.fromarray(result_array)
    
    # Extract detection details
    detections = []
    if len(results[0].boxes) > 0:
        for i, box in enumerate(results[0].boxes):
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = model.names[cls]
            
            # Get bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            
            detections.append(
                f"**Detection {i+1}:** {class_name}\n"
                f"  - Confidence: {conf:.2%}\n"
                f"  - Location: ({int(x1)}, {int(y1)}) to ({int(x2)}, {int(y2)})\n"
            )
        
        details = "\n".join(detections)
        summary = f"✅ Found {len(results[0].boxes)} anomaly(ies)"
    else:
        details = "No anomalies detected in this image."
        summary = "✅ No anomalies detected"
    
    return result_img, details, summary

# Create Gradio interface with custom styling
with gr.Blocks(theme=gr.themes.Soft(), title="Solar Panel Anomaly Detection") as demo:
    
    gr.Markdown(
        """
        # 🌞 Solar Panel Anomaly Detection System
        
        Upload a solar panel image to automatically detect 8 types of defects and anomalies.
        This AI model can identify issues that may affect solar panel performance.
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📤 Upload Image")
            input_img = gr.Image(
                type="pil", 
                label="Upload Solar Panel Image",
                height=400,
                sources=["upload", "clipboard"]  # Removed webcam option
            )
            detect_btn = gr.Button("🔍 Detect Anomalies", variant="primary", size="lg")
            gr.Markdown(
                """
                **Supported formats:** JPG, PNG, JPEG
                
                
                **Tip:** For best results, use clear, well-lit images of solar panels.
                """
            )
        
        with gr.Column(scale=1):
            gr.Markdown("### 📊 Detection Results")
            output_img = gr.Image(
                type="pil", 
                label="Annotated Image",
                height=400
            )
            summary = gr.Textbox(
                label="Summary",
                lines=1,
                max_lines=1
            )
            output_text = gr.Textbox(
                label="Detailed Detections",
                lines=10,
                max_lines=15
            )
    
    # Connect button to function
    detect_btn.click(
        fn=detect_anomalies,
        inputs=[input_img],
        outputs=[output_img, output_text, summary]
    )
    
    # Information section
    with gr.Accordion("ℹ️ About the Detection Classes", open=False):
        gr.Markdown(
            """
            This model detects **8 types of solar panel anomalies**:
            
            | Anomaly Type | Description |
            |--------------|-------------|
            | **MultiByPassed** | Multiple bypassed cells in module |
            | **MultiDiode** | Multiple diode failures |
            | **MultiHotSpot** | Multiple hot spots detected |
            | **SingleByPassed** | Single bypassed cell |
            | **SingleDiode** | Single diode failure |
            | **SingleHotSpot** | Single hot spot detected |
            | **StringOpenCircuit** | Open circuit in string |
            | **StringReversedPolarity** | Reversed polarity in string |
            
            **Model Architecture:** YOLOv8 trained on solar thermal anomaly dataset
            
            **Training:** 50 epochs with custom augmentation strategies
            
            **Confidence Threshold:** 25% (optimized for balanced detection)
            """
        )
    
    with gr.Accordion("📊 Model Performance Metrics", open=False):
        gr.Markdown(
            """
            ### Evaluation Results (Test Set)
            
            | Metric | Score |
            |--------|-------|
            | **Precision** | 72.3% |
            | **Recall** | 73.2% |
            | **mAP@50** | 81.6% |
            | **mAP@50-95** | 71.1% |
            
            **What do these metrics mean?**
            - **Precision**: 72.3% of detections are correct
            - **Recall**: Model finds 73.2% of all actual anomalies
            - **mAP@50**: 81.6% accuracy at 50% overlap threshold
            - **mAP@50-95**: 71.1% average accuracy across multiple thresholds
            """
        )

# Launch the app
demo.launch()