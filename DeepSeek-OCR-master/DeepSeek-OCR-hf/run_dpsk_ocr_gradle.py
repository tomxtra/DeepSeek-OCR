# 确保安装了gradio，用pip install gradio

# For development with hot reload, run with: gradio run_dpsk_ocr_gradle.py

import gradio as gr
from transformers import AutoModel, AutoTokenizer
import torch
import os
from PIL import Image, ImageDraw
import tempfile
import shutil
import re
import json

# Global variables for model and tokenizer
model = None
tokenizer = None


def load_model():
    """Load the DeepSeek-OCR model and tokenizer"""
    global model, tokenizer

    if model is None:
        print("Loading DeepSeek-OCR model...")
        model_name = "deepseek-ai/DeepSeek-OCR"

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModel.from_pretrained(
            model_name,
            _attn_implementation="flash_attention_2",
            trust_remote_code=True,
            use_safetensors=True,
        )
        model = model.eval().cuda().to(torch.bfloat16)
        print("Model loaded successfully!")

    return model, tokenizer


def parse_detection_output(captured_text):
    """Parse the model output to extract text and bounding boxes"""
    if not captured_text.strip():
        return [], "No text detected in image."

    lines = captured_text.split("\n")
    clean_lines = []
    bbox_info = []
    processed_matches = set()  # Track processed matches to avoid duplicates

    # First, try to find combined ref/det patterns (like in vLLM version)
    pattern = r"(<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>)"
    matches = re.findall(pattern, captured_text, re.DOTALL)

    if matches:
        # Process combined ref/det patterns
        for match in matches:
            full_match, ref_text, det_text = match
            # Extract text content
            if ref_text.strip():
                clean_lines.append(ref_text.strip())

            # Parse bounding box coordinates
            try:
                # Handle different coordinate formats
                if det_text.strip().startswith("[") and det_text.strip().endswith("]"):
                    # Format: [[x1,y1,x2,y2], ...] or [x1,y1,x2,y2,x3,y3,x4,y4]
                    coords_data = eval(det_text.strip())

                    if isinstance(coords_data, list) and len(coords_data) > 0:
                        if isinstance(coords_data[0], list):
                            # Format: [[x1,y1,x2,y2], ...] - convert to polygon format
                            for bbox in coords_data:
                                if len(bbox) == 4:  # Rectangle format
                                    # Convert to polygon format [x1,y1,x2,y1,x2,y2,x1,y2]
                                    x1, y1, x2, y2 = bbox
                                    poly_coords = [x1, y1, x2, y1, x2, y2, x1, y2]
                                    bbox_info.append(poly_coords)
                        elif len(coords_data) == 8:  # Already in polygon format
                            bbox_info.append(coords_data)
            except:
                pass

            # Mark this match as processed
            processed_matches.add(full_match)

    # Always process all lines to extract additional text that's not in ref/det patterns
    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Skip lines that were already processed as combined patterns
        skip_line = False
        for match in processed_matches:
            if match in line:
                skip_line = True
                break

        if skip_line:
            continue

        # Parse detection boxes (for standalone det tags)
        if "<|det|>" in line:
            # Extract bounding box information
            bbox_match = re.search(r"<\|det\|>([^<]+)<\|/det\|>", line)
            if bbox_match:
                bbox_data = bbox_match.group(1).strip()
                # Parse coordinates from format like "[x1,y1,x2,y2,x3,y3,x4,y4]"
                try:
                    coords = [
                        float(x.strip()) for x in bbox_data.strip("[]").split(",")
                    ]
                    if len(coords) == 8:  # Should have 4 points (x,y pairs)
                        bbox_info.append(coords)
                except:
                    pass

        # Extract text between reference tags (for standalone ref tags)
        if "<|ref|>" in line and "<|/ref|>" in line:
            text_match = re.search(r"<\|ref\|>(.*?)<\|/ref\|>", line)
            if text_match:
                text_content = text_match.group(1).strip()
                if text_content:
                    clean_lines.append(text_content)

        # Skip technical lines but keep meaningful content
        elif (
            line.startswith("=====")
            or "BASE:" in line
            or "PATCHES:" in line
            or line.startswith("image:")
            or line.startswith("other:")
        ):
            continue
        elif line and not line.startswith("<|"):
            clean_lines.append(line)

    text_result = "\n".join(clean_lines)
    return bbox_info, (
        text_result if text_result.strip() else "No text detected in image."
    )


def draw_bounding_boxes(image, bboxes, color="red", width=3):
    """Draw bounding boxes on the image"""
    if not bboxes:
        return image

    # Create a copy of the image to draw on
    img_with_boxes = image.copy()
    draw = ImageDraw.Draw(img_with_boxes)

    # Get image dimensions for coordinate scaling
    image_width, image_height = image.size

    for bbox in bboxes:
        if len(bbox) == 8:
            # Check if coordinates need scaling (0-999 range indicates normalized coordinates)
            max_coord = max(bbox)
            needs_scaling = max_coord <= 999.0

            points = []
            for i in range(0, 8, 2):
                x, y = bbox[i], bbox[i + 1]

                # Scale coordinates if they're in normalized format (0-999)
                if needs_scaling:
                    x = int(x / 999 * image_width)
                    y = int(y / 999 * image_height)
                else:
                    x = int(x)
                    y = int(y)

                points.append((x, y))

            # Draw polygon (quadrilateral)
            draw.polygon(points, outline=color, width=width)

    return img_with_boxes


def process_image(
    image,
    prompt_type,
    custom_prompt,
    model_size,
    show_bboxes=False,
    show_raw_output=False,
):
    """Process image with OCR - includes bounding box visualization"""
    try:
        # Load model if not already loaded
        model, tokenizer = load_model()

        # Create temporary directory for output
        temp_dir = tempfile.mkdtemp()

        # Save uploaded image temporarily
        temp_image_path = os.path.join(temp_dir, "input_image.jpg")
        if isinstance(image, str):
            shutil.copy(image, temp_image_path)
        else:
            image.save(temp_image_path)

        # Set prompt based on selection
        if prompt_type == "Free OCR":
            # Add grounding token to ensure bounding box detection
            prompt = "<image>\n<|grounding|>Free OCR. "
        elif prompt_type == "Markdown Conversion":
            prompt = "<image>\n<|grounding|>Convert the document to markdown. "
        elif prompt_type == "Custom":
            # Ensure custom prompt includes grounding if it doesn't already
            if "<|grounding|>" not in custom_prompt:
                prompt = f"<image>\n<|grounding|>{custom_prompt}"
            else:
                prompt = f"<image>\n{custom_prompt}"
        else:
            prompt = "<image>\n<|grounding|>Free OCR. "

        # Set model size parameters
        size_configs = {
            "Tiny": {"base_size": 512, "image_size": 512, "crop_mode": False},
            "Small": {"base_size": 640, "image_size": 640, "crop_mode": False},
            "Base": {"base_size": 1024, "image_size": 1024, "crop_mode": False},
            "Large": {"base_size": 1280, "image_size": 1280, "crop_mode": False},
            "Gundam (Recommended)": {
                "base_size": 1024,
                "image_size": 640,
                "crop_mode": True,
            },
        }

        config = size_configs[model_size]

        # Capture stdout to get the OCR results
        import sys
        from io import StringIO

        # Redirect stdout to capture print statements
        old_stdout = sys.stdout
        sys.stdout = captured_output = StringIO()

        try:
            # Run inference
            result = model.infer(
                tokenizer,
                prompt=prompt,
                image_file=temp_image_path,
                output_path=temp_dir,
                base_size=config["base_size"],
                image_size=config["image_size"],
                crop_mode=config["crop_mode"],
                save_results=True,
                test_compress=False,
            )
        finally:
            # Restore stdout
            sys.stdout = old_stdout

        # Get captured output
        captured_text = captured_output.getvalue()

        # Debug: Print captured output to understand the format
        print("\n=== DEBUG: Captured Model Output ===")
        print(
            captured_text[:500] + "..." if len(captured_text) > 500 else captured_text
        )
        print("=== END DEBUG ===\n")

        # Parse detection boxes and text
        bboxes, text_result = parse_detection_output(captured_text)

        # Debug: Print parsed text and bounding boxes
        print(f"\n=== DEBUG: Parsed Results ===")
        print(
            f"Text ({len(text_result)} chars): {text_result[:200]}{'...' if len(text_result) > 200 else ''}"
        )
        print(f"Parsed {len(bboxes)} bounding boxes:")
        for i, bbox in enumerate(bboxes[:3]):  # Show first 3 boxes
            print(f"  Box {i+1}: {bbox}")
        if len(bboxes) > 3:
            print(f"  ... and {len(bboxes) - 3} more boxes")
        print("=== END DEBUG ===\n")

        # Create visualization if requested
        visual_output = None
        if show_bboxes and bboxes and image:
            print(f"Creating visualization with {len(bboxes)} bounding boxes")
            visual_output = draw_bounding_boxes(image, bboxes)
        elif show_bboxes:
            print("Bounding box visualization requested but no bounding boxes found")

        # Clean up temporary directory
        shutil.rmtree(temp_dir)

        # Return both text and visual output
        if show_raw_output:
            # Return raw model output instead of parsed text
            bbox_info = (
                f"\n\nDetected {len(bboxes)} text regions with bounding boxes."
                if bboxes
                else "\n\nNo bounding boxes detected in raw output."
            )
            full_text_result = captured_text + bbox_info
        else:
            # Return parsed text as before
            bbox_info = (
                f"\n\nDetected {len(bboxes)} text regions with bounding boxes."
                if bboxes
                else "\n\nNo bounding boxes detected. Check console output for debug information."
            )
            full_text_result = text_result + bbox_info

        return full_text_result, visual_output

    except Exception as e:
        import traceback

        error_msg = f"Error: {str(e)}\n\nTraceback:\n{traceback.format_exc()}\n\nPlease make sure you have a CUDA-enabled GPU and all dependencies installed."
        return error_msg, None


def create_demo():
    """Create Gradio interface with bounding box visualization"""

    with gr.Blocks(title="DeepSeek-OCR Demo") as demo:
        gr.Markdown(
            """
            # 🔍 DeepSeek-OCR Demo
            
            Upload an image containing text, documents, charts, or tables to extract text using DeepSeek-OCR.
            
            **Features:**
            - Free OCR for general text extraction
            - Markdown conversion for document structure
            - Multiple model sizes for different accuracy/speed tradeoffs
            - Support for various document types
            - **NEW: Visual bounding box detection**
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                # Input section
                gr.Markdown("### 📤 Input")
                image_input = gr.Image(
                    label="Upload Image", type="pil", sources=["upload", "clipboard"]
                )

                gr.Markdown("### ⚙️ Settings")

                prompt_type = gr.Radio(
                    choices=["Free OCR", "Markdown Conversion", "Custom"],
                    value="Markdown Conversion",
                    label="Prompt Type",
                    info="Choose the type of OCR processing",
                )

                custom_prompt = gr.Textbox(
                    label="Custom Prompt (if selected)",
                    placeholder="Enter your custom prompt here...",
                    lines=2,
                    visible=False,
                )

                model_size = gr.Radio(
                    choices=["Tiny", "Small", "Base", "Large", "Gundam (Recommended)"],
                    value="Gundam (Recommended)",
                    label="Model Size",
                    info="Larger models are more accurate but slower",
                )

                # Add bounding box toggle
                show_bboxes = gr.Checkbox(
                    label="Show Bounding Boxes",
                    value=True,
                    info="Visualize detected text regions with red boxes (requires prompts with <|grounding|> token)",
                )

                # Add raw output toggle
                show_raw_output = gr.Checkbox(
                    label="Show Raw Model Output",
                    value=False,
                    info="Display the complete raw model output in the text box",
                )

                process_btn = gr.Button(
                    "🚀 Process Image", variant="primary", size="lg"
                )

                gr.Markdown(
                    """
                    ### 💡 Tips
                    - **Gundam** mode works best for most documents
                    - Use **Markdown Conversion** for structured documents
                    - **Free OCR** for simple text extraction
                    - **Bounding Boxes** show detected text regions (automatically enabled in all prompts)
                    - **Raw Output** shows complete model output without parsing
                    - Higher resolution images give better results
                    - Check console output for debug information if bounding boxes don't appear
                    """
                )

            with gr.Column(scale=1):
                # Output section
                gr.Markdown("### 📄 Results")
                output_text = gr.Textbox(
                    label="Extracted Text",
                    lines=15,
                    max_lines=20,
                    show_copy_button=True,
                )

                gr.Markdown("### 🎯 Bounding Box Visualization")
                output_image = gr.Image(
                    label="Image with Bounding Boxes", type="pil", interactive=False
                )

                gr.Markdown(
                    """
                    ### 📥 Export
                    You can copy the text results using the copy button above.
                    """
                )

        # Show/hide custom prompt based on selection
        def update_prompt_visibility(choice):
            return gr.update(visible=(choice == "Custom"))

        prompt_type.change(
            fn=update_prompt_visibility, inputs=[prompt_type], outputs=[custom_prompt]
        )

        # Process button click
        process_btn.click(
            fn=process_image,
            inputs=[
                image_input,
                prompt_type,
                custom_prompt,
                model_size,
                show_bboxes,
                show_raw_output,
            ],
            outputs=[output_text, output_image],
        )

        # Add examples
        gr.Markdown("### 📚 Example Images")
        gr.Examples(
            examples=[
                [
                    "example_document.jpg",
                    "Markdown Conversion",
                    "",
                    "Gundam (Recommended)",
                    True,
                    False,
                ],
                ["example_receipt.jpg", "Free OCR", "", "Small", True, False],
            ],
            inputs=[
                image_input,
                prompt_type,
                custom_prompt,
                model_size,
                show_bboxes,
                show_raw_output,
            ],
            outputs=[output_text, output_image],
            fn=process_image,
            cache_examples=False,
        )

        gr.Markdown(
            """
            ---
            ### ℹ️ About
            
            This demo uses [DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR) for optical character recognition.
            
            **Model Sizes Explained:**
            - **Tiny**: Fastest, lowest accuracy (512x512)
            - **Small**: Fast, good for simple documents (640x640)
            - **Base**: Balanced performance (1024x1024)
            - **Large**: High accuracy, slower (1280x1280)
            - **Gundam**: Best balance with crop mode (1024x640 with cropping)
            
            **Bounding Box Features:**
            - Red quadrilaterals show detected text regions
            - Each box corresponds to a text element in the output
            - Toggle on/off with the checkbox
            - Debug information is printed to console if no boxes are detected
            
            **Development Hot Reload:**
            - For development with hot reload, run with: `gradio run_dpsk_ocr_gradle.py`
            - This will automatically reload the interface when code changes are made
            
            **Note:** First run will download the model (~several GB). Requires CUDA-enabled GPU.
            """
        )

    return demo


if __name__ == "__main__":
    # Set CUDA device
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    # Create and launch demo
    demo = create_demo()
    demo.launch(
        server_name="0.0.0.0",  # Allow external access
        server_port=7860,
        share=False,  # Set to True to create a public link
        debug=True,
        # Enable hot reload for development
        show_error=True,
        inbrowser=True,
    )
