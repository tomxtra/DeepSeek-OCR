# DeepSeek-OCR Gundam Mode: Technical Deep Dive

## Overview

Gundam Mode is a specialized configuration in DeepSeek-OCR that implements a dynamic resolution processing approach. It combines multiple high-resolution crops with a global view to achieve optimal OCR performance across various document types.

## Configuration Parameters

```
Base size: 1024×1024
Image size: 640×640
Crop mode: Enabled (True)
```

This creates a hybrid processing approach described as "n×640×640 + 1×1024×1024" in the documentation.

## How Gundam Mode Works

### 1. Image Processing Pipeline

When an image is processed in Gundam mode:

1. **Global View Generation**: The entire image is resized and padded to 1024×1024 pixels
2. **Dynamic Crop Creation**: The image is intelligently divided into multiple 640×640 crops
   - Number of crops varies between 2-6 depending on image aspect ratio
   - Uses `dynamic_preprocess()` function to determine optimal crop layout
   - Crops are arranged in a grid pattern (e.g., 2×2, 3×2, etc.)

### 2. Token Generation Process

The token sequence is constructed in the following order:

```python
# For the global view (1024×1024)
num_queries_base = math.ceil((1024 // 16) / 4)  # = 16 tokens per dimension
global_tokens = ([image_token_id] * 16 + [image_token_id]) * 16  # 256 tokens total

# For local crops (640×640 each)
num_queries = math.ceil((640 // 16) / 4)  # = 10 tokens per dimension
# Each crop adds 100 tokens, arranged in a grid pattern
local_tokens = ([image_token_id] * (10 * width_tiles) + [image_token_id]) * (10 * height_tiles)
```

### 3. Final Token Sequence Structure

The complete input sequence follows this pattern:

1. **Text prompt tokens** (e.g., "<image>\n<|grounding|>Convert the document to markdown.")
2. **Global view tokens** (256 tokens representing the entire 1024×1024 image)
3. **Local crop tokens** (variable number, typically 200-600 tokens depending on crops)
4. **Additional text tokens**

## Technical Implementation Details

### Dynamic Preprocessing Algorithm

The `dynamic_preprocess()` function in `image_process.py` implements the core logic:

1. **Aspect Ratio Analysis**: Calculates the image's aspect ratio
2. **Target Ratio Selection**: Finds the closest aspect ratio from predefined options
3. **Grid Calculation**: Determines optimal grid layout (e.g., 2×2, 3×2, etc.)
4. **Image Resizing**: Resizes the entire image to accommodate the grid
5. **Crop Extraction**: Extracts individual 640×640 crops from the resized image

### Token Count Calculation

The number of vision tokens depends on the crop configuration:

- **Global view**: Always 256 tokens (16×16 grid)
- **Local crops**: 100 tokens per crop (10×10 grid)
- **Total**: 256 + (100 × number_of_crops)

For example:
- 2 crops: 456 tokens total
- 4 crops: 656 tokens total
- 6 crops: 856 tokens total

## Benefits for OCR Performance

### 1. Multi-Scale Analysis

- **Global Context**: The 1024×1024 view provides overall document structure, layout understanding, and reading order
- **Local Details**: 640×640 crops preserve fine text resolution and small character details

### 2. Adaptive Processing

- **Dynamic Cropping**: Automatically adjusts to different document aspect ratios
- **Efficient Token Usage**: Balances detail with computational constraints
- **Flexible Coverage**: Handles everything from single pages to wide documents

### 3. Cross-Attention Mechanism

The transformer architecture enables:
- **Cross-attention between global and local views**: Model can relate specific text details to overall document structure
- **Spatial relationship preservation**: Token positions maintain spatial relationships between different parts
- **Contextual understanding**: Local text is interpreted within global document context

## Comparison with Other Modes

| Mode | Resolution | Crop Mode | Vision Tokens | Use Case |
|------|------------|-----------|---------------|----------|
| Tiny | 512×512 | Disabled | 64 | Fast processing, simple documents |
| Small | 640×640 | Disabled | 100 | Quick OCR, basic documents |
| Base | 1024×1024 | Disabled | 256 | Balanced performance |
| Large | 1280×1280 | Disabled | 400 | High accuracy, slow processing |
| **Gundam** | 1024×1024 + n×640×640 | **Enabled** | 456-856 | **Best overall performance** |

## Implementation in Code

### Configuration Setup

```python
# In config.py
BASE_SIZE = 1024
IMAGE_SIZE = 640
CROP_MODE = True
MIN_CROPS = 2
MAX_CROPS = 6
```

### Usage in Gradio Interface

```python
# In run_dpsk_ocr_gradle.py
"Gundam (Recommended)": {
    "base_size": 1024,
    "image_size": 640,
    "crop_mode": True,
},
```

### Processing Parameters

```python
# Model inference with Gundam mode
result = model.infer(
    tokenizer,
    prompt=prompt,
    image_file=image_path,
    base_size=1024,
    image_size=640,
    crop_mode=True,
    save_results=True
)
```

## Performance Considerations

### Memory Requirements

- **Higher than static modes**: Due to multiple image views
- **Configurable**: Adjust MIN_CROPS and MAX_CROPS based on GPU memory
- **Recommended**: MAX_CROPS=6 for most GPUs (can be reduced to 4 for limited memory)

### Processing Speed

- **Slower than single-resolution modes**: Due to multiple image processing
- **Optimized**: Dynamic cropping minimizes unnecessary processing
- **Batch-friendly**: Efficient for processing multiple documents

## Best Practices

### When to Use Gundam Mode

- **Complex documents**: Multiple columns, tables, or mixed layouts
- **High accuracy requirements**: When OCR quality is paramount
- **Varied text sizes**: Documents with both large headings and small fine print
- **Structured content**: Forms, invoices, academic papers, etc.

### Optimization Tips

1. **Adjust crop limits** based on your GPU memory:
   ```python
   MIN_CROPS = 2
   MAX_CROPS = 4  # Reduce from 6 for limited memory
   ```

2. **Use appropriate prompts** for your document type:
   - Documents: `<|grounding|>Convert the document to markdown.`
   - General images: `<|grounding|>OCR this image.`
   - Simple text: `Free OCR.`

3. **Monitor token usage** to avoid exceeding model limits:
   ```python
   # Enable token count monitoring
   PRINT_NUM_VIS_TOKENS = True
   ```

## Conclusion

Gundam Mode represents a sophisticated approach to OCR that combines the strengths of global context understanding with local detail preservation. By dynamically adapting to document characteristics and leveraging multi-scale processing, it achieves superior OCR performance across a wide range of document types.

The implementation demonstrates how modern vision-language models can efficiently process complex visual information through intelligent tokenization and attention mechanisms, making it particularly valuable for document understanding tasks requiring both accuracy and flexibility.