# DeepSeek-OCR Bounding Box and Text Extraction Fix

## Problems Fixed
1. The bounding box visualization in `DeepSeek-OCR-master/DeepSeek-OCR-hf/run_dpsk_ocr_gradle.py` was not working, showing no bounding boxes even when the model detected text regions.
2. The complete text extraction was failing - only text within `<|ref|>` tags was being extracted, not the full OCR output.

## Root Causes Identified
1. The parsing function only handled separate `<|ref|>` and `<|det|>` tags, not combined patterns like `<|ref|>text<|/ref|><|det|>coords<|/det|>`
2. The coordinate scaling was not implemented - the model outputs normalized coordinates (0-999) that need to be scaled to image dimensions
3. The prompts were missing the `<|grounding|>` token for the "Free OCR" option, which is required to enable bounding box detection
4. Text extraction was incomplete - only extracting text from ref/det patterns but not plain text in the output

## Fixes Applied

### 1. Enhanced `parse_detection_output()` Function
- Added support for combined ref/det patterns using regex: `r'(<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>)'`
- Added handling for different coordinate formats:
  - Rectangle format: `[[x1,y1,x2,y2], ...]` - converted to polygon format
  - Polygon format: `[x1,y1,x2,y2,x3,y3,x4,y4]` - used directly
- Fixed text extraction to include both tagged and untagged text:
  - Extracts text from `<|ref|>` tags
  - Also extracts plain text not wrapped in special tags
  - Avoids duplicate extraction of already processed ref/det patterns
- Kept the original parsing method as a fallback

### 2. Enhanced `draw_bounding_boxes()` Function
- Added coordinate scaling logic to handle normalized coordinates (0-999 range)
- Automatically detects if coordinates need scaling based on the maximum coordinate value
- Scales coordinates to actual image dimensions when needed

### 3. Updated Prompts
- Added `<|grounding|>` token to all prompt types to ensure bounding box detection
- Modified "Free OCR" prompt to include the grounding token
- Ensured custom prompts include the grounding token if not already present

### 4. Added Debug Information
- Added console output to show:
  - Raw model output (first 500 characters)
  - Parsed text content (first 200 characters)
  - Number of parsed bounding boxes
  - Sample bounding box coordinates
- Updated UI messages to inform users about debug information

### 5. Updated UI Documentation
- Improved tooltips and help text to explain bounding box requirements
- Added information about the grounding token requirement
- Updated the tips section to mention debug output

## Testing
Created `test_bounding_boxes.py` to verify the fixes:
- Tests parsing of different input formats
- Tests text extraction from mixed content (ref/det patterns and plain text)
- Tests drawing with normalized and absolute coordinates
- Tests handling of empty bounding box lists
- Generates test images to verify visualization

## Usage
1. Run the updated script: `python DeepSeek-OCR-master/DeepSeek-OCR-hf/run_dpsk_ocr_gradle.py`
2. Upload an image and process it with any prompt type
3. Check the console output for debug information if bounding boxes or text don't appear correctly
4. The "Show Bounding Boxes" checkbox is enabled by default

## Notes
- All prompts now include the `<|grounding|>` token to ensure bounding box detection
- The script handles both normalized coordinates (0-999) and absolute pixel coordinates
- Complete text extraction now works for both tagged and untagged text
- Debug information is printed to the console to help troubleshoot any remaining issues