#!/usr/bin/env python3
"""
Test script to verify bounding box detection and visualization
"""

import sys
import os

sys.path.append(
    os.path.join(os.path.dirname(__file__), "..", "DeepSeek-OCR-master/DeepSeek-OCR-hf")
)

from run_dpsk_ocr_gradle import parse_detection_output, draw_bounding_boxes
from PIL import Image, ImageDraw
import numpy as np


def test_parse_detection_output():
    """Test the parse_detection_output function with different output formats"""

    # Test case 1: Combined ref/det pattern (like vLLM version)
    test_input1 = """
    Some text here
    <|ref|>Sample text<|/ref|><|det|>[[100,100,200,150]]<|/det|>
    More text
    <|ref|>Another text<|/ref|><|det|>[[300,200,400,250]]<|/det|>
    """

    bboxes1, text1 = parse_detection_output(test_input1)
    print("Test 1 - Combined ref/det pattern:")
    print(f"Text: {text1}")
    print(f"Bounding boxes: {bboxes1}")
    print()

    # Test case 2: Separate ref/det tags (original format)
    test_input2 = """
    <|ref|>Sample text<|/ref|>
    <|det|>[100,100,200,100,200,150,100,150]<|/det|>
    <|ref|>Another text<|/ref|>
    <|det|>[300,200,400,200,400,250,300,250]<|/det|>
    """

    bboxes2, text2 = parse_detection_output(test_input2)
    print("Test 2 - Separate ref/det tags:")
    print(f"Text: {text2}")
    print(f"Bounding boxes: {bboxes2}")
    print()

    # Test case 3: No bounding boxes
    test_input3 = "Just plain text without any bounding box information"

    bboxes3, text3 = parse_detection_output(test_input3)
    print("Test 3 - No bounding boxes:")
    print(f"Text: {text3}")
    print(f"Bounding boxes: {bboxes3}")
    print()

    return bboxes1, bboxes2, bboxes3


def test_draw_bounding_boxes():
    """Test the draw_bounding_boxes function"""

    # Create a test image
    img = Image.new("RGB", (500, 300), color="white")

    # Test case 1: Normalized coordinates (0-999)
    bboxes_normalized = [
        [100, 100, 200, 100, 200, 150, 100, 150],  # Should be scaled
        [300, 200, 400, 200, 400, 250, 300, 250],  # Should be scaled
    ]

    img_with_boxes1 = draw_bounding_boxes(img.copy(), bboxes_normalized)
    img_with_boxes1.save("test_normalized_boxes.jpg")
    print("Saved test image with normalized coordinates: test_normalized_boxes.jpg")

    # Test case 2: Absolute coordinates
    bboxes_absolute = [
        [50, 50, 150, 50, 150, 100, 50, 100],  # Should not be scaled
        [200, 150, 300, 150, 300, 200, 200, 200],  # Should not be scaled
    ]

    img_with_boxes2 = draw_bounding_boxes(img.copy(), bboxes_absolute)
    img_with_boxes2.save("test_absolute_boxes.jpg")
    print("Saved test image with absolute coordinates: test_absolute_boxes.jpg")

    # Test case 3: Empty bounding boxes
    img_with_boxes3 = draw_bounding_boxes(img.copy(), [])
    img_with_boxes3.save("test_empty_boxes.jpg")
    print("Saved test image with no bounding boxes: test_empty_boxes.jpg")


if __name__ == "__main__":
    print("Testing bounding box detection and visualization...\n")

    # Test parsing
    bboxes1, bboxes2, bboxes3 = test_parse_detection_output()

    # Test drawing
    test_draw_bounding_boxes()

    print("\nAll tests completed. Check the generated test images and console output.")
