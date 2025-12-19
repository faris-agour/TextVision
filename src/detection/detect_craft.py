# src/detect_craft.py

import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from craft_text_detector import Craft


def main(image_path: str):
    image_path = Path(image_path)
    if not image_path.exists():
        print(f"Error: Image not found: {image_path}")
        sys.exit(1)

    # Load image for visualization
    image = Image.open(image_path).convert("RGB")

    # Initialize CRAFT model
    craft = Craft(
        output_dir=None,          # Don't save crops automatically
        crop_type="box",          # Use rectangular boxes (easier to handle)
        cuda=True,                # Set to False if no GPU
        text_threshold=0.8,
        link_threshold=0.6,
        low_text=0.4,
    )

    # Perform text detection
    # Passing the path as string is usually the most stable
    prediction_result = craft.detect_text(str(image_path))

    # Alternative (if needed):
    # image_np = np.array(image)
    # prediction_result = craft.detect_text(image_np)

    # Extract bounding boxes
    raw_boxes = prediction_result.get("boxes", [])

    # Clean and validate boxes
    clean_boxes = []
    for box in raw_boxes:
        if box is None:
            continue
        box_array = np.array(box)
        if box_array.shape == (8,):  # Sometimes comes flattened
            box_array = box_array.reshape((4, 2))
        if box_array.shape == (4, 2):
            clean_boxes.append(box_array.astype(int))

    print(f"Detected text regions: {len(clean_boxes)}")
    for i, box in enumerate(clean_boxes[:10]):
        print(f"Box {i}: {box.tolist()}")

    # Draw bounding boxes on the image
    vis_image = image.copy()
    draw = ImageDraw.Draw(vis_image)
    for box in clean_boxes:
        # Flatten to list of coordinates for polygon drawing
        polygon = box.flatten().tolist()
        draw.polygon(polygon, outline="red", width=4)

    # Save visualized output
    output_path = image_path.with_name(image_path.stem + "_detected.jpg")
    vis_image.save(output_path)
    print(f"Visualization saved to: {output_path}")

    # Clean up memory
    craft.unload_craftnet_model()
    craft.unload_refinenet_model()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m src.detect_craft <path_to_image>")
        sys.exit(1)
    
    main(sys.argv[1])