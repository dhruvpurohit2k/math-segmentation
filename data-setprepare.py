import xml.etree.ElementTree as ET
import json
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
from collections import defaultdict
import re


class CROHMEDatasetProcessor:
    def __init__(self, crohme_root_dir):
        """
        Initialize CROHME dataset processor

        Args:
            crohme_root_dir: Root directory containing CROHME2019 dataset
                Expected structure:
                crohme_root_dir/
                ├── TrainINKML/
                ├── TestINKML/
                ├── ValidationINKML/ (optional)
                └── ...
        """
        self.crohme_root_dir = crohme_root_dir
        self.inkml_dirs = {
            "train": os.path.join(crohme_root_dir, "train"),
            "test": os.path.join(crohme_root_dir, "test"),
            "val": os.path.join(crohme_root_dir, "valid"),
        }

    def parse_inkml_file(self, inkml_path):
        """
        Parse a single InkML file and extract stroke and symbol information

        Returns:
            dict: Contains strokes, symbols, and ground truth
        """
        try:
            tree = ET.parse(inkml_path)
            root = tree.getroot()

            # Define namespace
            ns = {"inkml": "http://www.w3.org/2003/InkML"}

            # Extract strokes
            strokes = []
            stroke_dict = {}

            for trace in root.findall(".//inkml:trace", ns):
                stroke_id = trace.get("id")
                coordinates_text = trace.text.strip() if trace.text else ""

                if coordinates_text:
                    # Parse coordinates (format: "x1 y1, x2 y2, ...")
                    coords = []
                    for coord_pair in coordinates_text.split(","):
                        if coord_pair.strip():
                            try:
                                x, y = map(float, coord_pair.strip().split())
                                coords.append([x, y])
                            except:
                                continue

                    if coords:
                        strokes.append({"id": stroke_id, "coordinates": coords})
                        stroke_dict[stroke_id] = coords

            # Extract symbol annotations
            symbols = []

            # Look for traceGroup elements (symbols)
            for trace_group in root.findall(".//inkml:traceGroup", ns):
                symbol_info = {}

                # Get symbol annotation
                annotation = trace_group.find('.//inkml:annotation[@type="truth"]', ns)
                if annotation is not None and annotation.text:
                    symbol_info["symbol"] = annotation.text.strip()
                else:
                    continue

                # Get associated stroke IDs
                trace_refs = trace_group.findall(".//inkml:traceView", ns)
                stroke_ids = []
                for trace_ref in trace_refs:
                    trace_id = trace_ref.get("traceDataRef")
                    if trace_id:
                        stroke_ids.append(trace_id)

                if stroke_ids:
                    # Calculate bounding box for this symbol
                    all_coords = []
                    for stroke_id in stroke_ids:
                        if stroke_id in stroke_dict:
                            all_coords.extend(stroke_dict[stroke_id])

                    if all_coords:
                        xs, ys = zip(*all_coords)
                        bbox = [min(xs), min(ys), max(xs), max(ys)]

                        symbols.append(
                            {
                                "symbol": symbol_info["symbol"],
                                "stroke_ids": stroke_ids,
                                "bbox": bbox,
                                "coordinates": all_coords,
                            }
                        )

            # Get ground truth expression
            ground_truth = ""
            truth_annotation = root.find('.//inkml:annotation[@type="truth"]', ns)
            if truth_annotation is not None and truth_annotation.text:
                ground_truth = truth_annotation.text.strip()

            return {
                "strokes": strokes,
                "symbols": symbols,
                "ground_truth": ground_truth,
                "filename": os.path.basename(inkml_path),
            }

        except Exception as e:
            print(f"Error parsing {inkml_path}: {str(e)}")
            return None

    def inkml_to_image(self, inkml_data, image_size=(512, 512), stroke_width=2):
        """
        Convert InkML stroke data to image
        """
        if not inkml_data or not inkml_data["strokes"]:
            return None

        # Get all coordinates to determine bounds
        all_coords = []
        for stroke in inkml_data["strokes"]:
            all_coords.extend(stroke["coordinates"])

        if not all_coords:
            return None

        xs, ys = zip(*all_coords)
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        # Add padding
        padding = 20
        width = max_x - min_x + 2 * padding
        height = max_y - min_y + 2 * padding

        # Create image
        img = Image.new("RGB", (int(width), int(height)), "white")
        draw = ImageDraw.Draw(img)

        # Draw strokes
        for stroke in inkml_data["strokes"]:
            coords = stroke["coordinates"]
            if len(coords) > 1:
                # Normalize coordinates
                norm_coords = []
                for x, y in coords:
                    norm_x = x - min_x + padding
                    norm_y = y - min_y + padding
                    norm_coords.append((norm_x, norm_y))

                # Draw stroke
                for i in range(len(norm_coords) - 1):
                    draw.line(
                        [norm_coords[i], norm_coords[i + 1]],
                        fill="black",
                        width=stroke_width,
                    )

        # Resize to target size
        img = img.resize(image_size, Image.Resampling.LANCZOS)

        return img, (
            min_x - padding,
            min_y - padding,
            width,
            height,
        )  # Return original bounds

    def prepare_annotations(self, split="train", output_dir="processed_crohme"):
        """
        Process CROHME InkML files and create annotations for segmentation
        """
        if split not in self.inkml_dirs or not os.path.exists(self.inkml_dirs[split]):
            print(f"Directory not found: {self.inkml_dirs[split]}")
            return

        # Create output directories
        images_dir = os.path.join(output_dir, f"{split}_images")
        annotations_file = os.path.join(output_dir, f"{split}_annotations.json")

        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(output_dir, exist_ok=True)

        annotations = {}
        processed_count = 0
        error_count = 0

        # Process all InkML files
        inkml_files = [
            f for f in os.listdir(self.inkml_dirs[split]) if f.endswith(".inkml")
        ]

        print(f"Processing {len(inkml_files)} InkML files for {split} split...")

        for i, inkml_file in enumerate(inkml_files):
            if i % 100 == 0:
                print(f"Processed {i}/{len(inkml_files)} files...")

            inkml_path = os.path.join(self.inkml_dirs[split], inkml_file)

            # Parse InkML
            inkml_data = self.parse_inkml_file(inkml_path)

            if not inkml_data or not inkml_data["symbols"]:
                error_count += 1
                continue

            # Convert to image
            try:
                image, original_bounds = self.inkml_to_image(inkml_data)
                if image is None:
                    error_count += 1
                    continue

                # Save image
                image_name = f"{os.path.splitext(inkml_file)[0]}.png"
                image_path = os.path.join(images_dir, image_name)
                image.save(image_path)

                # Prepare annotations for this image
                image_annotations = []

                orig_min_x, orig_min_y, orig_width, orig_height = original_bounds

                for symbol in inkml_data["symbols"]:
                    # Convert original coordinates to image coordinates
                    orig_bbox = symbol["bbox"]

                    # Normalize to original image bounds
                    x1 = (orig_bbox[0] - orig_min_x) / orig_width
                    y1 = (orig_bbox[1] - orig_min_y) / orig_height
                    x2 = (orig_bbox[2] - orig_min_x) / orig_width
                    y2 = (orig_bbox[3] - orig_min_y) / orig_height

                    # Convert to final image coordinates (512x512)
                    img_w, img_h = image.size
                    final_x1 = max(0, min(img_w, x1 * img_w))
                    final_y1 = max(0, min(img_h, y1 * img_h))
                    final_x2 = max(0, min(img_w, x2 * img_w))
                    final_y2 = max(0, min(img_h, y2 * img_h))

                    # Only add if bbox is valid
                    if final_x2 > final_x1 and final_y2 > final_y1:
                        image_annotations.append(
                            {
                                "text": symbol["symbol"],
                                "bbox": [
                                    int(final_x1),
                                    int(final_y1),
                                    int(final_x2),
                                    int(final_y2),
                                ],
                            }
                        )

                if image_annotations:  # Only save if we have valid annotations
                    annotations[image_name] = image_annotations
                    processed_count += 1
                else:
                    # Remove the image if no valid annotations
                    os.remove(image_path)
                    error_count += 1

            except Exception as e:
                print(f"Error processing {inkml_file}: {str(e)}")
                error_count += 1
                continue

        # Save annotations
        with open(annotations_file, "w") as f:
            json.dump(annotations, f, indent=2)

        print(f"\nProcessing complete for {split} split:")
        print(f"- Successfully processed: {processed_count} files")
        print(f"- Errors: {error_count} files")
        print(f"- Images saved to: {images_dir}")
        print(f"- Annotations saved to: {annotations_file}")

        return annotations_file, images_dir

    def analyze_dataset(self, annotations_file):
        """
        Analyze the prepared dataset and show statistics
        """
        with open(annotations_file, "r") as f:
            annotations = json.load(f)

        total_images = len(annotations)
        total_symbols = sum(len(ann) for ann in annotations.values())

        # Count symbol types
        symbol_counts = defaultdict(int)
        bbox_areas = []

        for image_annotations in annotations.values():
            for annotation in image_annotations:
                symbol_counts[annotation["text"]] += 1
                bbox = annotation["bbox"]
                area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                bbox_areas.append(area)

        print(f"\nDataset Statistics:")
        print(f"- Total images: {total_images}")
        print(f"- Total symbol instances: {total_symbols}")
        print(f"- Average symbols per image: {total_symbols/total_images:.2f}")
        print(f"- Unique symbol types: {len(symbol_counts)}")

        # Most common symbols
        print(f"\nTop 20 most common symbols:")
        for symbol, count in sorted(
            symbol_counts.items(), key=lambda x: x[1], reverse=True
        )[:20]:
            print(f"  '{symbol}': {count} instances")

        # Bounding box statistics
        if bbox_areas:
            print(f"\nBounding box area statistics:")
            print(f"- Mean area: {np.mean(bbox_areas):.1f} pixels")
            print(f"- Median area: {np.median(bbox_areas):.1f} pixels")
            print(f"- Min area: {np.min(bbox_areas):.1f} pixels")
            print(f"- Max area: {np.max(bbox_areas):.1f} pixels")

    def visualize_sample(self, images_dir, annotations_file, num_samples=5):
        """
        Visualize some sample images with annotations
        """
        with open(annotations_file, "r") as f:
            annotations = json.load(f)

        image_names = list(annotations.keys())[:num_samples]

        fig, axes = plt.subplots(1, len(image_names), figsize=(20, 4))
        if len(image_names) == 1:
            axes = [axes]

        for i, image_name in enumerate(image_names):
            image_path = os.path.join(images_dir, image_name)

            if os.path.exists(image_path):
                # Load and display image
                img = Image.open(image_path)
                axes[i].imshow(img)
                axes[i].set_title(f"Image: {image_name}")
                axes[i].axis("off")

                # Draw bounding boxes
                for annotation in annotations[image_name]:
                    bbox = annotation["bbox"]
                    rect = plt.Rectangle(
                        (bbox[0], bbox[1]),
                        bbox[2] - bbox[0],
                        bbox[3] - bbox[1],
                        linewidth=2,
                        edgecolor="red",
                        facecolor="none",
                    )
                    axes[i].add_patch(rect)

                    # Add text label
                    axes[i].text(
                        bbox[0],
                        bbox[1] - 5,
                        annotation["text"],
                        color="red",
                        fontsize=8,
                        fontweight="bold",
                    )

        plt.tight_layout()
        plt.show()


def main():
    # Set your CROHME2019 dataset path here
    crohme_root = "../math-seg/dataset/crohme2019/crohme2019/"  # Update this path!

    # Initialize processor
    processor = CROHMEDatasetProcessor(crohme_root)

    # Process each split
    for split in ["train", "test"]:  # Add 'val' if you have validation set
        print(f"\n{'='*50}")
        print(f"Processing {split.upper()} split")
        print(f"{'='*50}")

        annotations_file, images_dir = processor.prepare_annotations(
            split=split, output_dir="processed_crohme"
        )

        if annotations_file and os.path.exists(annotations_file):
            # Analyze the dataset
            processor.analyze_dataset(annotations_file)

            # Visualize some samples
            print(f"\nVisualizing sample images from {split} split...")
            processor.visualize_sample(images_dir, annotations_file, num_samples=3)


if __name__ == "__main__":
    main()
