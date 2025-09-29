import json
import argparse
import os
import sys
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle
import numpy as np


class AnnotationVisualizer:
    def __init__(
        self,
        bbox_color="red",
        text_color="red",
        bbox_thickness=2,
        font_size=12,
        show_confidence=False,
        show_area=False,
    ):
        """
        Initialize the annotation visualizer

        Args:
            bbox_color: Color for bounding boxes
            text_color: Color for text labels
            bbox_thickness: Thickness of bounding box lines
            font_size: Font size for labels
            show_confidence: Whether to show confidence scores (if available)
            show_area: Whether to show bounding box areas
        """
        self.bbox_color = bbox_color
        self.text_color = text_color
        self.bbox_thickness = bbox_thickness
        self.font_size = font_size
        self.show_confidence = show_confidence
        self.show_area = show_area

        # Try to load a good font
        self.font = self._load_font(font_size)

    def _load_font(self, size):
        """Try to load a good font, fallback to default if needed"""
        font_paths = [
            "arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/System/Library/Fonts/Arial.ttf",  # macOS
            "/System/Library/Fonts/Helvetica.ttc",  # macOS
        ]

        for font_path in font_paths:
            try:
                return ImageFont.truetype(font_path, size)
            except:
                continue

        # Fallback to default font
        return ImageFont.load_default()

    def load_annotations(self, json_path, image_name):
        """
        Load annotations from JSON file

        Args:
            json_path: Path to JSON annotations file
            image_name: Name of the image to look for

        Returns:
            List of annotation dictionaries
        """
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"JSON file not found: {json_path}")

        try:
            with open(json_path, "r") as f:
                annotations_data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON file: {e}")

        # Handle different JSON formats
        if isinstance(annotations_data, dict):
            if image_name in annotations_data:
                # Format: {"image.png": [{"text": "x", "bbox": [x1,y1,x2,y2]}, ...]}
                annotations = annotations_data[image_name]
            elif "detections" in annotations_data:
                # Format: {"detections": [...]} - from prediction results
                annotations = annotations_data["detections"]
            else:
                # Try to find the image name as a key
                matching_keys = [k for k in annotations_data.keys() if image_name in k]
                if matching_keys:
                    annotations = annotations_data[matching_keys[0]]
                else:
                    raise KeyError(f"Image '{image_name}' not found in JSON file")
        elif isinstance(annotations_data, list):
            # Direct list format
            annotations = annotations_data
        else:
            raise ValueError("Unsupported JSON format")

        if not annotations:
            print(f"Warning: No annotations found for image '{image_name}'")
            return []

        print(f"Loaded {len(annotations)} annotations for '{image_name}'")
        return annotations

    def visualize_pil(self, image_path, annotations, output_path=None):
        """
        Visualize annotations using PIL (lighter, faster)

        Args:
            image_path: Path to the image
            annotations: List of annotation dictionaries
            output_path: Path to save result (optional)

        Returns:
            PIL Image with annotations
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Load image
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)

        print(f"Image size: {image.size}")
        print(f"Drawing {len(annotations)} bounding boxes...")

        # Draw each annotation
        for i, annotation in enumerate(annotations):
            # Extract bounding box
            if "bbox" in annotation:
                bbox = annotation["bbox"]
            elif "bounding_box" in annotation:
                bbox = annotation["bounding_box"]
            else:
                print(f"Warning: No bbox found in annotation {i}")
                continue

            # Ensure bbox has 4 coordinates
            if len(bbox) != 4:
                print(f"Warning: Invalid bbox format in annotation {i}: {bbox}")
                continue

            x1, y1, x2, y2 = bbox

            # Ensure coordinates are within image bounds
            x1 = max(0, min(image.width, x1))
            y1 = max(0, min(image.height, y1))
            x2 = max(0, min(image.width, x2))
            y2 = max(0, min(image.height, y2))

            # Skip invalid boxes
            if x2 <= x1 or y2 <= y1:
                print(f"Warning: Invalid bbox coordinates in annotation {i}")
                continue

            # Draw bounding box
            draw.rectangle(
                [x1, y1, x2, y2], outline=self.bbox_color, width=self.bbox_thickness
            )

            # Prepare label text
            label_parts = []

            # Add main text/symbol
            if "text" in annotation:
                label_parts.append(f"'{annotation['text']}'")
            elif "symbol" in annotation:
                label_parts.append(f"'{annotation['symbol']}'")
            elif "label" in annotation:
                label_parts.append(f"'{annotation['label']}'")

            # Add ID if available
            if "id" in annotation:
                label_parts.append(f"ID:{annotation['id']}")

            # Add confidence if available and requested
            if self.show_confidence and "confidence" in annotation:
                label_parts.append(f"{annotation['confidence']:.2f}")

            # Add area if requested
            if self.show_area:
                area = (x2 - x1) * (y2 - y1)
                label_parts.append(f"A:{area}")

            # Create label text
            if label_parts:
                label_text = " ".join(label_parts)
            else:
                label_text = f"Box {i+1}"

            # Get text bounding box for background
            text_bbox = draw.textbbox((0, 0), label_text, font=self.font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]

            # Position text above the bounding box
            text_x = x1
            text_y = max(0, y1 - text_height - 5)

            # Draw text background
            bg_margin = 2
            draw.rectangle(
                [
                    text_x - bg_margin,
                    text_y - bg_margin,
                    text_x + text_width + bg_margin,
                    text_y + text_height + bg_margin,
                ],
                fill="white",
                outline=self.text_color,
                width=1,
            )

            # Draw text
            draw.text(
                (text_x, text_y), label_text, fill=self.text_color, font=self.font
            )

        # Save if output path provided
        if output_path:
            image.save(output_path)
            print(f"Result saved to: {output_path}")

        return image

    def visualize_matplotlib(
        self, image_path, annotations, output_path=None, figsize=(12, 8)
    ):
        """
        Visualize annotations using matplotlib (more features, better for analysis)

        Args:
            image_path: Path to the image
            annotations: List of annotation dictionaries
            output_path: Path to save result (optional)
            figsize: Figure size for matplotlib
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Load image
        image = Image.open(image_path).convert("RGB")
        image_array = np.array(image)

        # Create matplotlib figure
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        ax.imshow(image_array)
        ax.set_title(
            f"Annotations for {os.path.basename(image_path)} ({len(annotations)} regions)"
        )

        # Color map for different symbols
        colors = plt.cm.Set3(np.linspace(0, 1, len(annotations)))

        print(f"Image size: {image.size}")
        print(f"Drawing {len(annotations)} bounding boxes...")

        # Draw each annotation
        for i, (annotation, color) in enumerate(zip(annotations, colors)):
            # Extract bounding box
            if "bbox" in annotation:
                bbox = annotation["bbox"]
            elif "bounding_box" in annotation:
                bbox = annotation["bounding_box"]
            else:
                print(f"Warning: No bbox found in annotation {i}")
                continue

            if len(bbox) != 4:
                print(f"Warning: Invalid bbox format in annotation {i}: {bbox}")
                continue

            x1, y1, x2, y2 = bbox
            width = x2 - x1
            height = y2 - y1

            # Skip invalid boxes
            if width <= 0 or height <= 0:
                print(f"Warning: Invalid bbox coordinates in annotation {i}")
                continue

            # Create rectangle
            rect = Rectangle(
                (x1, y1),
                width,
                height,
                linewidth=self.bbox_thickness,
                edgecolor=color,
                facecolor="none",
                alpha=0.8,
            )
            ax.add_patch(rect)

            # Prepare label text
            label_parts = []

            if "text" in annotation:
                label_parts.append(f"'{annotation['text']}'")
            elif "symbol" in annotation:
                label_parts.append(f"'{annotation['symbol']}'")
            elif "label" in annotation:
                label_parts.append(f"'{annotation['label']}'")

            if "id" in annotation:
                label_parts.append(f"ID:{annotation['id']}")

            if self.show_confidence and "confidence" in annotation:
                label_parts.append(f"{annotation['confidence']:.2f}")

            if self.show_area:
                area = width * height
                label_parts.append(f"A:{area:.0f}")

            label_text = " ".join(label_parts) if label_parts else f"Box {i+1}"

            # Add text label
            ax.text(
                x1,
                max(0, y1 - 5),
                label_text,
                fontsize=self.font_size,
                color="black",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
            )

        ax.set_xlim(0, image.width)
        ax.set_ylim(image.height, 0)  # Invert y-axis
        ax.axis("off")

        plt.tight_layout()

        # Save if output path provided
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches="tight")
            print(f"Result saved to: {output_path}")

        plt.show()

        return fig, ax

    def print_annotation_summary(self, annotations):
        """Print a summary of the annotations"""
        if not annotations:
            print("No annotations to summarize")
            return

        print(f"\n=== Annotation Summary ===")
        print(f"Total annotations: {len(annotations)}")

        # Count symbols/text
        symbols = []
        for ann in annotations:
            if "text" in ann:
                symbols.append(ann["text"])
            elif "symbol" in ann:
                symbols.append(ann["symbol"])
            elif "label" in ann:
                symbols.append(ann["label"])

        if symbols:
            unique_symbols = set(symbols)
            print(f"Unique symbols: {len(unique_symbols)}")
            print(f"Most common symbols: {', '.join(list(unique_symbols)[:10])}")

        # Bounding box statistics
        areas = []
        for ann in annotations:
            if "bbox" in ann:
                bbox = ann["bbox"]
                if len(bbox) == 4:
                    width = bbox[2] - bbox[0]
                    height = bbox[3] - bbox[1]
                    area = width * height
                    areas.append(area)

        if areas:
            print(
                f"Bbox areas - Min: {min(areas):.0f}, Max: {max(areas):.0f}, Mean: {np.mean(areas):.0f}"
            )


def main():
    parser = argparse.ArgumentParser(
        description="Visualize mathematical expression annotations"
    )
    parser.add_argument("image", help="Path to the image file")
    parser.add_argument("json_file", help="Path to the JSON annotations file")
    parser.add_argument("--output", "-o", help="Output path for the result image")
    parser.add_argument(
        "--method",
        choices=["pil", "matplotlib"],
        default="pil",
        help="Visualization method (pil=faster, matplotlib=more features)",
    )
    parser.add_argument("--bbox-color", default="red", help="Bounding box color")
    parser.add_argument("--text-color", default="red", help="Text color")
    parser.add_argument(
        "--bbox-thickness", type=int, default=2, help="Bounding box thickness"
    )
    parser.add_argument("--font-size", type=int, default=12, help="Font size")
    parser.add_argument(
        "--show-confidence", action="store_true", help="Show confidence scores"
    )
    parser.add_argument(
        "--show-area", action="store_true", help="Show bounding box areas"
    )
    parser.add_argument(
        "--summary", action="store_true", help="Print annotation summary"
    )

    args = parser.parse_args()

    # Validate inputs
    if not os.path.exists(args.image):
        print(f"Error: Image file not found: {args.image}")
        sys.exit(1)

    if not os.path.exists(args.json_file):
        print(f"Error: JSON file not found: {args.json_file}")
        sys.exit(1)

    try:
        # Initialize visualizer
        visualizer = AnnotationVisualizer(
            bbox_color=args.bbox_color,
            text_color=args.text_color,
            bbox_thickness=args.bbox_thickness,
            font_size=args.font_size,
            show_confidence=args.show_confidence,
            show_area=args.show_area,
        )

        # Load annotations
        image_name = os.path.basename(args.image)
        annotations = visualizer.load_annotations(args.json_file, image_name)

        # Print summary if requested
        if args.summary:
            visualizer.print_annotation_summary(annotations)

        # Visualize
        if args.method == "pil":
            result_image = visualizer.visualize_pil(
                args.image, annotations, args.output
            )
            if not args.output:
                result_image.show()
        else:
            visualizer.visualize_matplotlib(args.image, annotations, args.output)

        print(f"Visualization complete!")

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
