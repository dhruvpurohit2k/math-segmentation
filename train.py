"""
Complete CROHME2019 Mathematical Expression Segmentation Solution

This script contains everything needed to:
1. Process CROHME2019 InkML files
2. Generate images and annotations
3. Train a segmentation model
4. Evaluate the results

Usage:
1. Update CROHME_ROOT_DIR with your dataset path
2. Run: python crohme_complete_solution.py
"""

import xml.etree.ElementTree as ET
import json
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
from collections import defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as transforms

# =============================================================================
# CROHME Dataset Processing Classes
# =============================================================================


class CROHMEDatasetProcessor:
    def __init__(self, crohme_root_dir):
        """
        Initialize CROHME dataset processor

        Args:
            crohme_root_dir: Root directory containing CROHME2019 dataset
        """
        self.crohme_root_dir = crohme_root_dir
        self.inkml_dirs = {
            "train": os.path.join(crohme_root_dir, "train"),
            "test": os.path.join(crohme_root_dir, "test"),
            "val": os.path.join(crohme_root_dir, "valid"),
        }

    def parse_inkml_file(self, inkml_path):
        """Parse a single InkML file and extract stroke and symbol information"""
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
            for trace_group in root.findall(".//inkml:traceGroup", ns):
                annotation = trace_group.find('.//inkml:annotation[@type="truth"]', ns)
                if annotation is not None and annotation.text:
                    symbol_text = annotation.text.strip()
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
                    # Calculate bounding box
                    all_coords = []
                    for stroke_id in stroke_ids:
                        if stroke_id in stroke_dict:
                            all_coords.extend(stroke_dict[stroke_id])

                    if all_coords:
                        xs, ys = zip(*all_coords)
                        bbox = [min(xs), min(ys), max(xs), max(ys)]

                        symbols.append(
                            {
                                "symbol": symbol_text,
                                "stroke_ids": stroke_ids,
                                "bbox": bbox,
                                "coordinates": all_coords,
                            }
                        )

            return {
                "strokes": strokes,
                "symbols": symbols,
                "filename": os.path.basename(inkml_path),
            }

        except Exception as e:
            print(f"Error parsing {inkml_path}: {str(e)}")
            return None

    def inkml_to_image(self, inkml_data, image_size=(512, 512), stroke_width=2):
        """Convert InkML stroke data to image"""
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
                norm_coords = []
                for x, y in coords:
                    norm_x = x - min_x + padding
                    norm_y = y - min_y + padding
                    norm_coords.append((norm_x, norm_y))

                for i in range(len(norm_coords) - 1):
                    draw.line(
                        [norm_coords[i], norm_coords[i + 1]],
                        fill="black",
                        width=stroke_width,
                    )

        # Resize to target size
        img = img.resize(image_size, Image.Resampling.LANCZOS)

        return img, (min_x - padding, min_y - padding, width, height)

    def prepare_annotations(self, split="train", output_dir="processed_crohme"):
        """Process CROHME InkML files and create annotations for segmentation"""
        if split not in self.inkml_dirs or not os.path.exists(self.inkml_dirs[split]):
            print(f"Directory not found: {self.inkml_dirs[split]}")
            return None, None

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
            inkml_data = self.parse_inkml_file(inkml_path)

            if not inkml_data or not inkml_data["symbols"]:
                error_count += 1
                continue

            try:
                image, original_bounds = self.inkml_to_image(inkml_data)
                if image is None:
                    error_count += 1
                    continue

                # Save image
                image_name = f"{os.path.splitext(inkml_file)[0]}.png"
                image_path = os.path.join(images_dir, image_name)
                image.save(image_path)

                # Prepare annotations
                image_annotations = []
                orig_min_x, orig_min_y, orig_width, orig_height = original_bounds

                for symbol in inkml_data["symbols"]:
                    orig_bbox = symbol["bbox"]

                    # Normalize to original image bounds
                    x1 = (orig_bbox[0] - orig_min_x) / orig_width
                    y1 = (orig_bbox[1] - orig_min_y) / orig_height
                    x2 = (orig_bbox[2] - orig_min_x) / orig_width
                    y2 = (orig_bbox[3] - orig_min_y) / orig_height

                    # Convert to final image coordinates
                    img_w, img_h = image.size
                    final_x1 = max(0, min(img_w, x1 * img_w))
                    final_y1 = max(0, min(img_h, y1 * img_h))
                    final_x2 = max(0, min(img_w, x2 * img_w))
                    final_y2 = max(0, min(img_h, y2 * img_h))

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

                if image_annotations:
                    annotations[image_name] = image_annotations
                    processed_count += 1
                else:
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

        return annotations_file, images_dir


# =============================================================================
# Segmentation Model Classes
# =============================================================================


class MathExpressionDataset(Dataset):
    def __init__(self, image_dir, annotation_file, transform=None, img_size=(512, 512)):
        self.image_dir = image_dir
        self.transform = transform
        self.img_size = img_size

        with open(annotation_file, "r") as f:
            self.annotations = json.load(f)

        self.image_names = list(self.annotations.keys())

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        img_name = self.image_names[idx]
        img_path = os.path.join(self.image_dir, img_name)

        # Load image
        image = Image.open(img_path).convert("RGB")
        orig_w, orig_h = image.size

        # Resize image
        image = image.resize(self.img_size)

        if self.transform:
            image = self.transform(image)

        # Create segmentation mask
        mask = torch.zeros((1, self.img_size[1], self.img_size[0]), dtype=torch.float32)
        boxes = []
        labels = []

        for annotation in self.annotations[img_name]:
            bbox = annotation["bbox"]
            text = annotation["text"]

            # Scale bbox to new image size
            x1 = int(bbox[0] * self.img_size[0] / orig_w)
            y1 = int(bbox[1] * self.img_size[1] / orig_h)
            x2 = int(bbox[2] * self.img_size[0] / orig_w)
            y2 = int(bbox[3] * self.img_size[1] / orig_h)

            # Fill mask region
            mask[0, y1:y2, x1:x2] = 1.0

            boxes.append([x1, y1, x2, y2])
            labels.append(text)

        return {
            "image": image,
            "mask": mask,
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": labels,
            "img_name": img_name,
        }


class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super(UNet, self).__init__()

        # Encoder
        self.enc1 = self.conv_block(in_channels, 64)
        self.enc2 = self.conv_block(64, 128)
        self.enc3 = self.conv_block(128, 256)
        self.enc4 = self.conv_block(256, 512)

        # Bottleneck
        self.bottleneck = self.conv_block(512, 1024)

        # Decoder
        self.upconv4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = self.conv_block(1024, 512)

        self.upconv3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = self.conv_block(512, 256)

        self.upconv2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = self.conv_block(256, 128)

        self.upconv1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = self.conv_block(128, 64)

        # Final layer
        self.final = nn.Conv2d(64, out_channels, 1)

    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))

        # Bottleneck
        b = self.bottleneck(F.max_pool2d(e4, 2))

        # Decoder
        d4 = self.upconv4(b)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)

        d3 = self.upconv3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.upconv2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.upconv1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        return torch.sigmoid(self.final(d1))


def custom_collate_fn(batch):
    """Custom collate function to handle variable number of bounding boxes"""
    images = torch.stack([item["image"] for item in batch])
    masks = torch.stack([item["mask"] for item in batch])

    # Keep boxes and labels as lists since they have variable lengths
    boxes = [item["boxes"] for item in batch]
    labels = [item["labels"] for item in batch]
    img_names = [item["img_name"] for item in batch]

    return {
        "image": images,
        "mask": masks,
        "boxes": boxes,
        "labels": labels,
        "img_name": img_names,
    }


class MathTextSegmentationModel:
    def __init__(
        self, img_size=(512, 512), device="cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.device = device
        self.img_size = img_size

        # Initialize model
        self.model = UNet(in_channels=3, out_channels=1).to(device)

        # Transforms
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

        self.criterion = nn.BCELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)

    def train_model(self, train_dataset, val_dataset=None, epochs=50, batch_size=8):
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=custom_collate_fn,
        )

        if val_dataset:
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=custom_collate_fn,
            )

        for epoch in range(epochs):
            # Training
            self.model.train()
            train_loss = 0

            for batch in train_loader:
                images = batch["image"].to(self.device)
                masks = batch["mask"].to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(images)

                loss = self.criterion(outputs, masks)
                loss.backward()
                self.optimizer.step()

                train_loss += loss.item()

            avg_train_loss = train_loss / len(train_loader)

            # Validation
            if val_dataset:
                self.model.eval()
                val_loss = 0

                with torch.no_grad():
                    for batch in val_loader:
                        images = batch["image"].to(self.device)
                        masks = batch["mask"].to(self.device)

                        outputs = self.model(images)
                        loss = self.criterion(outputs, masks)
                        val_loss += loss.item()

                avg_val_loss = val_loss / len(val_loader)
                print(
                    f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}"
                )
            else:
                print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}")

    def segment_image(self, image_path, threshold=0.5, min_area=100):
        """Segment text regions from a mathematical expression image"""
        # Load and preprocess image
        image = Image.open(image_path).convert("RGB")
        orig_w, orig_h = image.size

        # Resize for model
        image_resized = image.resize(self.img_size)
        input_tensor = self.transform(image_resized).unsqueeze(0).to(self.device)

        # Get segmentation mask
        self.model.eval()
        with torch.no_grad():
            mask = self.model(input_tensor)
            mask = mask.squeeze().cpu().numpy()

        # Post-process mask
        binary_mask = (mask > threshold).astype(np.uint8)

        # Find connected components
        contours, _ = cv2.findContours(
            binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue

            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)

            # Scale back to original image size
            x1 = int(x * orig_w / self.img_size[0])
            y1 = int(y * orig_h / self.img_size[1])
            x2 = int((x + w) * orig_w / self.img_size[0])
            y2 = int((y + h) * orig_h / self.img_size[1])

            # Calculate confidence
            confidence = np.mean(mask[y : y + h, x : x + w])

            detections.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "confidence": float(confidence),
                    "area": area,
                }
            )

        # Sort by confidence
        detections.sort(key=lambda x: x["confidence"], reverse=True)

        return detections

    def save_model(self, path):
        torch.save(self.model.state_dict(), path)

    def load_model(self, path):
        self.model.load_state_dict(torch.load(path, map_location=self.device))


# =============================================================================
# Complete Training Pipeline
# =============================================================================


class CROHMETrainingPipeline:
    def __init__(self, crohme_root_dir, output_dir="processed_crohme"):
        self.crohme_root_dir = crohme_root_dir
        self.output_dir = output_dir
        self.processor = CROHMEDatasetProcessor(crohme_root_dir)

    def prepare_complete_dataset(self):
        """Prepare the complete CROHME dataset for training"""
        print("Preparing CROHME2019 dataset...")

        dataset_info = {}

        for split in ["train", "test"]:
            print(f"\nProcessing {split} split...")

            annotations_file, images_dir = self.processor.prepare_annotations(
                split=split, output_dir=self.output_dir
            )

            if annotations_file and os.path.exists(annotations_file):
                dataset_info[split] = {
                    "annotations_file": annotations_file,
                    "images_dir": images_dir,
                }

        return dataset_info

    def create_datasets(self, dataset_info, val_split=0.15):
        """Create PyTorch datasets from processed CROHME data"""
        model = MathTextSegmentationModel()
        datasets = {}

        # Create training dataset
        if "train" in dataset_info:
            train_dataset = MathExpressionDataset(
                image_dir=dataset_info["train"]["images_dir"],
                annotation_file=dataset_info["train"]["annotations_file"],
                transform=model.transform,
            )

            # Split training into train and validation
            train_size = int((1 - val_split) * len(train_dataset))
            val_size = len(train_dataset) - train_size

            train_dataset, val_dataset = random_split(
                train_dataset,
                [train_size, val_size],
                generator=torch.Generator().manual_seed(42),
            )

            datasets["train"] = train_dataset
            datasets["val"] = val_dataset

            print(f"Training dataset size: {len(train_dataset)}")
            print(f"Validation dataset size: {len(val_dataset)}")

        # Create test dataset
        if "test" in dataset_info:
            test_dataset = MathExpressionDataset(
                image_dir=dataset_info["test"]["images_dir"],
                annotation_file=dataset_info["test"]["annotations_file"],
                transform=model.transform,
            )

            datasets["test"] = test_dataset
            print(f"Test dataset size: {len(test_dataset)}")

        return datasets, model

    def train_model(
        self,
        datasets,
        model,
        epochs=50,
        batch_size=8,
        model_save_path="crohme_segmentation_model.pth",
    ):
        """Train the segmentation model on CROHME data"""
        print(f"\nStarting training for {epochs} epochs...")
        print(f"Device: {model.device}")

        model.train_model(
            train_dataset=datasets["train"],
            val_dataset=datasets.get("val", None),
            epochs=epochs,
            batch_size=batch_size,
        )

        model.save_model(model_save_path)
        print(f"\nModel saved to: {model_save_path}")

        return model

    def run_complete_pipeline(self, epochs=30, batch_size=4, val_split=0.2):
        """Run the complete pipeline"""
        print("=" * 60)
        print("CROHME2019 Mathematical Expression Segmentation Pipeline")
        print("=" * 60)

        # Step 1: Prepare dataset
        dataset_info = self.prepare_complete_dataset()

        if not dataset_info:
            print("No dataset found! Please check your CROHME2019 directory path.")
            return None

        # Step 2: Create PyTorch datasets
        datasets, model = self.create_datasets(dataset_info, val_split=val_split)

        # Step 3: Train model
        trained_model = self.train_model(
            datasets, model, epochs=epochs, batch_size=batch_size
        )

        print("\nPipeline complete!")
        return trained_model


# =============================================================================
# Main Function
# =============================================================================


def main():
    # IMPORTANT: Update this path to your CROHME2019 dataset directory
    CROHME_ROOT_DIR = "../math-seg/dataset/crohme2019/crohme2019/"

    # Verify the directory exists
    if not os.path.exists(CROHME_ROOT_DIR):
        print(f"Error: CROHME directory not found at {CROHME_ROOT_DIR}")
        print("Please update the CROHME_ROOT_DIR variable in the script.")
        print("\nExpected directory structure:")
        print("CROHME2019/")
        print("├── TrainINKML/")
        print("├── TestINKML/")
        print("└── ValidationINKML/ (optional)")
        return

    # Create and run pipeline
    pipeline = CROHMETrainingPipeline(CROHME_ROOT_DIR)

    # Run complete pipeline
    trained_model = pipeline.run_complete_pipeline(
        epochs=20,  # Adjust as needed
        batch_size=4,  # Adjust based on GPU memory
        val_split=0.2,  # 20% validation split
    )

    if trained_model:
        print("\nTraining complete! You can now use the model:")
        print("detections = trained_model.segment_image('your_image.png')")
        print("Model saved as 'crohme_segmentation_model.pth'")


if __name__ == "__main__":
    main()
