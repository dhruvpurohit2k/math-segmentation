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
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp
from tqdm import tqdm
import pickle
import h5py

# =============================================================================
# Optimized Dataset Processing
# =============================================================================


class OptimizedCROHMEProcessor:
    def __init__(self, crohme_root_dir, num_workers=None):
        """
        Initialize optimized CROHME dataset processor

        Args:
            crohme_root_dir: Root directory containing CROHME2019 dataset
            num_workers: Number of parallel workers (default: CPU count)
        """
        self.crohme_root_dir = crohme_root_dir
        self.num_workers = num_workers or min(mp.cpu_count(), 8)
        self.inkml_dirs = {
            "train": os.path.join(crohme_root_dir, "train"),
            "test": os.path.join(crohme_root_dir, "test"),
            "val": os.path.join(crohme_root_dir, "valid"),
        }

    def parse_inkml_file(self, inkml_path):
        """Parse a single InkML file - optimized version"""
        try:
            tree = ET.parse(inkml_path)
            root = tree.getroot()

            ns = {"inkml": "http://www.w3.org/2003/InkML"}

            # Extract strokes more efficiently
            strokes = []
            stroke_dict = {}

            for trace in root.findall(".//inkml:trace", ns):
                stroke_id = trace.get("id")
                coordinates_text = trace.text.strip() if trace.text else ""

                if coordinates_text:
                    # Vectorized coordinate parsing
                    coord_pairs = coordinates_text.replace(",", " ").split()
                    if len(coord_pairs) >= 2:
                        coords = np.array(coord_pairs, dtype=np.float32).reshape(-1, 2)
                        if coords.shape[0] > 0:
                            strokes.append({"id": stroke_id, "coordinates": coords})
                            stroke_dict[stroke_id] = coords

            # Extract symbols more efficiently
            symbols = []
            for trace_group in root.findall(".//inkml:traceGroup", ns):
                annotation = trace_group.find('.//inkml:annotation[@type="truth"]', ns)
                if annotation is not None and annotation.text:
                    symbol_text = annotation.text.strip()
                else:
                    continue

                # Get stroke IDs
                trace_refs = trace_group.findall(".//inkml:traceView", ns)
                stroke_ids = [
                    tr.get("traceDataRef")
                    for tr in trace_refs
                    if tr.get("traceDataRef")
                ]

                if stroke_ids:
                    # Vectorized bbox calculation
                    all_coords = []
                    for stroke_id in stroke_ids:
                        if stroke_id in stroke_dict:
                            all_coords.append(stroke_dict[stroke_id])

                    if all_coords:
                        coords_array = np.vstack(all_coords)
                        bbox = [
                            coords_array[:, 0].min(),
                            coords_array[:, 1].min(),
                            coords_array[:, 0].max(),
                            coords_array[:, 1].max(),
                        ]

                        symbols.append(
                            {
                                "symbol": symbol_text,
                                "stroke_ids": stroke_ids,
                                "bbox": bbox,
                                "coordinates": coords_array,
                            }
                        )

            return {
                "strokes": strokes,
                "symbols": symbols,
                "filename": os.path.basename(inkml_path),
            }

        except Exception as e:
            return None

    def inkml_to_image_array(self, inkml_data, image_size=(512, 512), stroke_width=2):
        """Convert InkML to numpy array - much faster than PIL"""
        if not inkml_data or not inkml_data["strokes"]:
            return None, None

        # Get all coordinates
        all_coords = []
        for stroke in inkml_data["strokes"]:
            all_coords.append(stroke["coordinates"])

        if not all_coords:
            return None, None

        coords_array = np.vstack(all_coords)

        # Calculate bounds
        min_x, min_y = coords_array.min(axis=0)
        max_x, max_y = coords_array.max(axis=0)

        padding = 20
        width = max_x - min_x + 2 * padding
        height = max_y - min_y + 2 * padding

        # Create image array directly
        img_array = np.ones((int(height), int(width), 3), dtype=np.uint8) * 255

        # Draw strokes using OpenCV (much faster)
        for stroke in inkml_data["strokes"]:
            coords = stroke["coordinates"]
            if len(coords) > 1:
                # Normalize coordinates
                norm_coords = coords - np.array([min_x, min_y]) + padding
                norm_coords = norm_coords.astype(np.int32)

                # Draw stroke
                for i in range(len(norm_coords) - 1):
                    cv2.line(
                        img_array,
                        tuple(norm_coords[i]),
                        tuple(norm_coords[i + 1]),
                        (0, 0, 0),
                        stroke_width,
                    )

        # Resize using OpenCV
        img_array = cv2.resize(img_array, image_size, interpolation=cv2.INTER_LINEAR)

        return img_array, (min_x - padding, min_y - padding, width, height)

    def create_mask_vectorized(self, symbols, original_bounds, image_size=(512, 512)):
        """Create segmentation mask using vectorized operations"""
        mask = np.zeros(image_size[::-1], dtype=np.float32)  # (height, width)

        if not symbols:
            return mask

        orig_min_x, orig_min_y, orig_width, orig_height = original_bounds

        # Vectorized coordinate transformation
        bboxes = np.array([symbol["bbox"] for symbol in symbols])

        # Normalize to [0, 1]
        normalized = (
            bboxes - np.array([orig_min_x, orig_min_y, orig_min_x, orig_min_y])
        ) / np.array([orig_width, orig_height, orig_width, orig_height])

        # Scale to image size
        scaled = normalized * np.array(
            [image_size[0], image_size[1], image_size[0], image_size[1]]
        )
        scaled = np.clip(
            scaled,
            0,
            np.array(
                [
                    image_size[0] - 1,
                    image_size[1] - 1,
                    image_size[0] - 1,
                    image_size[1] - 1,
                ]
            ),
        )
        scaled = scaled.astype(np.int32)

        # Fill mask regions
        for bbox in scaled:
            x1, y1, x2, y2 = bbox
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 1.0

        return mask

    def process_single_file(self, args):
        """Process single InkML file - for parallel processing"""
        inkml_file, inkml_dir, image_size = args

        inkml_path = os.path.join(inkml_dir, inkml_file)
        inkml_data = self.parse_inkml_file(inkml_path)

        if not inkml_data or not inkml_data["symbols"]:
            return None

        try:
            image_array, original_bounds = self.inkml_to_image_array(
                inkml_data, image_size
            )
            if image_array is None:
                return None

            # Create mask
            mask = self.create_mask_vectorized(
                inkml_data["symbols"], original_bounds, image_size
            )

            # Prepare annotations
            annotations = []
            orig_min_x, orig_min_y, orig_width, orig_height = original_bounds

            for symbol in inkml_data["symbols"]:
                orig_bbox = symbol["bbox"]

                # Vectorized coordinate transformation
                norm_coords = np.array(orig_bbox) - np.array(
                    [orig_min_x, orig_min_y, orig_min_x, orig_min_y]
                )
                norm_coords = norm_coords / np.array(
                    [orig_width, orig_height, orig_width, orig_height]
                )
                final_coords = norm_coords * np.array(
                    [image_size[0], image_size[1], image_size[0], image_size[1]]
                )
                final_coords = np.clip(
                    final_coords,
                    0,
                    np.array(
                        [
                            image_size[0] - 1,
                            image_size[1] - 1,
                            image_size[0] - 1,
                            image_size[1] - 1,
                        ]
                    ),
                )

                x1, y1, x2, y2 = final_coords.astype(int)

                if x2 > x1 and y2 > y1:
                    annotations.append(
                        {"text": symbol["symbol"], "bbox": [x1, y1, x2, y2]}
                    )

            if annotations:
                image_name = f"{os.path.splitext(inkml_file)[0]}.png"
                return {
                    "image_name": image_name,
                    "image_array": image_array,
                    "mask": mask,
                    "annotations": annotations,
                }

        except Exception as e:
            return None

        return None

    def prepare_dataset_optimized(
        self, split="train", output_dir="processed_crohme", image_size=(512, 512)
    ):
        """Optimized dataset preparation using parallel processing and numpy arrays"""
        if split not in self.inkml_dirs or not os.path.exists(self.inkml_dirs[split]):
            print(f"Directory not found: {self.inkml_dirs[split]}")
            return None, None, None, None

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Get all InkML files
        inkml_files = [
            f for f in os.listdir(self.inkml_dirs[split]) if f.endswith(".inkml")
        ]
        print(f"Processing {len(inkml_files)} InkML files for {split} split...")

        # Prepare arguments for parallel processing
        args_list = [(f, self.inkml_dirs[split], image_size) for f in inkml_files]

        # Process files in parallel
        results = []
        print(f"Using {self.num_workers} parallel workers...")

        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            # Use tqdm for progress bar
            results = list(
                tqdm(
                    executor.map(self.process_single_file, args_list),
                    total=len(args_list),
                    desc=f"Processing {split}",
                )
            )

        # Filter successful results
        valid_results = [r for r in results if r is not None]
        print(f"Successfully processed: {len(valid_results)}/{len(inkml_files)} files")

        if not valid_results:
            return None, None, None, None

        # Create numpy arrays for efficient storage
        num_samples = len(valid_results)
        height, width = (
            image_size[1],
            image_size[0],
        )  # Note: image_size is (w, h), arrays are (h, w)

        # Pre-allocate arrays
        images_array = np.zeros((num_samples, height, width, 3), dtype=np.uint8)
        masks_array = np.zeros((num_samples, height, width), dtype=np.float32)

        annotations_dict = {}

        print("Creating numpy arrays...")
        for i, result in enumerate(tqdm(valid_results, desc="Creating arrays")):
            images_array[i] = result["image_array"]
            masks_array[i] = result["mask"]
            annotations_dict[result["image_name"]] = result["annotations"]

        # Save data efficiently
        arrays_file = os.path.join(output_dir, f"{split}_arrays.h5")
        annotations_file = os.path.join(output_dir, f"{split}_annotations.json")

        print("Saving arrays to HDF5...")
        with h5py.File(arrays_file, "w") as f:
            f.create_dataset("images", data=images_array, compression="lzf")
            f.create_dataset("masks", data=masks_array, compression="lzf")
            f.create_dataset(
                "image_names",
                data=[name.encode("utf-8") for name in annotations_dict.keys()],
            )

        print("Saving annotations...")
        with open(annotations_file, "w") as f:
            json.dump(annotations_dict, f, indent=2)

        print(f"Dataset saved:")
        print(f"- Arrays: {arrays_file}")
        print(f"- Annotations: {annotations_file}")
        print(f"- Shape: {images_array.shape}")

        return arrays_file, annotations_file, images_array, masks_array


# =============================================================================
# Optimized Dataset Class
# =============================================================================


class OptimizedMathExpressionDataset(Dataset):
    def __init__(
        self, arrays_file, annotations_file, transform=None, load_to_memory=True
    ):
        """
        Optimized dataset that loads from pre-computed numpy arrays

        Args:
            arrays_file: HDF5 file with pre-computed arrays
            annotations_file: JSON file with annotations
            transform: Image transforms
            load_to_memory: Whether to load all data to memory (faster but uses more RAM)
        """
        self.arrays_file = arrays_file
        self.transform = transform
        self.load_to_memory = load_to_memory

        # Load annotations
        with open(annotations_file, "r") as f:
            self.annotations = json.load(f)

        # Load image names
        with h5py.File(arrays_file, "r") as f:
            self.image_names = [name.decode("utf-8") for name in f["image_names"][:]]
            self.num_samples = len(self.image_names)

        # Optionally load all data to memory for fastest access
        if load_to_memory:
            print("Loading dataset to memory...")
            with h5py.File(arrays_file, "r") as f:
                self.images = f["images"][:]
                self.masks = f["masks"][:]
            print(f"Loaded {self.num_samples} samples to memory")
        else:
            self.images = None
            self.masks = None

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        image_name = self.image_names[idx]

        # Get image and mask
        if self.load_to_memory:
            # From memory (fastest)
            image_array = self.images[idx]
            mask_array = self.masks[idx]
        else:
            # From file (slower but uses less memory)
            with h5py.File(self.arrays_file, "r") as f:
                image_array = f["images"][idx]
                mask_array = f["masks"][idx]

        # Convert to PIL for transforms
        image = Image.fromarray(image_array)

        if self.transform:
            image = self.transform(image)

        # Convert mask to tensor
        mask = torch.from_numpy(mask_array).unsqueeze(0)  # Add channel dimension

        # Get annotations for this image
        annotations = self.annotations.get(image_name, [])
        boxes = torch.tensor([ann["bbox"] for ann in annotations], dtype=torch.float32)
        labels = [ann["text"] for ann in annotations]

        return {
            "image": image,
            "mask": mask,
            "boxes": boxes,
            "labels": labels,
            "img_name": image_name,
        }


# =============================================================================
# Model Architecture (same as before)
# =============================================================================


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


# =============================================================================
# Custom collate function
# =============================================================================


def optimized_collate_fn(batch):
    """Optimized collate function"""
    images = torch.stack([item["image"] for item in batch])
    masks = torch.stack([item["mask"] for item in batch])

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


# =============================================================================
# Optimized Training Pipeline
# =============================================================================


class OptimizedCROHMETrainingPipeline:
    def __init__(
        self, crohme_root_dir, output_dir="processed_crohme", num_workers=None
    ):
        self.crohme_root_dir = crohme_root_dir
        self.output_dir = output_dir
        self.processor = OptimizedCROHMEProcessor(crohme_root_dir, num_workers)

    def prepare_optimized_dataset(self, image_size=(512, 512)):
        """Prepare dataset with optimizations"""
        print("=" * 60)
        print("OPTIMIZED CROHME2019 Dataset Preparation")
        print("=" * 60)

        dataset_files = {}

        for split in ["train", "test"]:
            print(f"\n{'='*20} Processing {split.upper()} {'='*20}")

            arrays_file, annotations_file, images_array, masks_array = (
                self.processor.prepare_dataset_optimized(
                    split=split, output_dir=self.output_dir, image_size=image_size
                )
            )

            if arrays_file and annotations_file:
                dataset_files[split] = {
                    "arrays_file": arrays_file,
                    "annotations_file": annotations_file,
                }

                print(
                    f"✓ {split} dataset ready: {images_array.shape[0] if images_array is not None else 0} samples"
                )

        return dataset_files

    def create_optimized_datasets(self, dataset_files, val_split=0.15):
        """Create optimized PyTorch datasets"""
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

        datasets = {}

        if "train" in dataset_files:
            full_train_dataset = OptimizedMathExpressionDataset(
                arrays_file=dataset_files["train"]["arrays_file"],
                annotations_file=dataset_files["train"]["annotations_file"],
                transform=transform,
                load_to_memory=True,
            )

            # Split for validation
            train_size = int((1 - val_split) * len(full_train_dataset))
            val_size = len(full_train_dataset) - train_size

            train_dataset, val_dataset = random_split(
                full_train_dataset,
                [train_size, val_size],
                generator=torch.Generator().manual_seed(42),
            )

            datasets["train"] = train_dataset
            datasets["val"] = val_dataset

            print(f"Training samples: {len(train_dataset)}")
            print(f"Validation samples: {len(val_dataset)}")

        if "test" in dataset_files:
            test_dataset = OptimizedMathExpressionDataset(
                arrays_file=dataset_files["test"]["arrays_file"],
                annotations_file=dataset_files["test"]["annotations_file"],
                transform=transform,
                load_to_memory=True,
            )

            datasets["test"] = test_dataset
            print(f"Test samples: {len(test_dataset)}")

        return datasets

    def train_optimized_model(self, datasets, epochs=30, batch_size=16, lr=1e-4):
        """Train model with optimized settings"""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Training on: {device}")

        # Initialize model
        model = UNet(in_channels=3, out_channels=1).to(device)
        criterion = nn.BCELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5
        )

        # Create data loaders with optimized settings
        train_loader = DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            collate_fn=optimized_collate_fn,
            num_workers=4,  # Use multiple workers for data loading
            pin_memory=True if device == "cuda" else False,
        )

        val_loader = DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            collate_fn=optimized_collate_fn,
            num_workers=4,
            pin_memory=True if device == "cuda" else False,
        )

        print(f"Starting optimized training...")
        print(f"Batches per epoch: {len(train_loader)}")

        best_val_loss = float("inf")

        for epoch in range(epochs):
            # Training
            model.train()
            train_loss = 0

            for batch_idx, batch in enumerate(
                tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            ):
                images = batch["image"].to(device, non_blocking=True)
                masks = batch["mask"].to(device, non_blocking=True)

                optimizer.zero_grad()
                outputs = model(images)

                loss = criterion(outputs, masks)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

            avg_train_loss = train_loss / len(train_loader)

            # Validation
            model.eval()
            val_loss = 0

            with torch.no_grad():
                for batch in val_loader:
                    images = batch["image"].to(device, non_blocking=True)
                    masks = batch["mask"].to(device, non_blocking=True)

                    outputs = model(images)
                    loss = criterion(outputs, masks)
                    val_loss += loss.item()

            avg_val_loss = val_loss / len(val_loader)
            scheduler.step(avg_val_loss)

            print(f"Epoch {epoch+1}/{epochs}:")
            print(f"  Train Loss: {avg_train_loss:.4f}")
            print(f"  Val Loss: {avg_val_loss:.4f}")
            print(f'  LR: {optimizer.param_groups[0]["lr"]:.2e}')

            # Save best model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(), "best_crohme_model.pth")
                print(f"  → New best model saved!")

        # Save final model
        torch.save(model.state_dict(), "final_crohme_model.pth")
        print(f"Training complete! Best validation loss: {best_val_loss:.4f}")

        return model

    def run_optimized_pipeline(
        self, epochs=30, batch_size=16, lr=1e-4, image_size=(512, 512)
    ):
        """Run the complete optimized pipeline"""
        print("🚀 OPTIMIZED CROHME2019 Training Pipeline")
        print("=" * 60)

        # Step 1: Prepare optimized dataset
        dataset_files = self.prepare_optimized_dataset(image_size)

        if not dataset_files:
            print("❌ No dataset files created!")
            return None

        # Step 2: Create optimized datasets
        print(f"\n{'='*20} Creating Datasets {'='*20}")
        datasets = self.create_optimized_datasets(dataset_files)

        # Step 3: Train with optimizations
        print(f"\n{'='*20} Training Model {'='*20}")
        model = self.train_optimized_model(datasets, epochs, batch_size, lr)

        print("\n🎉 Optimized pipeline complete!")
        return model


# =============================================================================
# Main Function
# =============================================================================


def main():
    # IMPORTANT: Update this path to your CROHME2019 dataset directory
    CROHME_ROOT_DIR = "../math-seg/dataset/crohme2019/crohme2019/"

    # Verify the directory exists
    if not os.path.exists(CROHME_ROOT_DIR):
        print(f"❌ Error: CROHME directory not found at {CROHME_ROOT_DIR}")
        print("Please update the CROHME_ROOT_DIR variable in the script.")
        return

    # Create and run optimized pipeline
    pipeline = OptimizedCROHMETrainingPipeline(
        CROHME_ROOT_DIR,
        output_dir="optimized_crohme",
        num_workers=8,  # Adjust based on your CPU
    )

    # Run with optimized settings
    model = pipeline.run_optimized_pipeline(
        epochs=30,
        batch_size=32,  # Larger batch size for efficiency
        lr=1e-4,
        image_size=(512, 512),
    )

    if model:
        print("✅ Training successful!")
        print("Models saved:")
        print("  - best_crohme_model.pth (best validation loss)")
        print("  - final_crohme_model.pth (final epoch)")


if __name__ == "__main__":
    main()
