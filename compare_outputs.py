#!/usr/bin/env python3
"""
Car Damage Detection Output Comparison Script

Compares outputs from all three approaches:
1. YOLO Inference (Bounding boxes)
2. Instance Segmentation (YOLO segmentation masks)
3. SOD Pipeline (YOLO + U2Net fusion)

Usage:
    python compare_outputs.py                    # Compare all images
    python compare_outputs.py --image 000488.jpg # Compare specific image
    python compare_outputs.py --grid             # Create grid comparison
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import argparse
from typing import List, Optional, Tuple

class OutputComparator:
    """Compare outputs from the three car damage detection approaches"""

    def __init__(self):
        self.yolo_dir = Path("yolo_inference/output")
        self.seg_dir = Path("car-damage-instance-segmentation/output")
        self.sod_dir = Path("car-damage-sod/output")
        self.output_dir = Path("comparison_results")
        self.output_dir.mkdir(exist_ok=True)

        # Approach labels and descriptions
        self.approaches = {
            'yolo': {
                'name': 'YOLO Detection',
                'desc': 'Bounding boxes (Conf: 0.50)',
                'color': '#FF6B6B'
            },
            'segmentation': {
                'name': 'Instance Segmentation',
                'desc': 'Pixel-level masks (Conf: 0.50)',
                'color': '#4ECDC4'
            },
            'sod': {
                'name': 'SOD Pipeline',
                'desc': 'YOLO + U2Net fusion',
                'color': '#45B7D1'
            }
        }

    def get_common_images(self) -> List[str]:
        """Get list of images present in all three output directories"""
        yolo_images = set(os.listdir(self.yolo_dir)) if self.yolo_dir.exists() else set()
        seg_images = set(os.listdir(self.seg_dir)) if self.seg_dir.exists() else set()
        sod_images = set(os.listdir(self.sod_dir)) if self.sod_dir.exists() else set()

        common = yolo_images & seg_images & sod_images
        common = [img for img in common if img.lower().endswith(('.jpg', '.jpeg', '.png'))]
        return sorted(list(common))

    def load_image(self, directory: Path, filename: str) -> Optional[np.ndarray]:
        """Load and convert image from BGR to RGB"""
        img_path = directory / filename
        if not img_path.exists():
            print(f"Warning: {img_path} not found")
            return None

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Warning: Could not read {img_path}")
            return None

        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def create_single_comparison(self, filename: str) -> bool:
        """Create side-by-side comparison for a single image"""
        # Load images
        yolo_img = self.load_image(self.yolo_dir, filename)
        seg_img = self.load_image(self.seg_dir, filename)
        sod_img = self.load_image(self.sod_dir, filename)

        if any(img is None for img in [yolo_img, seg_img, sod_img]):
            print(f"Skipping {filename} - missing output(s)")
            return False

        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle(f'Car Damage Detection Comparison: {filename}',
                     fontsize=16, fontweight='bold', y=0.95)

        images = [yolo_img, seg_img, sod_img]
        approach_keys = ['yolo', 'segmentation', 'sod']

        for i, (ax, img, key) in enumerate(zip(axes, images, approach_keys)):
            ax.imshow(img)
            ax.set_title(f"{self.approaches[key]['name']}\n{self.approaches[key]['desc']}",
                        fontsize=12, fontweight='bold',
                        color=self.approaches[key]['color'],
                        pad=10)
            ax.axis('off')

            # Add colored border
            for spine in ax.spines.values():
                spine.set_edgecolor(self.approaches[key]['color'])
                spine.set_linewidth(3)

        # Add method descriptions at the bottom
        descriptions = [
            "Object Detection:\n• High precision (50% conf)\n• Fast inference (~50ms)\n• Bounding box localization",
            "Instance Segmentation:\n• Pixel-level accuracy\n• Moderate speed (~80ms)\n• Detailed damage shapes",
            "Two-stage Pipeline:\n• YOLO detection + U2Net\n• Highest precision\n• Slower (~260ms)"
        ]

        for i, (ax, desc) in enumerate(zip(axes, descriptions)):
            ax.text(0.02, 0.02, desc, transform=ax.transAxes,
                   fontsize=9, verticalalignment='bottom',
                   bbox=dict(boxstyle="round,pad=0.3",
                            facecolor='white', alpha=0.8,
                            edgecolor=self.approaches[approach_keys[i]]['color']))

        plt.tight_layout()

        # Save comparison
        output_path = self.output_dir / f"comparison_{filename}"
        plt.savefig(output_path, dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()

        print(f"✓ Created comparison: {output_path}")
        return True

    def create_grid_comparison(self, max_images: int = 6) -> None:
        """Create a grid comparison showing multiple images"""
        common_images = self.get_common_images()[:max_images]

        if not common_images:
            print("No common images found!")
            return

        rows = len(common_images)
        cols = 3

        fig, axes = plt.subplots(rows, cols, figsize=(15, 5*rows))
        if rows == 1:
            axes = axes.reshape(1, -1)

        fig.suptitle('Car Damage Detection - Method Comparison',
                     fontsize=18, fontweight='bold', y=0.98)

        # Column headers
        col_titles = ['YOLO Detection', 'Instance Segmentation', 'SOD Pipeline']
        approach_keys = ['yolo', 'segmentation', 'sod']
        directories = [self.yolo_dir, self.seg_dir, self.sod_dir]

        for col, (title, key) in enumerate(zip(col_titles, approach_keys)):
            axes[0, col].set_title(title, fontsize=14, fontweight='bold',
                                 color=self.approaches[key]['color'], pad=15)

        for row, filename in enumerate(common_images):
            for col, (directory, key) in enumerate(zip(directories, approach_keys)):
                img = self.load_image(directory, filename)

                if img is not None:
                    axes[row, col].imshow(img)
                else:
                    axes[row, col].text(0.5, 0.5, 'Image\nNot Found',
                                      ha='center', va='center',
                                      transform=axes[row, col].transAxes)

                axes[row, col].axis('off')

                # Add filename on the left
                if col == 0:
                    axes[row, col].set_ylabel(filename, rotation=0,
                                            labelpad=50, fontsize=10)

                # Add border
                for spine in axes[row, col].spines.values():
                    spine.set_edgecolor(self.approaches[key]['color'])
                    spine.set_linewidth(2)

        plt.tight_layout()

        # Save grid comparison
        output_path = self.output_dir / "grid_comparison.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()

        print(f"✓ Created grid comparison: {output_path}")

    def compare_all(self) -> None:
        """Create individual comparisons for all common images"""
        common_images = self.get_common_images()

        if not common_images:
            print("No common images found in all three output directories!")
            print(f"YOLO dir exists: {self.yolo_dir.exists()}")
            print(f"Segmentation dir exists: {self.seg_dir.exists()}")
            print(f"SOD dir exists: {self.sod_dir.exists()}")
            return

        print(f"Found {len(common_images)} common images")
        print("Creating individual comparisons...")

        successful = 0
        for filename in common_images:
            if self.create_single_comparison(filename):
                successful += 1

        print(f"\n✓ Successfully created {successful}/{len(common_images)} comparisons")
        print(f"Results saved in: {self.output_dir}")

    def print_summary(self) -> None:
        """Print summary of available outputs"""
        common_images = self.get_common_images()

        print("\n" + "="*60)
        print("CAR DAMAGE DETECTION OUTPUT COMPARISON")
        print("="*60)

        print(f"\nOutput Directories:")
        for approach, path in [("YOLO", self.yolo_dir),
                              ("Segmentation", self.seg_dir),
                              ("SOD", self.sod_dir)]:
            count = len(list(path.glob("*.jpg"))) if path.exists() else 0
            status = "✓" if path.exists() else "✗"
            print(f"  {status} {approach:<15}: {count:2d} images in {path}")

        print(f"\nCommon Images: {len(common_images)}")
        if common_images:
            print("Sample images:", ", ".join(common_images[:5]))
            if len(common_images) > 5:
                print(f"... and {len(common_images) - 5} more")

        print(f"\nComparison results will be saved to: {self.output_dir}")

def main():
    parser = argparse.ArgumentParser(description='Compare car damage detection outputs')
    parser.add_argument('--image', type=str, help='Compare specific image filename')
    parser.add_argument('--grid', action='store_true',
                       help='Create grid comparison of multiple images')
    parser.add_argument('--max-grid', type=int, default=6,
                       help='Maximum images in grid comparison (default: 6)')
    parser.add_argument('--summary', action='store_true',
                       help='Show summary of available outputs')

    args = parser.parse_args()

    comparator = OutputComparator()

    if args.summary:
        comparator.print_summary()
        return

    if args.image:
        # Compare specific image
        if args.image in comparator.get_common_images():
            success = comparator.create_single_comparison(args.image)
            if success:
                print(f"✓ Comparison created for {args.image}")
            else:
                print(f"✗ Failed to create comparison for {args.image}")
        else:
            print(f"Image {args.image} not found in all output directories")
            print("Available images:", ", ".join(comparator.get_common_images()[:10]))

    elif args.grid:
        # Create grid comparison
        comparator.create_grid_comparison(args.max_grid)

    else:
        # Default: compare all images individually
        comparator.print_summary()
        comparator.compare_all()

if __name__ == "__main__":
    main()