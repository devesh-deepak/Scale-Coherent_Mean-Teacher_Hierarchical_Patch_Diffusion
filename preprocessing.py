"""
complete_dataset_preparation.py
Convert downloaded NIfTI brain MRI data to hierarchical SR format
"""

import os
import nibabel as nib
import numpy as np
from PIL import Image
from pathlib import Path
import shutil
from tqdm import tqdm
import random


class NIfTIToSRDataset:
    """Convert NIfTI brain MRI to super-resolution dataset"""
    
    def __init__(self, source_dir, output_dir='data', 
                 labeled_ratio=0.15, scale_factor=4, image_size=256):
        """
        Args:
            source_dir: Root directory with downloaded data (e.g., 'guest-20250927_074317')
            output_dir: Output directory for organized dataset
            labeled_ratio: Proportion of data to use as labeled (0.15 = 15%)
            scale_factor: Downsampling factor for LR images
            image_size: Target size for images (256x256)
        """
        self.source_dir = source_dir
        self.output_dir = output_dir
        self.labeled_ratio = labeled_ratio
        self.scale_factor = scale_factor
        self.image_size = image_size
        
        # Create output directories
        self.labeled_hr_dir = os.path.join(output_dir, 'labeled_hr')
        self.labeled_lr_dir = os.path.join(output_dir, 'labeled_lr')
        self.unlabeled_lr_dir = os.path.join(output_dir, 'unlabeled_lr')
        
        os.makedirs(self.labeled_hr_dir, exist_ok=True)
        os.makedirs(self.labeled_lr_dir, exist_ok=True)
        os.makedirs(self.unlabeled_lr_dir, exist_ok=True)
    
    def find_nifti_files(self):
        """Find all NIfTI files in the source directory"""
        nifti_files = []
        
        # Search for .nii.gz and .nii files
        for ext in ['**/*.nii.gz', '**/*.nii']:
            nifti_files.extend(Path(self.source_dir).glob(ext))
        
        print(f"Found {len(nifti_files)} NIfTI files")
        return nifti_files
    
    def extract_brain_slices(self, nifti_path, min_brain_ratio=0.05):
        """
        Extract informative 2D slices from 3D NIfTI volume
        
        Args:
            nifti_path: Path to NIfTI file
            min_brain_ratio: Minimum ratio of non-zero pixels to keep slice
            
        Returns:
            List of 2D numpy arrays (slices)
        """
        # Load NIfTI
        nii_img = nib.load(str(nifti_path))
        data = nii_img.get_fdata()
        
        # Handle 4D data (take first volume)
        if len(data.shape) == 4:
            data = data[:, :, :, 0]
        
        # Extract axial slices (along z-axis)
        # Skip first and last 20% slices (usually contain less brain tissue)
        total_slices = data.shape[2]
        start_slice = int(total_slices * 0.2)
        end_slice = int(total_slices * 0.8)
        
        valid_slices = []
        
        for slice_idx in range(start_slice, end_slice):
            slice_data = data[:, :, slice_idx]
            
            # Check if slice contains enough brain tissue
            non_zero_ratio = np.count_nonzero(slice_data) / slice_data.size
            
            if non_zero_ratio >= min_brain_ratio:
                # Normalize slice
                if slice_data.max() > slice_data.min():
                    normalized = ((slice_data - slice_data.min()) / 
                                 (slice_data.max() - slice_data.min()) * 255)
                    normalized = normalized.astype(np.uint8)
                    valid_slices.append(normalized)
        
        return valid_slices
    
    def preprocess_slice(self, slice_array):
        """
        Preprocess a single slice: resize, convert to RGB
        
        Args:
            slice_array: 2D numpy array
            
        Returns:
            PIL Image (RGB)
        """
        # Convert to PIL Image
        image = Image.fromarray(slice_array, mode='L')
        
        # Resize to target size
        image = image.resize((self.image_size, self.image_size), Image.BICUBIC)
        
        # Convert to RGB (required by the model)
        image = image.convert('RGB')
        
        return image
    
    def create_lr_image(self, hr_image):
        """
        Create low-resolution version of HR image
        
        Args:
            hr_image: PIL Image (HR)
            
        Returns:
            PIL Image (LR)
        """
        lr_size = (self.image_size // self.scale_factor, 
                   self.image_size // self.scale_factor)
        lr_image = hr_image.resize(lr_size, Image.BICUBIC)
        
        # Resize back to same size as HR for consistency
        lr_image = lr_image.resize((self.image_size, self.image_size), Image.BICUBIC)
        
        return lr_image
    
    def process_all_nifti(self):
        """Main processing function"""
        
        # Find all NIfTI files
        nifti_files = self.find_nifti_files()
        
        if len(nifti_files) == 0:
            print("ERROR: No NIfTI files found!")
            print(f"Please check the source directory: {self.source_dir}")
            return
        
        # Collect all slices
        all_slices = []
        all_metadata = []
        
        print("\nExtracting slices from NIfTI volumes...")
        for nifti_path in tqdm(nifti_files):
            try:
                slices = self.extract_brain_slices(nifti_path)
                
                for slice_idx, slice_data in enumerate(slices):
                    all_slices.append(slice_data)
                    all_metadata.append({
                        'source_file': nifti_path.name,
                        'slice_idx': slice_idx
                    })
            except Exception as e:
                print(f"\nError processing {nifti_path.name}: {e}")
                continue
        
        print(f"\nTotal slices extracted: {len(all_slices)}")
        
        if len(all_slices) == 0:
            print("ERROR: No valid slices extracted!")
            return
        
        # Shuffle slices
        combined = list(zip(all_slices, all_metadata))
        random.shuffle(combined)
        all_slices, all_metadata = zip(*combined)
        
        # Split into labeled and unlabeled
        num_labeled = int(len(all_slices) * self.labeled_ratio)
        labeled_slices = all_slices[:num_labeled]
        labeled_metadata = all_metadata[:num_labeled]
        unlabeled_slices = all_slices[num_labeled:]
        unlabeled_metadata = all_metadata[num_labeled:]
        
        print(f"\nDataset split:")
        print(f"  Labeled pairs: {len(labeled_slices)}")
        print(f"  Unlabeled LR: {len(unlabeled_slices)}")
        
        # Process labeled data (HR + LR pairs)
        print("\nProcessing labeled data...")
        for idx, (slice_data, metadata) in enumerate(tqdm(zip(labeled_slices, labeled_metadata))):
            try:
                # Preprocess to HR image
                hr_image = self.preprocess_slice(slice_data)
                
                # Create LR image
                lr_image = self.create_lr_image(hr_image)
                
                # Save HR
                hr_filename = f'labeled_{idx:05d}.png'
                hr_path = os.path.join(self.labeled_hr_dir, hr_filename)
                hr_image.save(hr_path)
                
                # Save LR (with same filename)
                lr_filename = f'labeled_{idx:05d}.png'
                lr_path = os.path.join(self.labeled_lr_dir, lr_filename)
                lr_image.save(lr_path)
                
            except Exception as e:
                print(f"\nError saving labeled pair {idx}: {e}")
        
        # Process unlabeled data (LR only)
        print("\nProcessing unlabeled data...")
        for idx, (slice_data, metadata) in enumerate(tqdm(zip(unlabeled_slices, unlabeled_metadata))):
            try:
                # Preprocess to HR image first
                hr_image = self.preprocess_slice(slice_data)
                
                # Create LR image
                lr_image = self.create_lr_image(hr_image)
                
                # Save only LR
                lr_filename = f'unlabeled_{idx:05d}.png'
                lr_path = os.path.join(self.unlabeled_lr_dir, lr_filename)
                lr_image.save(lr_path)
                
            except Exception as e:
                print(f"\nError saving unlabeled image {idx}: {e}")
        
        # Print summary
        print("\n" + "="*60)
        print("DATASET PREPARATION COMPLETE!")
        print("="*60)
        print(f"\nOutput directory: {self.output_dir}")
        print(f"\nDataset statistics:")
        print(f"  Labeled HR images: {len(os.listdir(self.labeled_hr_dir))}")
        print(f"  Labeled LR images: {len(os.listdir(self.labeled_lr_dir))}")
        print(f"  Unlabeled LR images: {len(os.listdir(self.unlabeled_lr_dir))}")
        print(f"\nScale factor: {self.scale_factor}x")
        print(f"Image size: {self.image_size}x{self.image_size}")
        print(f"\nReady for training! Run: python train.py")
        
    def verify_dataset(self):
        """Verify the dataset structure"""
        print("\n" + "="*60)
        print("DATASET VERIFICATION")
        print("="*60)
        
        hr_files = set(os.listdir(self.labeled_hr_dir))
        lr_files = set(os.listdir(self.labeled_lr_dir))
        unlabeled_files = set(os.listdir(self.unlabeled_lr_dir))
        
        print(f"\n✓ Labeled HR images: {len(hr_files)}")
        print(f"✓ Labeled LR images: {len(lr_files)}")
        print(f"✓ Unlabeled LR images: {len(unlabeled_files)}")
        
        # Check pairing
        if hr_files == lr_files:
            print(f"\n✓ All labeled images properly paired!")
        else:
            print(f"\n✗ WARNING: Mismatch in labeled images")
            print(f"  Missing in LR: {hr_files - lr_files}")
            print(f"  Extra in LR: {lr_files - hr_files}")
        
        # Check sample images
        if len(hr_files) > 0:
            sample_hr = os.path.join(self.labeled_hr_dir, list(hr_files)[0])
            img = Image.open(sample_hr)
            print(f"\nSample image info:")
            print(f"  Size: {img.size}")
            print(f"  Mode: {img.mode}")
            print(f"  Format: {img.format}")


# Main execution function
def main():
    """Main function to run the complete pipeline"""
    
    # Configure paths
    SOURCE_DIR = r"/Data2/devesh/raw_data"  # Your downloaded data directory
    OUTPUT_DIR = "/Data2/devesh/Data"  # Output directory for organized dataset
    
    # Configuration
    LABELED_RATIO = 0.15  # 15% labeled, 85% unlabeled
    SCALE_FACTOR = 4      # 4x super-resolution (64x64 -> 256x256)
    IMAGE_SIZE = 256      # Standard size from config.py
    
    print("="*60)
    print("NIfTI BRAIN MRI TO SUPER-RESOLUTION DATASET")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Source directory: {SOURCE_DIR}")
    print(f"  Output directory: {OUTPUT_DIR}")
    print(f"  Labeled ratio: {LABELED_RATIO*100:.1f}%")
    print(f"  Scale factor: {SCALE_FACTOR}x")
    print(f"  Image size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    
    # Create processor
    processor = NIfTIToSRDataset(
        source_dir=SOURCE_DIR,
        output_dir=OUTPUT_DIR,
        labeled_ratio=LABELED_RATIO,
        scale_factor=SCALE_FACTOR,
        image_size=IMAGE_SIZE
    )
    
    # Process all NIfTI files
    processor.process_all_nifti()
    
    # Verify dataset
    processor.verify_dataset()


if __name__ == '__main__':
    main()
