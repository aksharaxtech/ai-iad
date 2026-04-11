"""
Extract frames from MP4 videos in Safe and Unsafe Behaviours Dataset
Saves frames as JPEG images organized by class directories
"""

import cv2
import os
from pathlib import Path
import sys

# ============================================
# CONFIGURATION
# ============================================

DATASET_ROOT = "Dataset/Safe and Unsafe Behaviours Dataset"
SPLITS = ["train", "val", "test"]

# Frame extraction interval (every Nth frame)
FRAME_INTERVAL = 5  # Extract every 5th frame to reduce number of extracted images

print("="*70)
print("🎬 Frame Extraction from MP4 Videos")
print("="*70)
print(f"📂 Dataset: {DATASET_ROOT}")
print(f"📹 Frame Interval: Every {FRAME_INTERVAL}th frame")
print(f"📊 Splits: {SPLITS}")

# ============================================
# EXTRACT FRAMES FUNCTION
# ============================================

def extract_frames_from_video(video_path, output_dir, frame_interval=5):
    """Extract frames from a video file and save as JPEG images"""
    
    try:
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"  ❌ Failed to open: {video_path}")
            return 0
        
        frame_count = 0
        extracted_count = 0
        video_name = Path(video_path).stem
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Extract every Nth frame
            if frame_count % frame_interval == 0:
                # Resize frame to 224x224 for training
                frame_resized = cv2.resize(frame, (224, 224))
                
                # Save frame as JPEG
                output_path = os.path.join(
                    output_dir, 
                    f"{video_name}_frame_{extracted_count:04d}.jpg"
                )
                cv2.imwrite(output_path, frame_resized)
                extracted_count += 1
            
            frame_count += 1
        
        cap.release()
        return extracted_count
    
    except Exception as e:
        print(f"  ❌ Error processing {video_path}: {str(e)}")
        return 0

# ============================================
# MAIN EXTRACTION LOOP
# ============================================

total_videos = 0
total_frames = 0

for split in SPLITS:
    split_path = os.path.join(DATASET_ROOT, split)
    
    if not os.path.exists(split_path):
        print(f"\n⚠️  Split not found: {split_path}")
        continue
    
    print(f"\n{'='*70}")
    print(f"📂 Processing {split.upper()} split")
    print(f"{'='*70}")
    
    # Get all class directories
    class_dirs = sorted([d for d in os.listdir(split_path) 
                        if os.path.isdir(os.path.join(split_path, d))])
    
    for class_name in class_dirs:
        class_path = os.path.join(split_path, class_name)
        
        # Get all MP4 files
        mp4_files = [f for f in os.listdir(class_path) if f.endswith('.mp4')]
        
        if not mp4_files:
            print(f"  ⚠️  No MP4 files in {class_name}")
            continue
        
        print(f"\n  📂 Class: {class_name}")
        print(f"     Found {len(mp4_files)} video(s)")
        
        class_frames_total = 0
        
        for video_file in mp4_files:
            video_path = os.path.join(class_path, video_file)
            
            # Extract frames
            frames_extracted = extract_frames_from_video(
                video_path, 
                class_path,  # Save frames in same directory as videos
                frame_interval=FRAME_INTERVAL
            )
            
            if frames_extracted > 0:
                class_frames_total += frames_extracted
                print(f"     ✅ {video_file}: {frames_extracted} frames extracted")
            
            total_videos += 1
        
        total_frames += class_frames_total
        print(f"     📊 Total frames from this class: {class_frames_total}")

# ============================================
# SUMMARY
# ============================================

print("\n" + "="*70)
print("✅ EXTRACTION COMPLETE")
print("="*70)
print(f"📹 Total videos processed: {total_videos}")
print(f"🖼️  Total frames extracted: {total_frames}")
print(f"💾 Frames saved as JPEG in class directories")
print("\n✨ Now you can run: python transfer_learning_behavior.py")
print("="*70)
