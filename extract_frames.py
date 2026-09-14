import cv2
import os
from tqdm import tqdm
import math

def extract_frames(video_path, output_dir, target_frames=296):
    try:
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Open video file
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video file {video_path}")
            return 0
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Calculate frame interval to get exactly target_frames
        frame_interval = max(1, math.ceil(total_frames / target_frames))
        
        print(f"\nProcessing: {os.path.basename(video_path)}")
        print(f"Total frames in video: {total_frames}")
        print(f"Frame interval: {frame_interval}")
        
        frame_count = 0
        saved_count = 0
        
        # Extract frames
        while True:
            success, frame = cap.read()
            if not success:
                break
                
            # Save every nth frame
            if frame_count % frame_interval == 0 and saved_count < target_frames:
                frame_path = os.path.join(output_dir, f"frame_{saved_count:04d}.jpg")
                cv2.imwrite(frame_path, frame)
                saved_count += 1
                
                # Print progress every 50 frames
                if saved_count % 50 == 0:
                    print(f"Saved {saved_count} frames...")
                
            frame_count += 1
            
            # Stop if we've saved enough frames
            if saved_count >= target_frames:
                break
        
        cap.release()
        print(f"Completed! Saved {saved_count} frames")
        return saved_count
        
    except Exception as e:
        print(f"Error processing {video_path}: {str(e)}")
        return 0

def process_directory(input_dir, output_dir):
    try:
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Get all video files
        video_extensions = ('.mp4', '.avi', '.mov', '.mkv')
        video_files = [f for f in os.listdir(input_dir) if f.lower().endswith(video_extensions)]
        
        if not video_files:
            print(f"No video files found in {input_dir}")
            return
        
        print(f"\nFound {len(video_files)} videos in {input_dir}")
        
        # Process each video
        total_frames_saved = 0
        for video_file in video_files:
            video_path = os.path.join(input_dir, video_file)
            frame_count = extract_frames(video_path, output_dir)
            total_frames_saved += frame_count
        
        print(f"\nProcessing completed!")
        print(f"Total videos processed: {len(video_files)}")
        print(f"Total frames saved: {total_frames_saved}")
        print(f"Output directory: {output_dir}")
        
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    # Input and output directories
    INPUT_DIR = r"E:\NMU ML P\deep fake p\Video\Dataset\real"
    OUTPUT_DIR = r"E:\NMU ML P\deep fake p\Video\Dataset\output\real"
    
    print(f"Starting frame extraction...")
    print(f"Input directory: {INPUT_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    
    # Process all videos in the directory
    process_directory(INPUT_DIR, OUTPUT_DIR)
