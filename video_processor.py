import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from scipy.spatial.distance import cosine

class VideoProcessor:
    def __init__(self):
        # Load YOLOv8 model for person detection
        self.model = YOLO('yolov8n.pt')  # nano model for faster processing
        self.tracker_data = {}
        # Configure tracker for better persistence
        self.track_config = {
            'tracker': 'bytetrack.yaml',
            'persist': True,
            'conf': 0.3,  # Lower confidence to keep tracking through occlusions
            'iou': 0.5    # IoU threshold for matching
        }
        
    def process_video(self, video_path, video_id, progress_callback=None):
        """
        Process video to detect and track all dancers
        Returns metadata about each detected dancer
        progress_callback: optional function(current, total, stage) for progress updates
        """
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Sample frames for faster processing (process every Nth frame)
        # For tracking, we can skip frames and still maintain good track quality
        frame_skip = 1  # Process every frame (breaking moves are fast!)
        effective_frames = total_frames // frame_skip
        
        # Track dancers across frames
        dancer_tracks = defaultdict(list)
        frame_number = 0
        processed_count = 0
        
        print(f"Processing video: {total_frames} frames at {fps} FPS (sampling every {frame_skip} frames)")
        
        if progress_callback:
            progress_callback(0, 100, 'detection')
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Only process every Nth frame
            if frame_number % frame_skip == 0:
                # Run YOLO detection with tracking (only detect persons - class 0)
                results = self.model.track(
                    frame, 
                    persist=True, 
                    classes=[0],  # person class only
                    conf=0.25,     # Lower confidence to catch more detections (reduce missed frames)
                    iou=0.45,      # Slightly lower IoU for better tracking through moves
                    verbose=False,
                    tracker='bytetrack.yaml'  # Use ByteTrack for better multi-person tracking
                )
                
                if results[0].boxes is not None and results[0].boxes.id is not None:
                    boxes = results[0].boxes.xywh.cpu().numpy()
                    track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                    confidences = results[0].boxes.conf.cpu().numpy()
                    
                    for box, track_id, conf in zip(boxes, track_ids, confidences):
                        x_center, y_center, w, h = box
                        x1 = int(x_center - w/2)
                        y1 = int(y_center - h/2)
                        x2 = int(x_center + w/2)
                        y2 = int(y_center + h/2)
                        
                        dancer_tracks[track_id].append({
                            'frame': frame_number,
                            'bbox': [x1, y1, x2, y2],
                            'confidence': float(conf)
                        })
                
                processed_count += 1
                
                # Progress updates
                if progress_callback and processed_count % 30 == 0:
                    progress_pct = int((processed_count / effective_frames) * 100)
                    progress_callback(progress_pct, 100, 'detection')
                
                if processed_count % 30 == 0:
                    print(f"Processed {processed_count}/{effective_frames} frames...")
            
            frame_number += 1
        
        cap.release()
        
        if progress_callback:
            progress_callback(100, 100, 'detection')
        
        # Filter out dancers with too few appearances (likely false positives)
        # Lower threshold to catch dancers who move in/out of frame
        min_frames = max(30, int(total_frames * 0.01))  # 1% of frames (more lenient)
        print(f"Minimum frames threshold: {min_frames} (1% of {total_frames} total frames)")
        print(f"Raw dancer tracks found: {[(track_id, len(tracks)) for track_id, tracks in dancer_tracks.items()]}")
        
        valid_dancers = {
            dancer_id: tracks 
            for dancer_id, tracks in dancer_tracks.items() 
            if len(tracks) >= min_frames
        }
        
        print(f"After initial filtering: {len(valid_dancers)} valid dancers (from {len(dancer_tracks)} raw tracks)")
        
        # Filter by size to keep only foreground dancers (larger bounding boxes = closer to camera)
        if len(valid_dancers) > 0:
            dancer_sizes = {}
            for dancer_id, tracks in valid_dancers.items():
                # Calculate average bounding box area
                avg_size = np.mean([
                    (track['bbox'][2] - track['bbox'][0]) * (track['bbox'][3] - track['bbox'][1])
                    for track in tracks
                ])
                dancer_sizes[dancer_id] = avg_size
            
            # Size filtering with detailed diagnostics
            sorted_dancer_info = sorted(
                [(dancer_id, dancer_sizes[dancer_id], len(valid_dancers[dancer_id])) 
                 for dancer_id in dancer_sizes.keys()], 
                key=lambda x: x[1], 
                reverse=True
            )
            print(f"\nDancer analysis (ID, avg_size_px², frame_count):")
            for dancer_id, size, frame_count in sorted_dancer_info:
                print(f"  Dancer {dancer_id}: {int(size)}px², {frame_count} frames")
            
            # Less aggressive filtering - look for significant size difference
            # Only filter if there's a clear separation between foreground/background
            if len(dancer_sizes) > 10:
                # Many dancers - likely including background, keep top 60%
                size_threshold = np.percentile(list(dancer_sizes.values()), 40)
                
                valid_dancers = {
                    dancer_id: tracks
                    for dancer_id, tracks in valid_dancers.items()
                    if dancer_sizes[dancer_id] >= size_threshold
                }
                print(f"After size filtering (keeping top 60%, threshold={size_threshold:.0f}px²): {len(valid_dancers)} dancers")
            elif len(dancer_sizes) > 6:
                # Moderate number - keep top 70%
                size_threshold = np.percentile(list(dancer_sizes.values()), 30)
                
                valid_dancers = {
                    dancer_id: tracks
                    for dancer_id, tracks in valid_dancers.items()
                    if dancer_sizes[dancer_id] >= size_threshold
                }
                print(f"After size filtering (keeping top 70%, threshold={size_threshold:.0f}px²): {len(valid_dancers)} dancers")
            else:
                print(f"Keeping all {len(dancer_sizes)} dancers (not enough to filter by size)")
        
        print(f"Final count: {len(valid_dancers)} dancers")
        
        # Merge tracks that likely belong to the same person (re-entering frame)
        valid_dancers = self._merge_split_tracks(valid_dancers, video_path)
        print(f"After merging split tracks: {len(valid_dancers)} unique dancers")
        
        # Create dancer summary
        dancers = []
        for dancer_id, tracks in valid_dancers.items():
            avg_confidence = float(np.mean([t['confidence'] for t in tracks]))
            avg_size = float(np.mean([
                (t['bbox'][2] - t['bbox'][0]) * (t['bbox'][3] - t['bbox'][1])
                for t in tracks
            ]))
            dancers.append({
                'id': int(dancer_id),
                'frame_count': len(tracks),
                'first_frame': tracks[0]['frame'],
                'last_frame': tracks[-1]['frame'],
                'avg_confidence': avg_confidence,
                'avg_size': avg_size
            })
        
        # Sort dancers by confidence (highest first) - most reliable tracks first
        dancers.sort(key=lambda x: x['avg_confidence'], reverse=True)
        print(f"\nFinal dancers sorted by confidence:")
        for d in dancers:
            print(f"  Dancer {d['id']}: {d['avg_confidence']:.2f} confidence, {d['frame_count']} frames, {int(d['avg_size'])}px²")
        
        # Store tracking data for later extraction
        self.tracker_data[video_id] = {
            'tracks': valid_dancers,
            'video_info': {
                'fps': fps,
                'width': width,
                'height': height,
                'total_frames': total_frames
            }
        }
        
        print(f"Found {len(dancers)} dancers")
        
        return {
            'dancers': dancers,
            'total_frames': total_frames,
            'fps': fps,
            'width': width,
            'height': height
        }
    
    def _merge_split_tracks(self, dancer_tracks, video_path):
        """
        Merge tracks that likely belong to the same dancer who went off-screen and came back.
        Uses temporal gaps, size similarity, and visual appearance.
        """
        if len(dancer_tracks) <= 1:
            return dancer_tracks
        
        track_ids = list(dancer_tracks.keys())
        
        # Extract features for each track
        track_features = {}
        for track_id in track_ids:
            tracks = dancer_tracks[track_id]
            first_frame = tracks[0]['frame']
            last_frame = tracks[-1]['frame']
            
            # Calculate average size
            avg_size = np.mean([
                (track['bbox'][2] - track['bbox'][0]) * (track['bbox'][3] - track['bbox'][1])
                for track in tracks
            ])
            
            # Get exit/entry positions (edge proximity)
            first_bbox = tracks[0]['bbox']
            last_bbox = tracks[-1]['bbox']
            
            track_features[track_id] = {
                'first_frame': first_frame,
                'last_frame': last_frame,
                'avg_size': avg_size,
                'entry_x': (first_bbox[0] + first_bbox[2]) / 2,
                'exit_x': (last_bbox[0] + last_bbox[2]) / 2,
                'tracks': tracks
            }
        
        # Find mergeable track pairs
        merge_map = {}  # Maps track_id -> merged_track_id
        
        for i, track_id_1 in enumerate(track_ids):
            if track_id_1 in merge_map:
                continue
                
            for track_id_2 in track_ids[i+1:]:
                if track_id_2 in merge_map:
                    continue
                
                feat1 = track_features[track_id_1]
                feat2 = track_features[track_id_2]
                
                # Check if tracks don't overlap in time
                if feat1['last_frame'] < feat2['first_frame']:
                    # track1 ends before track2 starts
                    time_gap = feat2['first_frame'] - feat1['last_frame']
                    
                    # Size similarity (within 30%)
                    size_ratio = min(feat1['avg_size'], feat2['avg_size']) / max(feat1['avg_size'], feat2['avg_size'])
                    
                    # Spatial proximity (entry/exit points)
                    spatial_distance = abs(feat1['exit_x'] - feat2['entry_x'])
                    
                    # Merge criteria:
                    # 1. Time gap < 5 seconds worth of frames (dancers can be off-camera briefly)
                    # 2. Similar size (ratio > 0.6)
                    fps_estimate = 30  # Conservative estimate
                    max_gap_frames = fps_estimate * 5  # 5 seconds
                    
                    if (time_gap < max_gap_frames and 
                        size_ratio > 0.6):  # More lenient size matching
                        # Merge track2 into track1
                        merge_map[track_id_2] = track_id_1
                        print(f"Merging track {track_id_2} into {track_id_1} (gap={time_gap} frames, size_ratio={size_ratio:.2f})")
                
                elif feat2['last_frame'] < feat1['first_frame']:
                    # track2 ends before track1 starts
                    time_gap = feat1['first_frame'] - feat2['last_frame']
                    
                    size_ratio = min(feat1['avg_size'], feat2['avg_size']) / max(feat1['avg_size'], feat2['avg_size'])
                    spatial_distance = abs(feat2['exit_x'] - feat1['entry_x'])
                    
                    fps_estimate = 30
                    max_gap_frames = fps_estimate * 5
                    
                    if (time_gap < max_gap_frames and 
                        size_ratio > 0.6):  # More lenient size matching
                        # Merge track1 into track2
                        merge_map[track_id_1] = track_id_2
                        print(f"Merging track {track_id_1} into {track_id_2} (gap={time_gap} frames, size_ratio={size_ratio:.2f})")
                        break  # track_id_1 is merged, move to next
        
        # Apply merges
        merged_tracks = {}
        for track_id in track_ids:
            # Find the root track_id (handle transitive merges)
            root_id = track_id
            while root_id in merge_map:
                root_id = merge_map[root_id]
            
            # Add tracks to the root
            if root_id not in merged_tracks:
                merged_tracks[root_id] = []
            merged_tracks[root_id].extend(dancer_tracks[track_id])
        
        # Sort tracks by frame number within each merged track
        for track_id in merged_tracks:
            merged_tracks[track_id] = sorted(merged_tracks[track_id], key=lambda x: x['frame'])
        
        return merged_tracks
    
    def manual_merge_dancers(self, video_id, dancer_id_1, dancer_id_2):
        """
        Manually merge two dancers based on user feedback.
        Merges dancer_id_2 into dancer_id_1.
        """
        if video_id not in self.tracker_data:
            raise ValueError("Video data not found")
        
        tracks_data = self.tracker_data[video_id]['tracks']
        
        if dancer_id_1 not in tracks_data or dancer_id_2 not in tracks_data:
            raise ValueError(f"One or both dancer IDs not found: {dancer_id_1}, {dancer_id_2}")
        
        # Merge tracks
        tracks_data[dancer_id_1].extend(tracks_data[dancer_id_2])
        tracks_data[dancer_id_1] = sorted(tracks_data[dancer_id_1], key=lambda x: x['frame'])
        
        # Remove the merged dancer
        del tracks_data[dancer_id_2]
        
        print(f"Manually merged dancer {dancer_id_2} into {dancer_id_1}")
        
        # Regenerate dancer summary
        dancers = []
        for dancer_id, tracks in tracks_data.items():
            avg_confidence = float(np.mean([t['confidence'] for t in tracks]))
            avg_size = float(np.mean([
                (t['bbox'][2] - t['bbox'][0]) * (t['bbox'][3] - t['bbox'][1])
                for t in tracks
            ]))
            dancers.append({
                'id': int(dancer_id),
                'frame_count': len(tracks),
                'first_frame': tracks[0]['frame'],
                'last_frame': tracks[-1]['frame'],
                'avg_confidence': avg_confidence,
                'avg_size': avg_size
            })
        
        # Sort by confidence
        dancers.sort(key=lambda x: x['avg_confidence'], reverse=True)
        
        return {'dancers': dancers}
    
    def _fill_tracking_gaps(self, frame_set, max_gap=15):
        """
        Fill small gaps in frame detections to handle brief tracking losses (spins, turns, occlusions).
        If a dancer is detected, then missing for <= max_gap frames, then detected again,
        fill in those missing frames.
        
        Args:
            frame_set: Set of frame numbers where dancer was detected
            max_gap: Maximum gap size to fill (in frames)
        
        Returns:
            Set with gaps filled
        """
        if len(frame_set) < 2:
            return frame_set
        
        # Sort frames
        sorted_frames = sorted(list(frame_set))
        filled_frames = set(sorted_frames)
        
        # Find and fill gaps
        for i in range(len(sorted_frames) - 1):
            current_frame = sorted_frames[i]
            next_frame = sorted_frames[i + 1]
            gap_size = next_frame - current_frame - 1
            
            # If gap is small enough, fill it
            if 0 < gap_size <= max_gap:
                # Add all frames in between
                for frame in range(current_frame + 1, next_frame):
                    filled_frames.add(frame)
                print(f"  Filled {gap_size}-frame gap between frames {current_frame} and {next_frame}")
        
        original_count = len(frame_set)
        filled_count = len(filled_frames)
        if filled_count > original_count:
            print(f"  Gap filling: {original_count} → {filled_count} frames (+{filled_count - original_count} frames)")
        
        return filled_frames
    
    def extract_dancer_footage(self, video_path, metadata, dancer_id, output_path, progress_callback=None):
        """
        Extract full-frame video clips showing only the segments where the selected dancer appears.
        No cropping or tracking - just the original video with relevant time segments.
        progress_callback: optional function(current, total, stage) for progress updates
        """
        video_id = os.path.basename(video_path).replace('.mp4', '')
        
        if video_id not in self.tracker_data:
            # Reload metadata if needed
            raise ValueError("Video data not found. Please reprocess the video.")
        
        tracks = self.tracker_data[video_id]['tracks'][dancer_id]
        video_info = self.tracker_data[video_id]['video_info']
        
        cap = cv2.VideoCapture(video_path)
        fps = video_info['fps']
        width = video_info['width']
        height = video_info['height']
        total_frames_to_process = video_info['total_frames']
        
        # Create set of frames where dancer appears
        dancer_frames = {track['frame'] for track in tracks}
        
        # Fill gaps between detections (for spins/turns where tracking is briefly lost)
        # Be much more aggressive - dancers doing rounds may disappear for 1-2 seconds
        dancer_frames = self._fill_tracking_gaps(dancer_frames, max_gap=60)  # Fill gaps up to 2 seconds at 30fps
        
        if progress_callback:
            progress_callback(0, 100, 'extraction')
        
        # Use original video dimensions - no cropping!
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_number = 0
        frames_written = 0
        
        print(f"Extracting dancer {dancer_id}...")
        print(f"Dancer appears in {len(tracks)} frames")
        print(f"Output: Full-frame video ({width}x{height}) with only relevant segments")
        
        # Write only frames where the dancer is visible - keep original full frame
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_number in dancer_frames:
                # Write the original full frame (no cropping!)
                out.write(frame)
                frames_written += 1
            
            # Progress updates
            if progress_callback and frame_number % 30 == 0:
                progress_pct = int((frame_number / total_frames_to_process) * 100)
                progress_callback(progress_pct, 100, 'extraction')
            
            frame_number += 1
        
        if progress_callback:
            progress_callback(100, 100, 'extraction')
        
        print(f"Wrote {frames_written} frames to output video")
        
        cap.release()
        out.release()
        
        print(f"Extracted video saved to {output_path}")
    
    def generate_dancer_thumbnail(self, video_path, metadata, dancer_id):
        """
        Generate a thumbnail image for a dancer
        """
        video_id = os.path.basename(video_path).replace('.mp4', '')
        
        if video_id not in self.tracker_data:
            raise ValueError("Video data not found. Please reprocess the video.")
        
        tracks = self.tracker_data[video_id]['tracks'][dancer_id]
        
        # Get a frame from the middle of their appearance
        middle_track = tracks[len(tracks) // 2]
        frame_number = middle_track['frame']
        bbox = middle_track['bbox']
        
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            raise ValueError("Could not read frame for thumbnail")
        
        # Extract dancer region
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1 - 20), max(0, y1 - 20)
        x2, y2 = min(frame.shape[1], x2 + 20), min(frame.shape[0], y2 + 20)
        dancer_img = frame[y1:y2, x1:x2]
        
        # Resize to thumbnail
        thumbnail = cv2.resize(dancer_img, (200, 300))
        
        # Save thumbnail
        thumbnail_path = f"outputs/{video_id}_dancer_{dancer_id}_thumb.jpg"
        cv2.imwrite(thumbnail_path, thumbnail)
        
        return thumbnail_path

