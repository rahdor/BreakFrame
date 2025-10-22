# BreakFrame 🕺

Extract individual dancer footage from your breaking practice videos using AI-powered person detection and tracking.

## Features

- **Automatic Dancer Detection**: Uses YOLOv8 to detect all people in your video
- **Multi-Person Tracking**: Tracks each dancer across all frames using built-in tracking algorithms
- **Individual Footage Extraction**: Extracts and crops video to show only the selected dancer
- **Web Interface**: Easy-to-use web interface for uploading videos and selecting dancers
- **Preview Thumbnails**: See a preview of each detected dancer before extraction

## How It Works

1. **Upload**: Upload your breaking practice video through the web interface
2. **Detection**: The system detects and tracks each dancer throughout the video
3. **Selection**: View all detected dancers and select the one you want
4. **Extraction**: The system creates a new video focused only on your selected dancer
5. **Download**: Download the extracted footage

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Setup

1. Clone or navigate to the repository:
```bash
cd /Users/rahuldoraiswami/BreakFrame
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

The first time you run the application, YOLOv8 will automatically download the pre-trained model (~6MB).

## Usage

1. Start the Flask server:
```bash
python app.py
```

2. Open your web browser and navigate to:
```
http://localhost:5000
```

3. Use the web interface to:
   - Upload your breaking practice video
   - Wait for processing (this may take a few minutes depending on video length)
   - View all detected dancers
   - Click "Extract Footage" on the dancer you want
   - Download the extracted video

## Technical Details

### Computer Vision Pipeline

1. **Person Detection**: YOLOv8 (nano model) detects people in each frame
2. **Object Tracking**: Built-in BoT-SORT tracking maintains dancer identities across frames
3. **Bounding Box Extraction**: Extracts the region around each dancer with padding
4. **Video Composition**: Creates a new video following the selected dancer

### File Structure

```
BreakFrame/
├── app.py                 # Flask web server
├── video_processor.py     # Core video processing logic
├── requirements.txt       # Python dependencies
├── templates/
│   └── index.html        # Web interface
├── uploads/              # Uploaded videos (created automatically)
├── outputs/              # Extracted videos (created automatically)
└── processed/            # Metadata files (created automatically)
```

## Configuration

You can adjust these settings in `app.py`:

- `MAX_CONTENT_LENGTH`: Maximum upload file size (default: 500MB)
- Server host and port (default: 0.0.0.0:5000)

You can adjust these settings in `video_processor.py`:

- `min_frames`: Minimum frames a dancer must appear to be considered valid (default: 10)
- YOLO model: Change 'yolov8n.pt' to a larger model (yolov8s, yolov8m, yolov8l) for better accuracy
- Output dimensions: Adjust padding multipliers for tighter or looser crops

## Performance Tips

1. **Video Length**: Longer videos take more time to process
2. **Resolution**: Lower resolution videos process faster
3. **Model Size**: The nano model (yolov8n) is fastest but less accurate. For better accuracy, use yolov8s or yolov8m
4. **GPU**: If you have a CUDA-capable GPU, PyTorch will automatically use it for faster processing

## Troubleshooting

### "No dancers detected"
- Ensure dancers are clearly visible in the video
- Check that the video has good lighting
- Try a different section of the practice session

### Processing is slow
- Reduce video resolution before uploading
- Use a shorter video clip for testing
- Ensure you have enough RAM (4GB+ recommended)

### Module not found errors
- Make sure all dependencies are installed: `pip install -r requirements.txt`
- Try upgrading pip: `pip install --upgrade pip`

## Future Enhancements

- [ ] Real-time processing progress bar
- [ ] Multiple dancer selection and comparison videos
- [ ] Slow-motion analysis tools
- [ ] Move annotation and feedback
- [ ] Cloud deployment for easier access

## License

MIT License - Feel free to use and modify for your breaking practice!

