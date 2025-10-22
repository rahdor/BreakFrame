from flask import Flask, request, jsonify, send_file, render_template
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import os
import cv2
import numpy as np
from pathlib import Path
import json
from video_processor import VideoProcessor
import threading

app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

# Configuration
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
PROCESSED_FOLDER = 'processed'

for folder in [UPLOAD_FOLDER, OUTPUT_FOLDER, PROCESSED_FOLDER]:
    os.makedirs(folder, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER
app.config['PROCESSED_FOLDER'] = PROCESSED_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size

video_processor = VideoProcessor()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/upload', methods=['POST'])
def upload_video():
    """Upload and process video to detect dancers"""
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Save uploaded file
    video_id = os.urandom(16).hex()
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{video_id}.mp4")
    file.save(video_path)
    
    # Progress callback for WebSocket updates
    def progress_callback(current, total, stage):
        socketio.emit('progress', {
            'video_id': video_id,
            'current': current,
            'total': total,
            'stage': stage,
            'percentage': int((current / total) * 100)
        })
    
    try:
        # Process video to detect and track dancers with progress updates
        dancers_data = video_processor.process_video(video_path, video_id, progress_callback)
        
        # Save metadata
        metadata_path = os.path.join(app.config['PROCESSED_FOLDER'], f"{video_id}_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(dancers_data, f)
        
        return jsonify({
            'video_id': video_id,
            'dancers': dancers_data['dancers'],
            'total_frames': dancers_data['total_frames'],
            'fps': dancers_data['fps']
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/extract/<video_id>/<int:dancer_id>', methods=['POST'])
def extract_dancer(video_id, dancer_id):
    """Extract footage of a specific dancer"""
    try:
        metadata_path = os.path.join(app.config['PROCESSED_FOLDER'], f"{video_id}_metadata.json")
        if not os.path.exists(metadata_path):
            return jsonify({'error': 'Video not found'}), 404
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{video_id}.mp4")
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], f"{video_id}_dancer_{dancer_id}.mp4")
        
        # Progress callback for WebSocket updates
        def progress_callback(current, total, stage):
            socketio.emit('progress', {
                'video_id': video_id,
                'dancer_id': dancer_id,
                'current': current,
                'total': total,
                'stage': stage,
                'percentage': int((current / total) * 100)
            })
        
        # Extract the dancer's footage with progress updates
        video_processor.extract_dancer_footage(video_path, metadata, dancer_id, output_path, progress_callback)
        
        return jsonify({
            'output_video': f"{video_id}_dancer_{dancer_id}.mp4",
            'download_url': f"/api/download/{video_id}_dancer_{dancer_id}.mp4"
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/download/<filename>', methods=['GET'])
def download_file(filename):
    """Download the extracted video"""
    file_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
    if not os.path.exists(file_path):
        return jsonify({'error': 'File not found'}), 404
    
    return send_file(file_path, as_attachment=True)

@app.route('/api/preview/<video_id>/<int:dancer_id>', methods=['GET'])
def preview_dancer(video_id, dancer_id):
    """Get preview thumbnail of a dancer"""
    try:
        metadata_path = os.path.join(app.config['PROCESSED_FOLDER'], f"{video_id}_metadata.json")
        if not os.path.exists(metadata_path):
            return jsonify({'error': 'Video not found'}), 404
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{video_id}.mp4")
        thumbnail_path = video_processor.generate_dancer_thumbnail(video_path, metadata, dancer_id)
        
        return send_file(thumbnail_path, mimetype='image/jpeg')
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/merge/<video_id>', methods=['POST'])
def merge_dancers(video_id):
    """Manually merge two dancers based on user feedback"""
    try:
        data = request.json
        dancer_id_1 = data.get('dancer_id_1')
        dancer_id_2 = data.get('dancer_id_2')
        
        if dancer_id_1 is None or dancer_id_2 is None:
            return jsonify({'error': 'Both dancer IDs required'}), 400
        
        metadata_path = os.path.join(app.config['PROCESSED_FOLDER'], f"{video_id}_metadata.json")
        if not os.path.exists(metadata_path):
            return jsonify({'error': 'Video not found'}), 404
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        # Merge the dancers in the processor's tracker data
        result = video_processor.manual_merge_dancers(video_id, dancer_id_1, dancer_id_2)
        
        # Update metadata
        metadata['dancers'] = result['dancers']
        
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f)
        
        return jsonify({
            'success': True,
            'dancers': result['dancers'],
            'message': f'Merged dancer {dancer_id_2} into {dancer_id_1}'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@socketio.on('connect')
def handle_connect():
    print('Client connected')
    emit('connected', {'message': 'Connected to BreakFrame server'})

@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected')

if __name__ == '__main__':
    socketio.run(app, debug=True, host='0.0.0.0', port=5000, allow_unsafe_werkzeug=True)

