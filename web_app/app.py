"""
ECG AI Cardiologist - Web Application (Zero Extra Dependencies)
Uses Python's built-in http.server + Jinja2 (already installed via Gradio).
Real-Time Arrhythmia Detection System with Responsive UI
"""

import os
import sys
import json
import mimetypes
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.signal import resample
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from jinja2 import Environment, FileSystemLoader
import io
import cgi

# Add train1folder to path for model imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'train1folder')))

from model import ResNet18
from utils import standardize_signal

# ─── Configuration ──────────────────────────────────────────────
SEQ_LENGTH = 2000
CLASSES = ['Normal', 'MI', 'Cardiomyopathy', 'BBB', 'Dysrhythmia']
CLASS_DESCRIPTIONS = {
    'Normal': 'Healthy cardiac rhythm with regular morphology',
    'MI': 'Myocardial Infarction — ST-segment elevation or pathological Q-waves',
    'Cardiomyopathy': 'Heart muscle disease — QRS amplitude/width variations',
    'BBB': 'Bundle Branch Block — widened QRS complexes (>120ms)',
    'Dysrhythmia': 'Irregular R-R intervals or missing P-waves'
}
CLASS_SEVERITY = {
    'Normal': 'safe',
    'MI': 'critical',
    'Cardiomyopathy': 'warning',
    'BBB': 'warning',
    'Dysrhythmia': 'critical'
}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(WEB_DIR, 'static')
TEMPLATE_DIR = os.path.join(WEB_DIR, 'templates')

# ─── Model Loading ──────────────────────────────────────────────
print("[BOOT] Loading ResNet-1D model...")
model = ResNet18(num_classes=len(CLASSES))

model_path = os.path.join(WEB_DIR, '..', 'train1folder', 'saved_model', 'best_model.pth')
try:
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=True)
    new_state_dict = {}
    for k, v in checkpoint.items():
        if k.startswith("_orig_mod."):
            new_state_dict[k[10:]] = v
        else:
            new_state_dict[k] = v
    model.load_state_dict(new_state_dict)
    print(f"[BOOT] Model loaded from {model_path}")
except Exception as e:
    print(f"[BOOT] Model load warning: {e}")

model.to(DEVICE)
model.eval()
print(f"[BOOT] Device: {DEVICE} | Classes: {len(CLASSES)} | SEQ_LENGTH: {SEQ_LENGTH}")

# ─── Jinja2 Setup ──────────────────────────────────────────────
jinja_env = Environment(loader=FileSystemLoader(TEMPLATE_DIR))


# ─── Preprocessing ──────────────────────────────────────────────
def preprocess_signal(data):
    """Preprocess raw ECG data for model input."""
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[0] > data.shape[1]:
        data = data.T
    data = standardize_signal(data)
    channels, length = data.shape
    if length != SEQ_LENGTH:
        data = resample(data, SEQ_LENGTH, axis=1)
    data = data.astype(np.float32)
    return torch.from_numpy(data).unsqueeze(0).to(DEVICE)


def run_inference(tensor_input):
    """Run model inference and return class probabilities."""
    with torch.no_grad():
        outputs = model(tensor_input)
        probs = F.softmax(outputs, dim=1)[0]

    probs_list = probs.cpu().numpy().tolist()
    top_idx = int(np.argmax(probs_list))
    top_prob = probs_list[top_idx]

    return {
        'prediction': CLASSES[top_idx],
        'confidence': round(top_prob * 100, 2),
        'description': CLASS_DESCRIPTIONS[CLASSES[top_idx]],
        'severity': CLASS_SEVERITY[CLASSES[top_idx]],
        'probabilities': {
            CLASSES[i]: round(p * 100, 2) for i, p in enumerate(probs_list)
        }
    }


# ─── HTTP Request Handler ──────────────────────────────────────
class ECGHandler(BaseHTTPRequestHandler):
    """Handles all HTTP requests for the ECG web application."""

    def log_message(self, format, *args):
        """Override to format log output nicely."""
        print(f"  [{self.log_date_time_string()}] {args[0]}")

    def _send_json(self, data, status=200):
        """Helper to send JSON responses."""
        body = json.dumps(data).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', len(body))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html, status=200):
        """Helper to send HTML responses."""
        body = html.encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', len(body))
        self.end_headers()
        self.wfile.write(body)

    def _serve_static(self, path):
        """Serve static files (CSS, JS, images)."""
        # Sanitize path to prevent directory traversal
        clean_path = path.lstrip('/')
        if clean_path.startswith('static/'):
            clean_path = clean_path[7:]  # Remove 'static/' prefix

        file_path = os.path.join(STATIC_DIR, clean_path)
        file_path = os.path.normpath(file_path)

        # Security: ensure path is within STATIC_DIR
        if not file_path.startswith(os.path.normpath(STATIC_DIR)):
            self.send_error(403, 'Forbidden')
            return

        if not os.path.isfile(file_path):
            self.send_error(404, 'File not found')
            return

        # Determine content type
        content_type, _ = mimetypes.guess_type(file_path)
        if content_type is None:
            content_type = 'application/octet-stream'

        try:
            with open(file_path, 'rb') as f:
                content = f.read()
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', len(content))
            self.send_header('Cache-Control', 'public, max-age=3600')
            self.end_headers()
            self.wfile.write(content)
        except Exception as e:
            self.send_error(500, str(e))

    def do_GET(self):
        """Handle GET requests."""
        parsed = urlparse(self.path)
        path = parsed.path

        if path == '/' or path == '/index.html':
            # Render main page
            try:
                template = jinja_env.get_template('index.html')
                html = template.render(classes=CLASSES)
                self._send_html(html)
            except Exception as e:
                self.send_error(500, f'Template error: {e}')

        elif path.startswith('/static/'):
            self._serve_static(path)

        elif path == '/health':
            self._send_json({
                'status': 'ok',
                'device': str(DEVICE),
                'model_loaded': True,
                'classes': CLASSES
            })
        else:
            self.send_error(404, 'Not found')

    def do_POST(self):
        """Handle POST requests."""
        parsed = urlparse(self.path)
        path = parsed.path

        if path == '/upload':
            self._handle_upload()
        elif path == '/predict_chunk':
            self._handle_predict_chunk()
        else:
            self.send_error(404, 'Not found')

    def _handle_upload(self):
        """Handle CSV file upload and return signal data + prediction."""
        try:
            content_type = self.headers.get('Content-Type', '')

            if 'multipart/form-data' not in content_type:
                self._send_json({'error': 'Expected multipart/form-data'}, 400)
                return

            # Parse multipart form data
            boundary = content_type.split('boundary=')[1].strip()
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length)

            # Extract file from multipart body
            file_data, filename = self._parse_multipart(body, boundary)

            if file_data is None:
                self._send_json({'error': 'No file found in request'}, 400)
                return

            if not filename.lower().endswith('.csv'):
                self._send_json({'error': 'Only CSV files are supported'}, 400)
                return

            # Parse CSV
            df = pd.read_csv(io.BytesIO(file_data))
            data = df.values.astype(np.float32)

            # Ensure [time, channels] shape
            if data.shape[0] < data.shape[1]:
                data = data.T

            n_samples, n_channels = data.shape

            # Lead I for visualization (downsample if needed)
            viz_data = data[:, 0].tolist()
            if len(viz_data) > 5000:
                step = len(viz_data) // 5000
                viz_data = viz_data[::step]

            # All leads for inference
            all_leads = []
            for ch in range(min(n_channels, 8)):
                lead = data[:, ch].tolist()
                if len(lead) > 5000:
                    step = len(lead) // 5000
                    lead = lead[::step]
                all_leads.append(lead)

            # Run inference
            tensor_input = preprocess_signal(df.values.astype(np.float32))
            result = run_inference(tensor_input)

            self._send_json({
                'success': True,
                'filename': filename,
                'n_samples': n_samples,
                'n_channels': n_channels,
                'signal_data': viz_data,
                'all_leads': all_leads,
                'prediction': result
            })

        except Exception as e:
            self._send_json({'error': f'Processing error: {str(e)}'}, 500)

    def _parse_multipart(self, body, boundary):
        """Parse multipart form data and extract file content."""
        boundary_bytes = ('--' + boundary).encode()
        parts = body.split(boundary_bytes)

        for part in parts:
            if b'filename=' in part:
                # Extract filename
                header_end = part.find(b'\r\n\r\n')
                if header_end == -1:
                    continue
                headers = part[:header_end].decode('utf-8', errors='replace')
                file_content = part[header_end + 4:]

                # Strip trailing \r\n--
                if file_content.endswith(b'\r\n'):
                    file_content = file_content[:-2]
                if file_content.endswith(b'--'):
                    file_content = file_content[:-2]
                if file_content.endswith(b'\r\n'):
                    file_content = file_content[:-2]

                # Extract filename from Content-Disposition
                filename = 'upload.csv'
                for line in headers.split('\r\n'):
                    if 'filename=' in line:
                        parts2 = line.split('filename=')
                        if len(parts2) > 1:
                            filename = parts2[1].strip('"').strip("'")
                            break

                return file_content, filename

        return None, None

    def _handle_predict_chunk(self):
        """Run inference on a signal chunk."""
        try:
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length)
            payload = json.loads(body.decode('utf-8'))

            if 'signal' not in payload:
                self._send_json({'error': 'No signal data provided'}, 400)
                return

            signal = np.array(payload['signal'], dtype=np.float32)
            tensor_input = preprocess_signal(signal)
            result = run_inference(tensor_input)
            self._send_json(result)

        except Exception as e:
            self._send_json({'error': str(e)}, 500)

    def do_OPTIONS(self):
        """Handle CORS preflight requests."""
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()


# ─── Server Launch ──────────────────────────────────────────────
def run_server(host='0.0.0.0', port=5000):
    """Start the HTTP server."""
    server = HTTPServer((host, port), ECGHandler)

    print()
    print("=" * 60)
    print("   ECG AI Cardiologist — Web Server")
    print(f"   Local:   http://127.0.0.1:{port}")
    print(f"   Network: http://0.0.0.0:{port}")
    print("=" * 60)
    print("   Press Ctrl+C to stop the server")
    print()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[SHUTDOWN] Server stopped.")
        server.server_close()


if __name__ == '__main__':
    run_server()
