# SafeGuard AI - Industrial Safety Detection System

A comprehensive real-time industrial safety monitoring system with 5 specialized detection modules using Y OLOv8 and pose detection models.

## System Architecture

```
Detection Modules (Python)
    ↓
Alert Client Library (alert_client.py)
    ↓
Flask Backend Server (app.py) - REST API + WebSocket
    ↓
Frontend Dashboard (industrial-safety-dashboard.html) - Real-time alerts
```

## Project Structure

```
dt-project/
├── ai_detection/
│   ├── collision.py           # Collision detection module
│   ├── fall.py               # Fall detection with pose estimation
│   ├── firesmoke.py          # Fire & smoke detection
│   ├── ppe.py                # PPE (Personal Protective Equipment) validation
│   ├── integrate.py          # Master module combining all detections
│   ├── requirements.txt       # Python dependencies (detection modules)
│   └── frontend/
│       └── industrial-safety-dashboard.html  # Real-time dashboard
├── backend/
│   ├── app.py                # Flask server + WebSocket handler
│   ├── alert_client.py       # Python client library for alerts
│   └── requirements.txt       # Backend dependencies
└── models/
    ├── best.pt               # Fire/smoke detection model
    ├── ppe.pt               # PPE detection model
    ├── yolov8n.pt           # General object detection model
    └── yolov8n-pose.pt      # Pose estimation model
```

## Installation & Setup

### 1. Install Detection Module Dependencies

```bash
cd c:\Workspace\dt-project
pip install -r ai_detection/requirements.txt
```

**Package Versions** (compatible with YOLOv8, PyTorch, OpenCV):
- opencv-python >= 4.8.0
- numpy >= 1.24.0
- torch >= 2.0.0
- ultralytics >= 8.0.0
- torchvision >= 0.15.0

### 2. Install Backend Dependencies

```bash
cd c:\Workspace\dt-project\backend
pip install -r requirements.txt
```

**Backend Stack**:
- Flask >= 2.3.0
- flask-cors >= 4.0.0
- flask-socketio >= 5.3.0
- python-socketio >= 5.9.0
- python-engineio >= 4.7.0
- python-dotenv >= 1.0.0
- requests >= 2.31.0

### 3. Start Backend Server

```bash
cd c:\Workspace\dt-project\backend
python app.py
```

**Expected Output**:
```
 * SafeGuard AI Backend Server running on http://0.0.0.0:5000
 * WebSocket handler initialized
 * Environment: development
 * Debug mode: on
```

### 4. Open Frontend Dashboard

Open the frontend dashboard in a web browser:
```
file:///c:/Workspace/dt-project/ai_detection/frontend/industrial-safety-dashboard.html
```

**Verification**:
- Look for green connection indicator (top-left) when backend is running
- Yellow indicator when backend is offline
- Test button ("🚨 Test Alert") will post alerts to backend

### 5. Run Detection Modules

For real-time detection from video source:

```bash
cd c:\Workspace\dt-project
python ai_detection/integrate.py
```

Or run individual modules:
- `python ai_detection/firesmoke.py`
- `python ai_detection/fall.py`
- `python ai_detection/ppe.py`
- `python ai_detection/collision.py`

## Detection Modules

### 1. Fire & Smoke Detection (`firesmoke.py`)
- **Model**: best.pt (custom fire/smoke detection)
- **Alert Type**: `fire`
- **Severity**: Critical
- **Trigger**: Fire or smoke detected in frame

### 2. Fall Detection (`fall.py`)
- **Model**: yolov8n-pose.pt (pose estimation)
- **Alert Type**: `fall`
- **Severity**: Critical
- **Trigger**: Worker fall <70% aspect ratio + ground proximity
- **Method**: Pose keypoint analysis (head, shoulders, hips, knees)

### 3. PPE Detection (`ppe.py`)
- **Model**: ppe.pt (PPE classification)
- **Alert Type**: `ppe`
- **Severity**: Warning
- **Trigger**: Missing helmet, vest, or gloves
- **Classes**: hardhat, gloves, mask, safety_vest

### 4. Collision Detection (`collision.py`)
- **Model**: yolov8n.pt (general object detection)
- **Alert Type**: `collision`
- **Severity**: Warning
- **Trigger**: Multiple objects with IOU > 0.3 (intersection over union)
- **Method**: Bounding box analysis with IOU calculation

### 5. Integrated Module (`integrate.py`)
- **Combines**: All 4 detection modules in single process
- **Optimized**: Processes every 2nd frame for performance
- **Device**: Auto-detects CUDA (GPU) if available, falls back to CPU
- **Output**: Consolidated alerts to backend

## Alert Flow

### Backend API Endpoints

#### Health Check
```
GET /api/health
Response: { "status": "healthy" }
```

#### Submit Alert
```
POST /api/alerts
Body: {
  "type": "fire|fall|ppe|collision",
  "title": "Alert Title",
  "body": "Alert Description",
  "severity": "critical|warning|info"
}
Response: { "id": "uuid", "timestamp": "ISO8601" }
```

#### Retrieve Alerts
```
GET /api/alerts
Query params: ?limit=20&severity=critical
Response: [ { alert object }, ... ]
```

#### Alert Counters
```
GET /api/alerts/counters
Response: {
  "fire": 5,
  "fall": 2,
  "ppe": 8,
  "collision": 3
}
```

#### System Status
```
GET /api/system/status
Response: {
  "uptime": "00:15:23",
  "total_alerts": 18,
  "alerts_by_type": {...},
  "memory_usage": "45.2 MB"
}
```

### WebSocket Events

**Server → Client**:
- `connect` - Connection established
- `initial_state` - Historical alerts on connect
- `new_alert` - Real-time alert broadcast
- `alerts_data` - Periodic counter updates
- `disconnect` - Connection lost

**Client → Server**:
- `trigger_test_alert` - Emit: `{ "type": "fire|fall|ppe|collision" }`

## Alert Severity Levels

| Severity | Color | Usage |
|----------|-------|-------|
| **critical** | 🔴 Red | Fire, Fall |
| **warning** | 🟡 Orange | PPE violations, Collision risk |
| **info** | 🔵 Blue | System messages, tests |

## Frontend Features

### Real-Time Dashboard
- **Connection Status**: Green dot = connected, Yellow = offline
- **Module Cards**: Show active detection module with visual feedback
- **Stats Panel**: Live counters for each detection type
- **Alert Feed**: Last 10 alerts with timestamp, severity, title, body
- **Test Button**: Simulate random alerts for testing

### Auto-Reconnection
- Automatic retry with exponential backoff (1s → 5s, max 5 attempts)
- Visual feedback during connection issues
- Graceful fallback to local alert testing

## Usage Examples

### Python: Send Alert to Backend

```python
from backend.alert_client import AlertClient

# Initialize client
client = AlertClient("http://localhost:5000")

# Send generic alert
client.send_alert(
    type="fire",
    title="🔥 Fire Detected",
    body="Fire in warehouse zone A",
    severity="critical"
)

# Or use convenience methods
client.fire_alert("Fire in zone A")
client.fall_alert("Worker fell at station 3")
client.ppe_alert("Missing helmet")
client.collision_alert("Forklift collision detected")

# Get system status
status = client.get_system_status()
print(f"Total alerts: {status['total_alerts']}")
```

### JavaScript: Connect to Backend (Frontend Already Integrated)

```javascript
// Socket.IO connection is auto-initialized on page load
// Listen to incoming alerts
socket.on('new_alert', (alert) => {
    console.log(`New alert: ${alert.title}`);
});

// Trigger test alert
socket.emit('trigger_test_alert', { type: 'fire' });
```

## Troubleshooting

### Backend Won't Start
- **Error**: `Address already in use`
  - Solution: Change port in `backend/app.py` (default: 5000)
  - Or: Kill existing process: `netstat -ano | findstr :5000` → `taskkill /PID <PID> /F`

- **Error**: `ModuleNotFoundError: No module named 'flask'`
  - Solution: Run `pip install -r backend/requirements.txt` from backend folder

### Frontend Can't Connect to Backend
- **Issue**: Yellow connection indicator
  - Verify backend is running: `http://localhost:5000/api/health`
  - Check CORS setting in `backend/app.py` (should allow all origins)
  - Try opening frontend with `http://` instead of `file://` protocol

- **Issue**: WebSocket connection timeout
  - Increase retry attempts in `frontend/industrial-safety-dashboard.html` (line ~880)
  - Check firewall allowing port 5000

### Detection Module Errors
- **Error**: `FileNotFoundError: models/best.pt`
  - Verify model files exist in `c:\Workspace\dt-project\models\`
  - Check model paths use relative `../models/` format

- **Error**: `CUDA out of memory`
  - Solution: Edit detection module to force CPU: `device = 'cpu'`
  - Or reduce frame resolution or batch size

## Performance Optimization

### GPU Acceleration
- Models automatically detect CUDA availability
- Check GPU availability: `python -c "import torch; print(torch.cuda.is_available())"`
- Manual override in Python files: `device = 'cuda'` or `device = 'cpu'`

### Frame Rate Optimization
- `integrate.py` processes every 2nd frame by default (set `frame_skip=1` for all frames)
- Reduces CPU/GPU load and backend alert spam
- Trade-off: Slightly delayed detection

### Alert History
- Backend stores maximum 100 recent alerts in memory (configurable in `AlertManager`)
- Older alerts removed automatically
- For persistent storage: Modify to use database

## Development Notes

### Adding New Detection Module
1. Create new Python file in `ai_detection/`
2. Import AlertClient: `from alert_client import AlertClient`
3. Initialize in main function: `client = AlertClient()`
4. Send alerts: `client.send_alert(type, title, body, severity)`
5. Add new module card to frontend HTML
6. Update alert counter tracking

### Extending Backend
- Add new REST endpoints in `backend/app.py`
- Add new WebSocket events for specific modules
- Implement database storage instead of in-memory deque
- Add authentication/authorization layers

### Database Integration (Future)
- Replace `AlertManager.alerts` deque with SQLAlchemy models
- Add persistence and historical queries
- Enable date range filtering and export

## License

Proprietary - SafeGuard AI Industrial Safety System

## Support

For issues or questions, refer to module docstrings and code comments.

---

**System Ready**: All components installed and configured. Backend running on http://localhost:5000, Frontend dashboard available via HTML file, 5 detection modules ready for deployment.
