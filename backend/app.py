"""
SafeGuard AI Backend Server
Handles alerts from detection modules and serves to frontend
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
from flask_socketio import SocketIO, emit
from datetime import datetime
from collections import deque
import threading
import time

app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

# Alert manager
class AlertManager:
    def __init__(self, max_alerts=100):
        self.alerts = deque(maxlen=max_alerts)
        self.counters = {
            'fire': 0,
            'fall': 0,
            'ppe': 0,
            'collision': 0,
            'total': 0
        }
        self.lock = threading.Lock()
    
    def add_alert(self, alert_type, title, body, severity='info'):
        """Add an alert to the system"""
        with self.lock:
            alert = {
                'id': len(self.alerts),
                'timestamp': datetime.now().isoformat(),
                'type': alert_type,
                'title': title,
                'body': body,
                'severity': severity
            }
            self.alerts.append(alert)
            
            # Update counters
            if alert_type in self.counters:
                self.counters[alert_type] += 1
            self.counters['total'] += 1
            
            return alert
    
    def get_alerts(self, limit=10):
        """Get recent alerts"""
        with self.lock:
            return list(reversed(list(self.alerts)))[:limit]
    
    def get_counters(self):
        """Get alert counters"""
        with self.lock:
            return dict(self.counters)
    
    def reset_counters(self):
        """Reset alert counters"""
        with self.lock:
            self.counters = {k: 0 for k in self.counters}

# Global alert manager
alert_manager = AlertManager()

# ─────────────────────────────────────────────────────────────
# REST API Endpoints
# ─────────────────────────────────────────────────────────────

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'operational',
        'service': 'SafeGuard AI Backend',
        'timestamp': datetime.now().isoformat()
    }), 200

@app.route('/api/alerts', methods=['GET'])
def get_alerts():
    """Get all recent alerts"""
    limit = request.args.get('limit', 10, type=int)
    alerts = alert_manager.get_alerts(limit)
    return jsonify({
        'alerts': list(alerts),
        'total': len(alerts),
        'counters': alert_manager.get_counters()
    }), 200

@app.route('/api/alerts/counters', methods=['GET'])
def get_counters():
    """Get alert counters"""
    return jsonify(alert_manager.get_counters()), 200

@app.route('/api/alerts', methods=['POST'])
def create_alert():
    """Create a new alert (from detection system)"""
    data = request.get_json()
    
    if not data or 'type' not in data or 'title' not in data:
        return jsonify({'error': 'Missing required fields: type, title'}), 400
    
    alert = alert_manager.add_alert(
        alert_type=data.get('type', 'unknown'),
        title=data.get('title', 'Alert'),
        body=data.get('body', 'An alert was triggered'),
        severity=data.get('severity', 'info')
    )
    
    # Log alert to console
    print(f"[ALERT] {alert['severity'].upper()} - {alert['title']}")
    print(f"        Type: {alert['type']} | Body: {alert['body']}")
    print(f"        Timestamp: {alert['timestamp']}")
    
    # Broadcast to all connected WebSocket clients
    socketio.emit('new_alert', alert, skip_sid=None)
    
    return jsonify({
        'status': 'success',
        'alert': alert
    }), 201

@app.route('/api/system/status', methods=['GET'])
def system_status():
    """Get system status"""
    counters = alert_manager.get_counters()
    return jsonify({
        'system': 'operational',
        'modules': {
            'fire': {'status': 'active', 'alerts': counters['fire']},
            'fall': {'status': 'active', 'alerts': counters['fall']},
            'ppe': {'status': 'active', 'alerts': counters['ppe']},
            'collision': {'status': 'active', 'alerts': counters['collision']}
        },
        'total_alerts': counters['total'],
        'timestamp': datetime.now().isoformat()
    }), 200

# ─────────────────────────────────────────────────────────────
# WebSocket Events
# ─────────────────────────────────────────────────────────────

@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    print(f'[WebSocket] 🟢 Client connected (IP: {request.remote_addr})')
    # Send initial state
    emit('initial_state', {
        'alerts': alert_manager.get_alerts(10),
        'counters': alert_manager.get_counters(),
        'timestamp': datetime.now().isoformat()
    })

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    print(f'[WebSocket] Client disconnected')

@socketio.on('request_alerts')
def handle_alert_request(data):
    """Handle alert request from client"""
    limit = data.get('limit', 10) if data else 10
    alerts = alert_manager.get_alerts(limit)
    emit('alerts_data', {
        'alerts': list(alerts),
        'counters': alert_manager.get_counters(),
        'timestamp': datetime.now().isoformat()
    })

@socketio.on('trigger_test_alert')
def handle_test_alert(data):
    """Handle test alert trigger"""
    alert_type = data.get('type', 'test') if data else 'test'
    
    titles = {
        'fire': '🔥 Fire Detected',
        'fall': '⬇️ Fall Detected',
        'ppe': '🦺 PPE Violation',
        'collision': '⚠️ Collision Risk',
        'test': '⚙️ Test Alert'
    }
    
    bodies = {
        'fire': 'Fire and smoke detected in monitored area',
        'fall': 'Worker fall detected via pose estimation',
        'ppe': 'Missing or improper personal protective equipment',
        'collision': 'Collision risk detected between objects',
        'test': 'This is a test alert from the backend'
    }
    
    alert = alert_manager.add_alert(
        alert_type=alert_type,
        title=titles.get(alert_type, 'Alert'),
        body=bodies.get(alert_type, 'An alert was triggered'),
        severity='critical' if alert_type in ['fire', 'fall'] else 'warning'
    )
    
    # Log alert to console
    print(f"[ALERT] {alert['severity'].upper()} - {alert['title']}")
    print(f"        Type: {alert['type']} | Body: {alert['body']}")
    print(f"        Timestamp: {alert['timestamp']}")
    
    # Broadcast to all clients
    socketio.emit('new_alert', alert, skip_sid=None)

# ─────────────────────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("""
    ╔═══════════════════════════════════════════════════════════╗
    ║        SafeGuard AI - Backend Server                      ║
    ║        Industrial Safety Monitoring System                ║
    ╚═══════════════════════════════════════════════════════════╝
    """)
    print("[INFO] Starting SafeGuard AI Backend Server...")
    print("[INFO] Server running on http://localhost:5000")
    print("[INFO] WebSocket endpoint: ws://localhost:5000/socket.io")
    print("[INFO] API Documentation:")
    print("       - GET  /api/health              - Health check")
    print("       - GET  /api/alerts              - Get all alerts")
    print("       - POST /api/alerts              - Create new alert")
    print("       - GET  /api/alerts/counters     - Get alert counters")
    print("       - GET  /api/system/status       - Get system status")
    print("[INFO] Press CTRL+C to stop the server\n")
    
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)
