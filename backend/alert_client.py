"""
Alert Client for SafeGuard AI Detection Modules
Sends alerts from detection modules to the backend server
"""

import requests
import json
from typing import Optional

class AlertClient:
    """Client for sending alerts to SafeGuard AI backend"""
    
    def __init__(self, backend_url: str = "http://localhost:5000"):
        """
        Initialize alert client
        
        Args:
            backend_url: URL of the backend server (default: http://localhost:5000)
        """
        self.backend_url = backend_url
        self.api_endpoint = f"{backend_url}/api/alerts"
        self.is_connected = False
        self._test_connection()
    
    def _test_connection(self):
        """Test connection to backend"""
        try:
            response = requests.get(f"{self.backend_url}/api/health", timeout=2)
            if response.status_code == 200:
                self.is_connected = True
                print("[AlertClient] Connected to backend server")
            else:
                print("[AlertClient] Backend server not responding properly")
        except Exception as e:
            print(f"[AlertClient] Cannot connect to backend: {e}")
            self.is_connected = False
    
    def send_alert(self, alert_type: str, title: str, body: str, severity: str = 'info') -> bool:
        """
        Send an alert to the backend
        
        Args:
            alert_type: Type of alert ('fire', 'fall', 'ppe', 'collision', etc.)
            title: Alert title/heading
            body: Alert description
            severity: Severity level ('info', 'warning', 'critical')
        
        Returns:
            bool: True if alert was sent successfully, False otherwise
        """
        if not self.is_connected:
            print("[AlertClient] ⚠️  Not connected to backend - alert not sent")
            return False
        
        try:
            payload = {
                'type': alert_type,
                'title': title,
                'body': body,
                'severity': severity
            }
            
            response = requests.post(
                self.api_endpoint,
                json=payload,
                timeout=5
            )
            
            if response.status_code in [200, 201]:
                print(f"[AlertClient] ✅ Alert sent: {title}")
                return True
            else:
                print(f"[AlertClient] ❌ Failed to send alert: HTTP {response.status_code}")
                return False
                
        except Exception as e:
            print(f"[AlertClient] ❌ Error sending alert: {e}")
            return False
    
    def fire_alert(self, body: str = "Fire and smoke detected"):
        """Send fire detection alert"""
        return self.send_alert('fire', '🔥 Fire Detected', body, severity='critical')
    
    def fall_alert(self, body: str = "Worker fall detected"):
        """Send fall detection alert"""
        return self.send_alert('fall', '⬇️ Fall Detected', body, severity='critical')
    
    def ppe_alert(self, body: str = "PPE violation detected"):
        """Send PPE violation alert"""
        return self.send_alert('ppe', '🦺 PPE Violation', body, severity='warning')
    
    def collision_alert(self, body: str = "Collision risk detected"):
        """Send collision detection alert"""
        return self.send_alert('collision', '⚠️ Collision Risk', body, severity='warning')
    
    def get_system_status(self) -> Optional[dict]:
        """Get system status from backend"""
        try:
            response = requests.get(
                f"{self.backend_url}/api/system/status",
                timeout=5
            )
            if response.status_code == 200:
                return response.json()
        except Exception as e:
            print(f"[AlertClient] Error getting system status: {e}")
        return None

if __name__ == "__main__":
    # Example usage
    client = AlertClient()
    
    if client.is_connected:
        # Send test alerts
        client.fire_alert("Test fire detection alert")
        client.fall_alert("Test fall detection alert")
        client.ppe_alert("Test PPE violation alert")
        client.collision_alert("Test collision detection alert")
        
        # Get status
        status = client.get_system_status()
        if status:
            print(f"\nSystem Status: {status}")
