"""
SafeGuard AI - System Validation Script
Verifies all project components are in place and ready for deployment.
Usage: python validate_system.py
"""

import os
import json
import sys
from pathlib import Path

class SystemValidator:
    def __init__(self):
        self.project_root = Path(__file__).parent
        self.results = []
        self.passed = 0
        self.failed = 0
    
    def check_file_exists(self, path, description):
        """Check if file exists"""
        full_path = self.project_root / path
        if full_path.exists():
            self.results.append(('✅', f'{description}: {path}'))
            self.passed += 1
            return True
        else:
            self.results.append(('❌', f'{description}: {path} [MISSING]'))
            self.failed += 1
            return False
    
    def check_directory_exists(self, path, description):
        """Check if directory exists"""
        full_path = self.project_root / path
        if full_path.is_dir():
            self.results.append(('✅', f'{description}: {path}/'))
            self.passed += 1
            return True
        else:
            self.results.append(('❌', f'{description}: {path}/ [MISSING]'))
            self.failed += 1
            return False
    
    def check_content_contains(self, path, search_text, description):
        """Check if file contains specific text"""
        full_path = self.project_root / path
        try:
            with open(full_path, 'r', encoding='utf-8') as f:
                content = f.read()
                if search_text in content:
                    self.results.append(('✅', f'{description}'))
                    self.passed += 1
                    return True
                else:
                    self.results.append(('❌', f'{description} [NOT FOUND]'))
                    self.failed += 1
                    return False
        except Exception as e:
            self.results.append(('❌', f'{description} [ERROR: {str(e)}]'))
            self.failed += 1
            return False
    
    def run_validation(self):
        print('\n' + '='*70)
        print('SafeGuard AI - System Validation')
        print('='*70 + '\n')
        
        # Check directory structure
        print('📁 Checking Directory Structure...')
        self.check_directory_exists('ai_detection', 'Detection modules folder')
        self.check_directory_exists('backend', 'Backend server folder')
        self.check_directory_exists('models', 'Models folder')
        self.check_directory_exists('ai_detection/frontend', 'Frontend folder')
        
        # Check detection modules
        print('\n🎥 Checking Detection Modules...')
        self.check_file_exists('ai_detection/collision.py', 'Collision detection')
        self.check_file_exists('ai_detection/fall.py', 'Fall detection')
        self.check_file_exists('ai_detection/firesmoke.py', 'Fire & smoke detection')
        self.check_file_exists('ai_detection/ppe.py', 'PPE detection')
        self.check_file_exists('ai_detection/integrate.py', 'Integrated module')
        self.check_file_exists('ai_detection/requirements.txt', 'Detection dependencies')
        
        # Check model files
        print('\n🤖 Checking Model Files...')
        self.check_file_exists('models/best.pt', 'Fire/smoke model')
        self.check_file_exists('models/ppe.pt', 'PPE model')
        self.check_file_exists('models/yolov8n.pt', 'Object detection model')
        self.check_file_exists('models/yolov8n-pose.pt', 'Pose detection model')
        
        # Check backend components
        print('\n🔧 Checking Backend Components...')
        self.check_file_exists('backend/app.py', 'Flask server')
        self.check_file_exists('backend/alert_client.py', 'Alert client library')
        self.check_file_exists('backend/requirements.txt', 'Backend dependencies')
        
        # Check frontend
        print('\n🌐 Checking Frontend Dashboard...')
        self.check_file_exists('ai_detection/frontend/industrial-safety-dashboard.html', 'Dashboard HTML')
        
        # Check documentation
        print('\n📚 Checking Documentation...')
        self.check_file_exists('README.md', 'Main documentation')
        
        # Check backend code integrity
        print('\n🔍 Checking Backend Code Integrity...')
        self.check_content_contains('backend/app.py', 'class AlertManager', 'AlertManager class')
        self.check_content_contains('backend/app.py', '@socketio.on', 'WebSocket event handlers')
        self.check_content_contains('backend/app.py', '/api/health', 'REST API endpoint')
        self.check_content_contains('backend/alert_client.py', 'class AlertClient', 'AlertClient class')
        self.check_content_contains('backend/alert_client.py', 'def send_alert', 'send_alert method')
        
        # Check frontend code integrity
        print('\n🔍 Checking Frontend Code Integrity...')
        self.check_content_contains('ai_detection/frontend/industrial-safety-dashboard.html', 'socket.io', 'Socket.IO library')
        self.check_content_contains('ai_detection/frontend/industrial-safety-dashboard.html', 'socket.on', 'WebSocket listener')
        self.check_content_contains('ai_detection/frontend/industrial-safety-dashboard.html', 'addAlertFromBackend', 'Alert handler function')
        self.check_content_contains('ai_detection/frontend/industrial-safety-dashboard.html', 'updateConnectionStatus', 'Connection status function')
        
        # Check detection module code integrity
        print('\n🔍 Checking Detection Module Code Integrity...')
        self.check_content_contains('ai_detection/integrate.py', '../models/', 'Relative model paths')
        self.check_content_contains('ai_detection/fall.py', '../models/', 'Relative model paths')
        self.check_content_contains('ai_detection/collision.py', '../models/', 'Relative model paths')
        
        # Print results
        print('\n' + '='*70)
        print('Validation Results')
        print('='*70 + '\n')
        
        for status, message in self.results:
            print(f'{status} {message}')
        
        print('\n' + '='*70)
        print(f'Summary: {self.passed} passed, {self.failed} failed')
        print('='*70 + '\n')
        
        if self.failed == 0:
            print('✅ System validation PASSED - All components ready for deployment!\n')
            return True
        else:
            print(f'❌ System validation FAILED - {self.failed} issue(s) found\n')
            return False
    
    def print_deployment_instructions(self):
        """Print deployment instructions"""
        print('📋 Deployment Instructions:')
        print('─' * 70)
        print('1. Install backend dependencies:')
        print('   cd backend')
        print('   pip install -r requirements.txt\n')
        print('2. Start backend server:')
        print('   python app.py\n')
        print('3. Open frontend dashboard:')
        print('   file:///c:/Workspace/dt-project/ai_detection/frontend/industrial-safety-dashboard.html\n')
        print('4. Verify connection: Look for green dot in top-left corner\n')
        print('5. Test alert: Click "🚨 Test Alert" button\n')
        print('6. (Optional) Run detection module:')
        print('   cd ai_detection')
        print('   python integrate.py\n')
        print('─' * 70 + '\n')

if __name__ == '__main__':
    validator = SystemValidator()
    success = validator.run_validation()
    validator.print_deployment_instructions()
    sys.exit(0 if success else 1)
