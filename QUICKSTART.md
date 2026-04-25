# SafeGuard AI - Quick Start Guide

## 🚀 Get Started in 5 Minutes

### Step 1: Install Backend Dependencies (2 min)

```powershell
cd c:\Workspace\dt-project\backend
pip install -r requirements.txt
```

Expected: All packages installed successfully

### Step 2: Start Backend Server (1 min)

```powershell
cd c:\Workspace\dt-project\backend
python app.py
```

Expected output:
```
 * SafeGuard AI Backend Server running on http://0.0.0.0:5000
 * Environment: development
 * Debug mode: on
```

**Keep this terminal open** - backend must run in background

### Step 3: Open Frontend Dashboard (1 min)

Open in browser:
```
file:///c:/Workspace/dt-project/ai_detection/frontend/industrial-safety-dashboard.html
```

Or copy/paste into browser address bar.

### Step 4: Verify Connection (1 min)

✅ **Connection Verified**: Green dot appears in top-left corner
- Green = connected to backend
- Yellow = backend offline

### Step 5: Test Alert System

Click the **"🚨 Test Alert"** button to send a test alert.

Expected:
- Alert appears in "Recent Alerts" feed
- Alert counter increments
- Alert severity color displays (red=critical, orange=warning)

---

## 📊 Dashboard Overview

| Section | Purpose |
|---------|---------|
| **Connection Indicator** | Green=online, Yellow=offline |
| **Module Statistics** | Live counters for each detection type |
| **Alert Feed** | Last 10 real-time alerts with timestamps |
| **Test Button** | Simulate alerts without detection module |

---

## 🎥 Running Detection Modules

### Option 1: Run Integrated System (All 5 modules)

```powershell
cd c:\Workspace\dt-project
python ai_detection/integrate.py
```

This will:
- Load all 4 detection models
- Process video input from webcam
- Send alerts to backend in real-time
- Appear on dashboard immediately

### Option 2: Run Individual Modules

Fire & Smoke Detection:
```powershell
python ai_detection/firesmoke.py
```

Fall Detection:
```powershell
python ai_detection/fall.py
```

PPE Detection:
```powershell
python ai_detection/ppe.py
```

Collision Detection:
```powershell
python ai_detection/collision.py
```

---

## 🔌 System Requirements

- **Python**: 3.8+
- **Backend**: Running on http://localhost:5000
- **Frontend Browser**: Chrome, Firefox, Safari, Edge (any modern browser)
- **GPU** (Optional): NVIDIA GPU with CUDA for faster detection

---

## ❓ Troubleshooting

### Backend won't start
```
Error: Address already in use
→ Kill process: taskkill /F /IM python.exe
→ Or change port in backend/app.py (default: 5000)
```

### Frontend can't connect (yellow dot)
```
→ Verify backend is running in terminal
→ Check http://localhost:5000/api/health in browser
→ If CORS error: Verify CORS enabled in backend/app.py
```

### Test alert button doesn't work
```
→ Browser console (F12) should show WebSocket connection
→ If error: Check backend console for connection issues
```

### Detection models slow/crashing
```
→ Running CPU only? Very slow (expect 0.2-0.5 FPS)
→ Need GPU acceleration: Install torch with CUDA
→ Or reduce resolution in detection modules
```

---

## 📚 Full Documentation

See [README.md](README.md) for:
- Complete API reference
- Module documentation
- Developer guide
- Performance tuning
- Database integration guide

---

## 🎯 What Happens Next

1. **Backend** aggregates all alerts from detection modules
2. **WebSocket** broadcasts alerts to all connected browsers in real-time
3. **Dashboard** updates live counters and alert feed
4. **History** maintains last 100 alerts (configurable)

---

## 💡 Pro Tips

- **Test First**: Always click "Test Alert" before running detection
- **Monitor Backend**: Keep backend terminal visible for debugging
- **Check Logs**: All events logged to backend terminal
- **Fallback Mode**: If backend offline, test button uses local alerts
- **Auto-Reconnect**: Dashboard automatically reconnects if backend restarts

---

**System Status**: ✅ All components verified and ready. Enjoy real-time industrial safety monitoring!
