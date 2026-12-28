# AgriPest — Simple Windows Setup & Run Guide

Follow these steps in **Windows PowerShell** to run AgriPest on your computer.

---

## Step 1: Open the Project Folder in PowerShell
```powershell
cd "c:\Users\Laptop\OneDrive\Desktop\AI-Image-Classification\AI_PROJECT-main"
```

## Step 2: Install Required Python Packages (One-Time Setup)
```powershell
py -3.11 -m pip install -r AI_PROJECT\backend\requirements.txt
```
*(Note: Using Python 3.11 avoids Windows 260-character path limit issues that occur inside deep `venv` folders.)*

## Step 3: (Optional) Add Your Gemini API Key for Live Identification
The project **starts without `.env`**, and you can explore the full UI, English/Hindi toggle, crop selector, and local history right away.  
To enable **live AI insect identification**, copy `.env.example` to `.env` and add your key from Google AI Studio:
```powershell
copy .env.example .env
notepad .env
```
Replace `your_gemini_api_key_here` with your real key and save the file.

## Step 4: Start the Project (Easy One-Command Way)
```powershell
.\start.ps1
```
This automatically starts:
- **Backend API:** `http://127.0.0.1:5000`
- **Frontend Website:** `http://localhost:8000` (opens in your browser)

Press **Ctrl + C** in PowerShell whenever you want to stop both servers.

---

## Alternative: Start Backend and Frontend Manually (Two Terminals)
**Terminal 1 (Backend):**
```powershell
cd "c:\Users\Laptop\OneDrive\Desktop\AI-Image-Classification\AI_PROJECT-main\AI_PROJECT\backend"
py -3.11 app.py
```

**Terminal 2 (Frontend):**
```powershell
cd "c:\Users\Laptop\OneDrive\Desktop\AI-Image-Classification\AI_PROJECT-main\AI_PROJECT\ai"
python -m http.server 8000
```
Then open `http://localhost:8000` in your browser.
