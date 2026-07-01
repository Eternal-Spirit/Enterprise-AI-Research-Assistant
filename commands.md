# Research Assistant Commands Cheat Sheet

Here is a list of all the commands you need to run, manage, and work on your project.

### 1. Activating the Virtual Environment
Before running any Python code or installing packages, you must activate the virtual environment so your terminal knows where the packages are.

**For PowerShell (Recommended):**
```powershell
.\.venv\Scripts\Activate.ps1
```

**For Command Prompt (cmd):**
```cmd
.venv\Scripts\activate.bat
```
*(You will know it worked when you see `(.venv)` appear at the beginning of your terminal prompt).*

### 2. Running the Backend Server (FastAPI)
*Make sure your virtual environment is active first!*

```bash
# Run the backend with hot-reloading (port 8000)
python -m uvicorn api:app --reload
```

### 3. Running the Frontend Server (Vite + React)
You need to open a **separate, second terminal** for the frontend.

```bash
# Navigate into the frontend folder
cd frontend

# Start the frontend dev server (port 5173)
npm.cmd run dev
```

### 4. Installing New Dependencies
If you ever need to add new Python or Node packages in the future:

**Python (Backend):**
```bash
# Make sure venv is active first
pip install <package-name>

# Update your requirements.txt file to save it
pip freeze > requirements.txt
```

**Node (Frontend):**
```bash
cd frontend
npm.cmd install <package-name>
```

### 5. Building the Frontend for Production
If you want to package the frontend into static files (HTML/CSS/JS) for final deployment:
```bash
cd frontend
npm.cmd run build
```
