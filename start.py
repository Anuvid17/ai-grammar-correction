import os
import sys
import time
import signal
import subprocess
import urllib.request
import urllib.error
import webbrowser
from pathlib import Path

# Set UTF-8 encoding for Windows console output if supported
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Base Directory
BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"

BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8000
BACKEND_HEALTH_URL = f"http://{BACKEND_HOST}:{BACKEND_PORT}/health"
FRONTEND_URL = "http://localhost:5173"

processes = []

def print_banner():
    print("\n" + "=" * 70)
    print("      AI GRAMMAR CORRECTION APPLICATION LAUNCHER")
    print("=" * 70)
    print("  * Model: Fine-Tuned FLAN-T5-base (PyTorch)")
    print("  * Backend: FastAPI (http://127.0.0.1:8000)")
    print("  * Frontend: React + Vite (http://localhost:5173)")
    print("=" * 70 + "\n")

def cleanup(signum=None, frame=None):
    print("\n\n[STARTUP] Shutting down application services...")
    for p in processes:
        if p and p.poll() is None:
            try:
                if os.name == "nt":
                    # On Windows, kill process tree cleanly
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(p.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL
                    )
                else:
                    p.terminate()
            except Exception as e:
                print(f"[STARTUP] Error terminating process {p.pid}: {e}")
    print("[STARTUP] Services terminated cleanly. Bye!\n")
    sys.exit(0)

def start_backend():
    print("[STARTUP] Starting FastAPI Backend server...")
    cmd = [
        sys.executable,
        "-m", "uvicorn",
        "src.api:app",
        "--host", BACKEND_HOST,
        "--port", str(BACKEND_PORT)
    ]
    p = subprocess.Popen(
        cmd,
        cwd=BASE_DIR
    )
    processes.append(p)
    return p

def start_frontend():
    print("[STARTUP] Starting React + Vite Frontend dev server...")
    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    cmd = [npm_cmd, "run", "dev"]
    p = subprocess.Popen(
        cmd,
        cwd=FRONTEND_DIR
    )
    processes.append(p)
    return p

def wait_for_backend(timeout=60):
    print("[STARTUP] Waiting for model loading & backend initialization...")
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            req = urllib.request.Request(BACKEND_HEALTH_URL)
            with urllib.request.urlopen(req, timeout=2) as resp:
                if resp.status == 200:
                    print("[STARTUP] Backend is healthy and ready!")
                    return True
        except (urllib.error.URLError, TimeoutError, ConnectionRefusedError):
            pass
        time.sleep(1.5)
    print("[STARTUP] Warning: Backend health check timed out. Proceeding anyway...")
    return False

def main():
    print_banner()

    # Trap Ctrl+C / SIGINT
    signal.signal(signal.SIGINT, cleanup)
    if hasattr(signal, 'SIGTERM'):
        signal.signal(signal.SIGTERM, cleanup)

    # Check node modules
    if not (FRONTEND_DIR / "node_modules").exists():
        print("[STARTUP] Installing frontend node dependencies...")
        npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
        subprocess.run([npm_cmd, "install"], cwd=FRONTEND_DIR, check=True)

    backend_proc = start_backend()
    frontend_proc = start_frontend()

    # Wait for backend readiness
    wait_for_backend()

    print("\n" + "=" * 70)
    print("  [SUCCESS] APPLICATION RUNNING SUCCESSFULLY!")
    print(f"  * Web App URL:    {FRONTEND_URL}")
    print(f"  * API Server:     http://{BACKEND_HOST}:{BACKEND_PORT}")
    print(f"  * Swagger Docs:   http://{BACKEND_HOST}:{BACKEND_PORT}/docs")
    print("  * Press Ctrl+C to terminate both servers")
    print("=" * 70 + "\n")

    # Open browser
    try:
        time.sleep(1)
        webbrowser.open(FRONTEND_URL)
    except Exception:
        pass

    # Monitor child processes
    while True:
        time.sleep(1)
        if backend_proc.poll() is not None:
            print("[STARTUP] Error: Backend process exited unexpectedly.")
            cleanup()
            break
        if frontend_proc.poll() is not None:
            print("[STARTUP] Error: Frontend process exited unexpectedly.")
            cleanup()
            break

if __name__ == "__main__":
    main()
