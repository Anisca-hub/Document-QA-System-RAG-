#!/usr/bin/env python3
"""
Setup script for the Intelligent Document Q&A System
Helps users get started quickly with environment setup and verification.
"""

import subprocess
import sys
import os
from pathlib import Path


def print_header(text):
    """Print formatted header."""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70 + "\n")


def check_python_version():
    """Check if Python version is 3.8+."""
    print_header("Checking Python Version")
    
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 8:
        print("✓ Python version is compatible")
        return True
    else:
        print("✗ Python 3.8 or higher is required")
        return False


def check_docker():
    """Check if Docker is installed and running."""
    print_header("Checking Docker")
    
    try:
        result = subprocess.run(
            ["docker", "--version"],
            capture_output=True,
            text=True,
            check=True
        )
        print(f"✓ Docker installed: {result.stdout.strip()}")
        
        # Check if Docker daemon is running
        result = subprocess.run(
            ["docker", "ps"],
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("✓ Docker daemon is running")
            return True
        else:
            print("✗ Docker daemon is not running")
            print("  Please start Docker Desktop or Docker service")
            return False
            
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("✗ Docker is not installed")
        print("  Please install Docker: https://docs.docker.com/get-docker/")
        return False


def create_virtual_environment():
    """Create Python virtual environment."""
    print_header("Setting Up Virtual Environment")
    
    venv_path = Path("venv")
    
    if venv_path.exists():
        print("✓ Virtual environment already exists")
        return True
    
    try:
        print("Creating virtual environment...")
        subprocess.run([sys.executable, "-m", "venv", "venv"], check=True)
        print("✓ Virtual environment created successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to create virtual environment: {e}")
        return False


def install_dependencies():
    """Install required Python packages."""
    print_header("Installing Dependencies")
    
    # Determine pip path based on OS
    if sys.platform == "win32":
        pip_path = Path("venv") / "Scripts" / "pip"
    else:
        pip_path = Path("venv") / "bin" / "pip"
    
    if not pip_path.exists():
        print("✗ Virtual environment not found. Please activate it first.")
        return False
    
    try:
        print("Installing packages from requirements.txt...")
        subprocess.run(
            [str(pip_path), "install", "-r", "requirements.txt"],
            check=True
        )
        print("✓ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to install dependencies: {e}")
        return False


def check_endee_server():
    """Check if Endee server is running."""
    print_header("Checking Endee Server")
    
    try:
        import requests
        response = requests.get("http://localhost:8080/api/v1/health", timeout=2)
        
        if response.status_code == 200:
            print("✓ Endee server is running")
            return True
        else:
            print("✗ Endee server returned unexpected status")
            return False
            
    except Exception:
        print("✗ Endee server is not running")
        print("\nTo start Endee server, run:")
        print("  docker run -d -p 8080:8080 -v endee-data:/data --name endee-server endeeio/endee-server:latest")
        return False


def create_env_file():
    """Create .env file from example."""
    print_header("Creating Configuration File")
    
    env_path = Path(".env")
    example_path = Path(".env.example")
    
    if env_path.exists():
        print("✓ .env file already exists")
        return True
    
    if example_path.exists():
        try:
            import shutil
            shutil.copy(example_path, env_path)
            print("✓ Created .env file from .env.example")
            return True
        except Exception as e:
            print(f"✗ Failed to create .env file: {e}")
            return False
    else:
        print("✗ .env.example file not found")
        return False


def print_next_steps():
    """Print instructions for next steps."""
    print_header("Setup Complete! 🎉")
    
    print("Next steps to use the system:\n")
    
    print("1. Activate the virtual environment:")
    if sys.platform == "win32":
        print("   venv\\Scripts\\activate")
    else:
        print("   source venv/bin/activate")
    
    print("\n2. Make sure Endee is running:")
    print("   docker ps | grep endee-server")
    print("   (If not running, see ENDEE_SETUP.md)")
    
    print("\n3. Initialize the system:")
    print("   python cli.py init")
    
    print("\n4. Ingest sample documents:")
    print("   python cli.py ingest --directory ./data/documents")
    
    print("\n5. Start querying:")
    print("   python cli.py interactive")
    print("   OR")
    print("   streamlit run app.py")
    
    print("\n6. Run the demo:")
    print("   python demo.py")
    
    print("\nFor detailed instructions, see:")
    print("  • README.md - Complete documentation")
    print("  • QUICKSTART.md - Quick start guide")
    print("  • ENDEE_SETUP.md - Endee setup details")
    print()


def main():
    """Run setup checks and installation."""
    print("\n" + "=" * 70)
    print("  Intelligent Document Q&A System - Setup Wizard")
    print("=" * 70)
    
    checks = []
    
    # Run checks
    checks.append(("Python Version", check_python_version()))
    checks.append(("Docker", check_docker()))
    checks.append(("Virtual Environment", create_virtual_environment()))
    checks.append(("Dependencies", install_dependencies()))
    checks.append(("Configuration", create_env_file()))
    checks.append(("Endee Server", check_endee_server()))
    
    # Summary
    print_header("Setup Summary")
    
    for check_name, result in checks:
        status = "✓" if result else "✗"
        print(f"{status} {check_name}")
    
    all_passed = all(result for _, result in checks)
    
    if all_passed:
        print("\n✓ All checks passed!")
        print_next_steps()
    else:
        print("\n✗ Some checks failed. Please resolve the issues above.")
        print("\nFor help:")
        print("  • Check README.md")
        print("  • Check ENDEE_SETUP.md for Endee setup")
        print("  • Ensure Docker is installed and running")


if __name__ == "__main__":
    main()
