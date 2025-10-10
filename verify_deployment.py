#!/usr/bin/env python3
"""
Quick verification script to ensure the deployment is working correctly.
Run this after cloning the repository to verify everything is set up properly.
"""

import sys
import os
import importlib.util

def check_file_exists(filepath, description):
    """Check if a file exists."""
    if os.path.exists(filepath):
        print(f"✅ {description}: {filepath}")
        return True
    else:
        print(f"❌ {description}: {filepath} - NOT FOUND")
        return False

def check_import(module_name, description):
    """Check if a module can be imported."""
    try:
        __import__(module_name)
        print(f"✅ {description}: {module_name}")
        return True
    except ImportError as e:
        print(f"❌ {description}: {module_name} - {e}")
        return False

def main():
    """Run deployment verification."""
    print("🚦 Traffic Signal Control System - Deployment Verification")
    print("=" * 60)
    
    all_good = True
    
    # Check core files
    print("\n📁 Checking Core Files:")
    files_to_check = [
        ("README.md", "Project documentation"),
        ("requirements.txt", "Python dependencies"),
        ("traffic_env.py", "Traffic environment"),
        ("app.py", "Flask application"),
        ("train_agent.py", "Training script"),
        ("run_demo.py", "Demo script"),
        ("test_system.py", "Test suite"),
        ("Dockerfile", "Docker configuration"),
        ("docker-compose.yml", "Docker Compose"),
    ]
    
    for filepath, description in files_to_check:
        if not check_file_exists(filepath, description):
            all_good = False
    
    # Check directories
    print("\n📂 Checking Directories:")
    dirs_to_check = [
        ("agents/", "RL agents directory"),
        ("simulation/", "Simulation components"),
        ("templates/", "HTML templates"),
        ("static/", "Static assets"),
    ]
    
    for dirpath, description in dirs_to_check:
        if not check_file_exists(dirpath, description):
            all_good = False
    
    # Check Python imports (basic ones)
    print("\n🐍 Checking Basic Python Imports:")
    basic_imports = [
        ("numpy", "NumPy"),
        ("json", "JSON"),
        ("os", "OS utilities"),
        ("sys", "System utilities"),
    ]
    
    for module, description in basic_imports:
        if not check_import(module, description):
            all_good = False
    
    # Check if we can import our modules
    print("\n🎯 Checking Project Modules:")
    try:
        import traffic_env
        print("✅ Traffic Environment: traffic_env")
    except Exception as e:
        print(f"❌ Traffic Environment: {e}")
        all_good = False
    
    # Check requirements file content
    print("\n📋 Checking Requirements:")
    try:
        with open('requirements.txt', 'r') as f:
            requirements = f.read()
            required_packages = ['tensorflow', 'gym', 'flask', 'numpy', 'matplotlib']
            for package in required_packages:
                if package in requirements.lower():
                    print(f"✅ Required package: {package}")
                else:
                    print(f"❌ Missing package: {package}")
                    all_good = False
    except Exception as e:
        print(f"❌ Error reading requirements.txt: {e}")
        all_good = False
    
    # Final result
    print("\n" + "=" * 60)
    if all_good:
        print("🎉 DEPLOYMENT VERIFICATION SUCCESSFUL!")
        print("\n🚀 Next Steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Run demo: python run_demo.py")
        print("3. Access dashboard: http://localhost:5000")
        print("\n📚 Documentation:")
        print("- README.md - Project overview and setup")
        print("- DEPLOYMENT.md - Detailed deployment guide")
        print("- CONTRIBUTING.md - Development guidelines")
        return True
    else:
        print("❌ DEPLOYMENT VERIFICATION FAILED!")
        print("\n🔧 Please check the missing files/components above.")
        print("Make sure you've cloned the complete repository.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)