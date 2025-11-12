#!/usr/bin/env python3
"""
Project Structure Verification Script

This script verifies that the project structure is correct and all files are in place.
"""

import os
import sys
from pathlib import Path

def check_project_structure():
    """Check if the project structure is correct."""
    print("🔍 Verifying Project Structure")
    print("=" * 50)
    
    # Expected files and directories
    expected_structure = {
        "src/": [
            "__init__.py",
            "main.py",
            "config.py",
            "data_generation.py",
            "clustering.py",
            "forecasting.py",
            "anomaly_detection.py",
            "visualization.py"
        ],
        "tests/": [
            "test_time_series_analysis.py"
        ],
        "config/": [
            "config.yaml"
        ],
        "notebooks/": [
            "quick_start.ipynb"
        ],
        ".": [
            "requirements.txt",
            "README.md",
            "app.py",
            "cli.py",
            "demo.py",
            ".gitignore"
        ]
    }
    
    all_good = True
    
    for directory, files in expected_structure.items():
        print(f"\n📁 Checking {directory}:")
        
        for file in files:
            file_path = Path(directory) / file
            if file_path.exists():
                print(f"   ✅ {file}")
            else:
                print(f"   ❌ {file} - MISSING")
                all_good = False
    
    return all_good

def check_file_contents():
    """Check if key files have content."""
    print("\n📄 Checking File Contents")
    print("=" * 50)
    
    key_files = [
        "requirements.txt",
        "README.md",
        "src/__init__.py",
        "config/config.yaml"
    ]
    
    all_good = True
    
    for file_path in key_files:
        path = Path(file_path)
        if path.exists():
            size = path.stat().st_size
            if size > 0:
                print(f"   ✅ {file_path} ({size} bytes)")
            else:
                print(f"   ❌ {file_path} - EMPTY")
                all_good = False
        else:
            print(f"   ❌ {file_path} - MISSING")
            all_good = False
    
    return all_good

def check_python_syntax():
    """Check Python syntax of key files."""
    print("\n🐍 Checking Python Syntax")
    print("=" * 50)
    
    python_files = [
        "src/__init__.py",
        "src/main.py",
        "src/config.py",
        "src/data_generation.py",
        "src/clustering.py",
        "src/forecasting.py",
        "src/anomaly_detection.py",
        "src/visualization.py",
        "app.py",
        "cli.py",
        "demo.py"
    ]
    
    all_good = True
    
    for file_path in python_files:
        path = Path(file_path)
        if path.exists():
            try:
                with open(path, 'r') as f:
                    compile(f.read(), str(path), 'exec')
                print(f"   ✅ {file_path}")
            except SyntaxError as e:
                print(f"   ❌ {file_path} - Syntax Error: {e}")
                all_good = False
            except Exception as e:
                print(f"   ❌ {file_path} - Error: {e}")
                all_good = False
        else:
            print(f"   ❌ {file_path} - MISSING")
            all_good = False
    
    return all_good

def main():
    """Main verification function."""
    print("🚀 Time Series Analysis Project Verification")
    print("=" * 60)
    
    # Check project structure
    structure_ok = check_project_structure()
    
    # Check file contents
    contents_ok = check_file_contents()
    
    # Check Python syntax
    syntax_ok = check_python_syntax()
    
    # Summary
    print("\n📋 Verification Summary")
    print("=" * 50)
    
    if structure_ok and contents_ok and syntax_ok:
        print("✅ All checks passed! Project structure is correct.")
        print("\n🎯 Next Steps:")
        print("   1. Install dependencies: pip install -r requirements.txt")
        print("   2. Run demo: python demo.py")
        print("   3. Launch web app: streamlit run app.py")
        print("   4. Try CLI: python cli.py --help")
        return True
    else:
        print("❌ Some checks failed. Please review the issues above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
