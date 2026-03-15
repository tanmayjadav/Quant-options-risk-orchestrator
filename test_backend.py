"""
Test script to diagnose matplotlib backend issues
"""

import sys
import os

# Test 1: Check backend before any imports
print("="*60)
print("MATPLOTLIB BACKEND DIAGNOSTIC")
print("="*60)

print("\n1. Checking matplotlib backend...")
import matplotlib
print(f"   Backend: {matplotlib.get_backend()}")

# Try to switch
print("\n2. Attempting to switch to interactive backend...")
backends_to_try = ['TkAgg', 'Qt5Agg', 'Qt4Agg']
for backend_name in backends_to_try:
    try:
        matplotlib.use(backend_name, force=True)
        print(f"   ✓ Successfully set to {backend_name}")
        break
    except Exception as e:
        print(f"   ✗ Failed to set {backend_name}: {e}")

print(f"\n   Current backend: {matplotlib.get_backend()}")

# Test if we can create and show a figure
print("\n3. Testing figure creation and display...")
try:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([1, 2, 3, 4], [1, 4, 2, 3])
    ax.set_title('Test Plot')
    print("   ✓ Figure created successfully")
    
    print("\n4. Attempting to show figure...")
    print("   (A window should appear - close it to continue)")
    plt.show(block=True)
    print("   ✓ Window closed successfully")
    
except Exception as e:
    print(f"   ✗ Error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*60)
print("DIAGNOSTIC COMPLETE")
print("="*60)
print("\nIf the window appeared, your backend is working correctly.")
print("If not, try:")
print("  - Windows: set MPLBACKEND=TkAgg")
print("  - Linux/Mac: export MPLBACKEND=TkAgg")
print("  - Install tkinter: pip install tk")
