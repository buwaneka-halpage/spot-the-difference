"""
Data Validation Script
Verify data structure and format before running Solution V3
"""

import os
import pandas as pd
from pathlib import Path

def check_data_structure():
    """Validate data directory structure and files"""
    print("=" * 70)
    print("DATA VALIDATION CHECK")
    print("=" * 70)
    
    issues = []
    
    # Check directories
    print("\n1. Checking directories...")
    if os.path.exists("data/data"):
        print("   ✓ data/data/ exists")
    else:
        print("   ✗ data/data/ NOT FOUND")
        issues.append("Missing data/data directory")
    
    # Check CSV files
    print("\n2. Checking CSV files...")
    if os.path.exists("data/train.csv"):
        train_df = pd.read_csv("data/train.csv")
        print(f"   ✓ data/train.csv exists ({len(train_df)} records)")
        print(f"      Columns: {list(train_df.columns)}")
    else:
        print("   ✗ data/train.csv NOT FOUND")
        issues.append("Missing train.csv")
    
    if os.path.exists("data/test.csv"):
        test_df = pd.read_csv("data/test.csv")
        print(f"   ✓ data/test.csv exists ({len(test_df)} records)")
        print(f"      Columns: {list(test_df.columns)}")
    else:
        print("   ✗ data/test.csv NOT FOUND")
        issues.append("Missing test.csv")
    
    # Check image files
    print("\n3. Checking image files...")
    if os.path.exists("data/data"):
        png_files = list(Path("data/data").glob("*.png"))
        print(f"   Found {len(png_files)} PNG files")
        
        if len(png_files) > 0:
            # Check naming convention
            sample_files = [f.name for f in png_files[:5]]
            print(f"   Sample files: {sample_files}")
            
            # Verify pairs
            img_ids = set()
            for f in png_files:
                name = f.stem  # filename without extension
                if '_1' in name:
                    img_ids.add(name.replace('_1', ''))
                elif '_2' in name:
                    img_ids.add(name.replace('_2', ''))
            
            # Count complete pairs
            complete_pairs = 0
            for img_id in list(img_ids)[:10]:  # Check first 10
                file1 = Path(f"data/data/{img_id}_1.png")
                file2 = Path(f"data/data/{img_id}_2.png")
                if file1.exists() and file2.exists():
                    complete_pairs += 1
            
            print(f"   ✓ Found {complete_pairs}/10 complete pairs (sample check)")
        else:
            print("   ✗ No PNG files found")
            issues.append("No image files in data/data")
    
    # Check test IDs match available images
    if os.path.exists("data/test.csv") and os.path.exists("data/data"):
        print("\n4. Validating test.csv image IDs...")
        test_df = pd.read_csv("data/test.csv")
        missing_images = []
        
        for idx, row in test_df.head(10).iterrows():  # Check first 10
            img_id = str(row['img_id'])
            file1 = Path(f"data/data/{img_id}_1.png")
            file2 = Path(f"data/data/{img_id}_2.png")
            
            if not (file1.exists() and file2.exists()):
                missing_images.append(img_id)
        
        if len(missing_images) == 0:
            print(f"   ✓ All checked test IDs have corresponding images")
        else:
            print(f"   ✗ Missing images for IDs: {missing_images}")
            issues.append(f"Missing images for {len(missing_images)} test IDs")
    
    # Summary
    print("\n" + "=" * 70)
    if len(issues) == 0:
        print("✓ ALL CHECKS PASSED - Ready to run Solution V3!")
    else:
        print("✗ ISSUES FOUND:")
        for issue in issues:
            print(f"  - {issue}")
        print("\nPlease fix these issues before running the solution.")
    print("=" * 70)

if __name__ == "__main__":
    check_data_structure()