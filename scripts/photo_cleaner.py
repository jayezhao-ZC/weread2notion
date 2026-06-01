import os
import argparse
import hashlib
import imagehash
from PIL import Image
import cv2
import numpy as np
from collections import defaultdict

def get_image_hash(image_path, hash_size=8):
    try:
        with Image.open(image_path) as img:
            img = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
            dhash = imagehash.dhash(img, hash_size)
            return str(dhash)
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

def calculate_blur_score(image_path):
    try:
        image = cv2.imread(image_path)
        if image is None:
            return float('inf')
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return laplacian.var()
    except Exception as e:
        print(f"Error calculating blur for {image_path}: {e}")
        return float('inf')

def hamming_distance(hash1, hash2):
    return bin(int(hash1, 16) ^ int(hash2, 16)).count('1')

def find_duplicates(image_paths, threshold=5):
    hashes = {}
    duplicates = defaultdict(list)
    
    for path in image_paths:
        img_hash = get_image_hash(path)
        if img_hash:
            hashes[path] = img_hash
    
    paths = list(hashes.keys())
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            dist = hamming_distance(hashes[paths[i]], hashes[paths[j]])
            if dist <= threshold:
                key = tuple(sorted([paths[i], paths[j]]))
                duplicates[key].append(dist)
    
    return duplicates

def find_blurry_images(image_paths, blur_threshold=100.0):
    blurry = []
    for path in image_paths:
        score = calculate_blur_score(path)
        if score < blur_threshold:
            blurry.append((path, score))
    return sorted(blurry, key=lambda x: x[1])

def get_image_paths(folder_path):
    valid_extensions = ('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.heic')
    paths = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(valid_extensions):
                paths.append(os.path.join(root, file))
    return paths

def delete_files(file_paths):
    for path in file_paths:
        try:
            os.remove(path)
            print(f"Deleted: {path}")
        except Exception as e:
            print(f"Failed to delete {path}: {e}")

def print_duplicate_groups(duplicates):
    if not duplicates:
        print("No duplicate or similar images found.")
        return
    
    print(f"\nFound {len(duplicates)} groups of duplicate/similar images:")
    print("-" * 60)
    
    for idx, (pair, distances) in enumerate(duplicates.items(), 1):
        print(f"\nGroup {idx}:")
        for path in pair:
            print(f"  - {path}")
        print(f"  Similarity distance: {min(distances)}")

def print_blurry_images(blurry_images):
    if not blurry_images:
        print("No blurry images found.")
        return
    
    print(f"\nFound {len(blurry_images)} blurry images:")
    print("-" * 60)
    
    for path, score in blurry_images:
        print(f"\nBlur score: {score:.2f}")
        print(f"  {path}")

def main():
    parser = argparse.ArgumentParser(description="Photo Cleaner - Find and remove duplicate, similar, and blurry photos")
    parser.add_argument("folder", help="Path to the folder containing photos")
    parser.add_argument("-d", "--duplicate-threshold", type=int, default=5, 
                        help="Hamming distance threshold for duplicate detection (default: 5)")
    parser.add_argument("-b", "--blur-threshold", type=float, default=100.0,
                        help="Blur threshold (lower = more blurry, default: 100.0)")
    parser.add_argument("-r", "--remove", action="store_true",
                        help="Automatically remove duplicates and blurry images (without prompt)")
    parser.add_argument("-s", "--show-only", action="store_true",
                        help="Only show results without deleting")
    
    args = parser.parse_args()
    
    if not os.path.isdir(args.folder):
        print(f"Error: {args.folder} is not a valid directory")
        return
    
    print(f"Scanning photos in: {args.folder}")
    image_paths = get_image_paths(args.folder)
    print(f"Found {len(image_paths)} images")
    
    print("\n=== Checking for duplicate/similar images ===")
    duplicates = find_duplicates(image_paths, args.duplicate_threshold)
    print_duplicate_groups(duplicates)
    
    print("\n=== Checking for blurry images ===")
    blurry_images = find_blurry_images(image_paths, args.blur_threshold)
    print_blurry_images(blurry_images)
    
    if args.show_only:
        return
    
    files_to_delete = []
    
    for pair, _ in duplicates.items():
        if args.remove:
            files_to_delete.append(pair[-1])
        else:
            print(f"\nDuplicate group:")
            for i, path in enumerate(pair):
                print(f"  {i+1}. {path}")
            choice = input("Enter the number of the file to keep (others will be deleted), or 's' to skip: ")
            if choice.isdigit() and 1 <= int(choice) <= len(pair):
                keep_idx = int(choice) - 1
                for i, path in enumerate(pair):
                    if i != keep_idx:
                        files_to_delete.append(path)
    
    for path, score in blurry_images:
        if args.remove:
            files_to_delete.append(path)
        else:
            confirm = input(f"Delete blurry image? (score: {score:.2f}) {path} [y/N]: ")
            if confirm.lower() == 'y':
                files_to_delete.append(path)
    
    if files_to_delete:
        print(f"\nTotal files to delete: {len(files_to_delete)}")
        if not args.remove:
            confirm = input("Confirm deletion? [y/N]: ")
            if confirm.lower() != 'y':
                print("Operation cancelled.")
                return
        
        delete_files(files_to_delete)
        print(f"\nSuccessfully deleted {len(files_to_delete)} files.")
    else:
        print("\nNo files marked for deletion.")

if __name__ == "__main__":
    main()