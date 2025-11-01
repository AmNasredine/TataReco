import cv2
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
import numpy as np

def extract_face(image_path, output_size=(160, 160)):
    """
    Extract a single face from an image using HAAR cascade.
    
    Args:
        image_path (str): Path to input image
        output_size (tuple): Desired output size (width, height)
        
    Returns:
        numpy.ndarray: Resized face image if found, None otherwise
    """
    # Load the HAAR cascade classifier
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    try:
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            return None
            
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=12,
            minSize=(30,30)
        )
        
        # If no face is detected, return None
        if len(faces) == 0:
            return None
            
        # Extract the first face (assuming one face per image)
        x, y, w, h = faces[0]
        face = img[y:y+h, x:x+w]
        
        # Resize to desired output size
        face = cv2.resize(face, output_size)
        
        return face
        
    except Exception as e:
        print(f"Error processing {image_path}: {str(e)}")
        return None

def load_faces(directory):
    """
    Load all faces from images in a directory.
    
    Args:
        directory (str): Path to directory containing images
        
    Returns:
        list: List of face images
    """
    faces = []
    # Get all image files in the directory
    for filename in os.listdir(directory):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
            image_path = os.path.join(directory, filename)
            face = extract_face(image_path)
            if face is not None:
                faces.append(face)
    return faces

def load_dataset(dataset_dir):
    """
    Load faces from a dataset directory with multiple subdirectories.
    Each subdirectory name represents a different person/class.
    
    Args:
        dataset_dir (str): Path to parent directory containing class subdirectories
        
    Returns:
        tuple: (X, y) where X is list of face images and y is list of corresponding labels
    """
    X = []  # Face images
    y = []  # Labels
    
    # Get list of subdirectories (classes)
    for class_dir in os.listdir(dataset_dir):
        class_path = os.path.join(dataset_dir, class_dir)
        if os.path.isdir(class_path):
            # Load faces from this class directory
            faces = load_faces(class_path)
            # Add faces and labels
            X.extend(faces)
            y.extend([class_dir] * len(faces))
    
    return X, y

def main():
    # Define dataset and output directories
    dataset_dir = "dataset"  # Directory with subfolders for each person/class
    output_dir = "extracted_faces"
    npz_file = "face_dataset.npz"  # Output .npz file
    
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Check if dataset directory exists
    if not os.path.exists(dataset_dir):
        print(f"Error: Dataset directory '{dataset_dir}' not found.")
        return
    
    # Load dataset
    print("Loading dataset...")
    X, y = load_dataset(dataset_dir)
    
    # Check if any faces were extracted
    if not X:
        print("No faces were extracted from the dataset.")
        return
    
    print(f"Extracted {len(X)} faces.")
    
    # Split the dataset into training and testing sets (75% train, 25% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=0.75, stratify=y, random_state=42
    )
    
    print(f"Training set: {len(X_train)} faces")
    print(f"Testing set: {len(X_test)} faces")
    
    # Save training faces as .jpg
    train_dir = os.path.join(output_dir, "train")
    Path(train_dir).mkdir(parents=True, exist_ok=True)
    print(f"Saving {len(X_train)} training faces to {train_dir}...")
    for i, (face, label) in enumerate(zip(X_train, y_train)):
        label_dir = os.path.join(train_dir, label)
        Path(label_dir).mkdir(parents=True, exist_ok=True)
        output_path = os.path.join(label_dir, f"face_{i}.jpg")
        cv2.imwrite(output_path, face)
    
    # Save testing faces as .jpg
    test_dir = os.path.join(output_dir, "test")
    Path(test_dir).mkdir(parents=True, exist_ok=True)
    print(f"Saving {len(X_test)} testing faces to {test_dir}...")
    for i, (face, label) in enumerate(zip(X_test, y_test)):
        label_dir = os.path.join(test_dir, label)
        Path(label_dir).mkdir(parents=True, exist_ok=True)
        output_path = os.path.join(label_dir, f"face_{i}.jpg")
        cv2.imwrite(output_path, face)
    
    # Convert lists to NumPy arrays for .npz storage
    X_train_np = np.array(X_train)
    X_test_np = np.array(X_test)
    y_train_np = np.array(y_train)
    y_test_np = np.array(y_test)
    
    # Save to compressed .npz file
    print(f"Saving training and testing sets to {npz_file}...")
    np.savez_compressed(
        npz_file,
        X_train=X_train_np,
        X_test=X_test_np,
        y_train=y_train_np,
        y_test=y_test_np
    )
    
    print(f"Successfully saved {len(X_train)} training and {len(X_test)} testing faces to {output_dir} and {npz_file}.")
    print(f"Labels found: {sorted(set(y))}")

if __name__ == "__main__":
    main()