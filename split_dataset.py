import os
import random
import shutil
from pathlib import Path

def split_dataset(dataset_dir):
    # Create train and test directories if they don't exist
    train_dir = os.path.join(dataset_dir, 'train')
    test_dir = os.path.join(dataset_dir, 'test')
    
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    
    # Get list of celebrities
    celebrities = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
    
    for celebrity in celebrities:
        # Skip if it's the train or test directory
        if celebrity in ['train', 'test']:
            continue
            
        # Create celebrity subdirectories in train and test
        train_celeb_dir = os.path.join(train_dir, celebrity)
        test_celeb_dir = os.path.join(test_dir, celebrity)
        
        os.makedirs(train_celeb_dir, exist_ok=True)
        os.makedirs(test_celeb_dir, exist_ok=True)
        
        # Get all images for this celebrity
        images = [f for f in os.listdir(os.path.join(dataset_dir, celebrity)) 
                 if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]
        
        # Shuffle images randomly
        random.shuffle(images)
        
        # Split into train (30) and test (10)
        train_images = images[:30]
        test_images = images[30:40]
        
        # Copy training images
        for img in train_images:
            src = os.path.join(dataset_dir, celebrity, img)
            dst = os.path.join(train_celeb_dir, img)
            shutil.copy2(src, dst)
        
        # Copy testing images
        for img in test_images:
            src = os.path.join(dataset_dir, celebrity, img)
            dst = os.path.join(test_celeb_dir, img)
            shutil.copy2(src, dst)

if __name__ == "__main__":
    dataset_dir = r"c:\Users\Eizo\Desktop\Celebrity Faces\dataset"
    split_dataset(dataset_dir)
    print("Dataset split complete!")