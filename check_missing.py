import os

folder1 = '/beegfs/scratch/ric.fisicasanitaria/ric.fisicasanitaria/segmentazione/data_final/panda-dataset/cache_data/train_images/labels'  
folder2 = '/beegfs/scratch/ric.fisicasanitaria/ric.fisicasanitaria/segmentazione/data_final/panda-dataset/cache_data/train_images/images'  

# Get sets of filenames without extensions
files1 = {os.path.splitext(f)[0] for f in os.listdir(folder1) if os.path.isfile(os.path.join(folder1, f))}
files2 = {os.path.splitext(f)[0] for f in os.listdir(folder2) if os.path.isfile(os.path.join(folder2, f))}

# Find differences
missing_in_folder1 = files2 - files1
missing_in_folder2 = files1 - files2

# Display results
if missing_in_folder1:
    print("Files missing in folder1:")
    for file in missing_in_folder1:
        print(file)
else:
    print("No files are missing in folder1.")

if missing_in_folder2:
    print("Files missing in folder2:")
    for file in missing_in_folder2:
        print(file)
else:
    print("No files are missing in folder2.")
