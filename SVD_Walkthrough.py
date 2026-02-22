# SVD Image Compression - Python Translation from MATLAB
# Following along with Jane's walkthrough

# ============================================
# PART 1: Python Basics & NumPy Setup
# ============================================

# Import libraries (like MATLAB's toolboxes)
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image  # For loading images

print("Libraries imported successfully!")
print(f"NumPy version: {np.__version__}")

# ============================================
# PART 2: Load an Image
# ============================================

# In MATLAB: img = imread('photo.jpg')
# In Python:

# You can use any image - download one or use a sample
# For now, let's create a simple test image

# Create a simple grayscale gradient (for testing)
test_image = np.outer(np.linspace(0, 255, 100), np.ones(100))
print(f"Test image shape: {test_image.shape}")
print(f"Test image type: {type(test_image)}")

# Display it
plt.figure(figsize=(6, 6))
plt.imshow(test_image, cmap='gray')
plt.title('Test Image')
plt.colorbar()
plt.show()

# ============================================
# PART 3: Apply SVD
# ============================================

# In MATLAB: [U, S, V] = svd(img)
# In Python:
U, S, Vt = np.linalg.svd(test_image, full_matrices=False)

print(f"\nSVD Results:")
print(f"U shape: {U.shape}")
print(f"S shape: {S.shape}")  # Note: S is 1D array, not diagonal matrix
print(f"Vt shape: {Vt.shape}")  # Note: Vt = V transpose

# NumPy returns S as 1D array of singular values (descending order)
print(f"First 10 singular values: {S[:10]}")

# ============================================
# PART 4: Reconstruct with Different Ranks
# ============================================

# Function to reconstruct image using k singular values
def reconstruct_image(U, S, Vt, k):
    """
    Reconstruct image using top k singular values
    
    In MATLAB you might do:
    img_k = U(:, 1:k) * S(1:k, 1:k) * V(:, 1:k)'
    """
    # Take first k columns of U
    U_k = U[:, :k]
    
    # Take first k singular values
    S_k = np.diag(S[:k])  # Convert to diagonal matrix
    
    # Take first k rows of Vt (which is V')
    Vt_k = Vt[:k, :]
    
    # Reconstruct
    img_reconstructed = U_k @ S_k @ Vt_k
    
    return img_reconstructed

# Test with different rank values
ranks = [1, 5, 10, 20, 50]

plt.figure(figsize=(15, 3))
for i, k in enumerate(ranks):
    reconstructed = reconstruct_image(U, S, Vt, k)
    
    plt.subplot(1, len(ranks), i+1)
    plt.imshow(reconstructed, cmap='gray')
    plt.title(f'Rank {k}')
    plt.axis('off')
plt.tight_layout()
plt.show()

# ============================================
# PART 5: Calculate Compression & Error
# ============================================

def compression_ratio(original_shape, k):
    """
    Calculate compression ratio
    Original: m × n matrix
    Compressed: U_k (m×k) + S_k (k) + Vt_k (k×n)
    """
    m, n = original_shape
    original_size = m * n
    compressed_size = m*k + k + k*n  # U_k + S + Vt_k
    ratio = original_size / compressed_size
    return ratio

def reconstruction_error(original, reconstructed):
    """Calculate relative error"""
    return np.linalg.norm(original - reconstructed) / np.linalg.norm(original)

# Calculate for different ranks
print("\n" + "="*50)
print("Compression Analysis")
print("="*50)
for k in [1, 5, 10, 20, 50]:
    reconstructed = reconstruct_image(U, S, Vt, k)
    ratio = compression_ratio(test_image.shape, k)
    error = reconstruction_error(test_image, reconstructed)
    
    print(f"Rank {k:2d}: {ratio:.2f}× compression, {error*100:.2f}% error")

# ============================================
# YOUR TURN: Try with a Real Image
# ============================================

# 1. Download an image and save it in this folder
# 2. Load it with PIL:
#    img = Image.open('your_image.jpg').convert('L')  # L = grayscale
#    img_array = np.array(img)
# 3. Apply SVD to img_array
# 4. Test different rank values

# When you're ready, uncomment and modify:
# img = Image.open('photo.jpg').convert('L')
# img_array = np.array(img)
# U, S, Vt = np.linalg.svd(img_array, full_matrices=False)
# ... rest of analysis

print("\n✅ Walkthrough complete! Ready to try with your own image.")
