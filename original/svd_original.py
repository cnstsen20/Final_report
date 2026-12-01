
# Based on the NumPy official tutorial:
# https://numpy.org/numpy-tutorials/tutorial-svd/

from scipy.datasets import face
import matplotlib.pyplot as plt
import numpy as np

# 1. Load image
img = face()

fig, ax = plt.subplots()
ax.imshow(img)

# 2. Normalize image
img_array = img / 255

# 3. Convert to grayscale
img_gray = img_array @ [0.2126, 0.7152, 0.0722]

fig, ax = plt.subplots()
ax.imshow(img_gray, cmap="gray")

# 4. Singular value decomposition
U, s, Vt = np.linalg.svd(img_gray)

Sigma = np.zeros((U.shape[1], Vt.shape[0]))
np.fill_diagonal(Sigma, s)

print(np.linalg.norm(img_gray - U @ Sigma @ Vt))
print(np.allclose(img_gray, U @ Sigma @ Vt))

# 5. Plot singular values
fig, ax = plt.subplots()
ax.plot(s)

# 6. Approximate grayscale image
k = 10

approx = U @ Sigma[:, :k] @ Vt[:k, :]

fig, ax = plt.subplots()
ax.imshow(approx, cmap="gray")

# 7. Apply SVD to color image
img_array_transposed = np.transpose(img_array, (2, 0, 1))

U, s, Vt = np.linalg.svd(img_array_transposed)

Sigma = np.zeros((3, 768, 1024))
for j in range(3):
    np.fill_diagonal(Sigma[j, :, :], s[j, :])

# 8. Full reconstruction
reconstructed = U @ Sigma @ Vt
reconstructed = np.clip(reconstructed, 0, 1)

fig, ax = plt.subplots()
ax.imshow(np.transpose(reconstructed, (1, 2, 0)))

# 9. Approximate color image
approx_img = U @ Sigma[..., :k] @ Vt[..., :k, :]

fig, ax = plt.subplots()
ax.imshow(np.transpose(np.clip(approx_img, 0, 1), (1, 2, 0)))

plt.show()
