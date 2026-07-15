import torch
from PIL import Image
from transformers import AutoImageProcessor, UperNetForSemanticSegmentation
import cv2
import numpy as np



img = cv2.imread("input.jpg.jpg")

if img is None:
    print("Image not found!")
    exit()

# Basic enhancement
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

l, a, b = cv2.split(lab)

clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
cl = clahe.apply(l)

merged = cv2.merge((cl,a,b))

enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

kernel = np.array([
[-1,-1,-1],
[-1, 9,-1],
[-1,-1,-1]
])

sharp = cv2.filter2D(enhanced,-1,kernel)

cv2.imwrite("output.jpg", sharp)

cv2.imshow("Original", img)
cv2.imshow("Enhanced", sharp)

cv2.waitKey(0)
cv2.destroyAllWindows()
