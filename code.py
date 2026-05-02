import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import morphology
import math
import os
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# Use a file dialog to choose an image file
Tk().withdraw()  # Hides the root window
img_path = askopenfilename(title="Select an Image", filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tif")])

# Check if a file was selected
if not img_path:
    raise ValueError("No file was selected.")

# Load the image in grayscale
img = cv2.imread(img_path, 0)

# Check if the image loaded correctly
if img is None:
    raise ValueError(f"Unable to load image: {img_path}")

def histeq(img):
    histogram = [0] * 256
    for i in img:
        for j in i:
            histogram[int(j)] += 1
    cum = [histogram[0]]
    for i in range(1, len(histogram)):
        cum.append(cum[-1] + histogram[i])
    num = (cum - np.min(cum)) * 255
    den = np.max(cum) - np.min(cum)
    cum = num / den
    new_img = np.zeros(img.shape)
    for i in range(len(new_img)):
        for j in range(len(new_img[0])):
            new_img[i][j] = cum[int(img[i][j])]
    return new_img

def get_Lap_kernel(kernel, inp_shape):
    m, n = inp_shape
    lap_kernel = np.zeros((m + 2, n + 2))
    lap_kernel[0][0] = kernel[1][1]
    lap_kernel[0][1] = kernel[1][2]
    lap_kernel[1][0] = kernel[2][1]
    lap_kernel[1][1] = kernel[2][2]
    lap_kernel[m + 1][0] = kernel[1][0]
    lap_kernel[0][n + 1] = kernel[0][1]
    lap_kernel[m + 1][n + 1] = kernel[0][0]
    lap_kernel[m + 1][1] = kernel[0][2]
    lap_kernel[1][n + 1] = kernel[2][0]
    return lap_kernel

def lap(img):
    inp = img
    inp_shape = inp.shape
    inp_pad = np.zeros((inp_shape[0] + 2, inp_shape[1] + 2))
    inp_pad[1:-1, 1:-1] = inp
    inp_fft = np.fft.fft2(inp_pad)
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
    lap_kernel = get_Lap_kernel(kernel, inp_shape)
    lap_kernel_fft = np.fft.fft2(lap_kernel)
    result_fft = np.multiply(inp_fft, lap_kernel_fft)
    result = np.fft.ifft2(result_fft)
    result = inp_pad - result
    result = np.clip(result, 0, 255)
    result = result[:inp_shape[0], :inp_shape[1]]
    return np.abs(result)

def do_fft(x):
    return np.fft.fftshift(np.fft.fft2(x))

def do_ifft(x):
    return np.fft.ifft2(np.fft.ifftshift(x))

def get_Gaussian_kernel(inp_shape):
    m, n = inp_shape
    kernel = np.zeros(inp_shape)
    for i in range(m):
        for j in range(n):
            kernel[i][j] = math.sqrt((i - m // 2) ** 2 + (j - n // 2) ** 2)
            kernel[i][j] = math.exp(-kernel[i][j] ** 2 / 800)
    return kernel

def gaussian(img):
    inp = img
    inp_shape = inp.shape
    inp_fft = do_fft(inp)
    kernel_fft = get_Gaussian_kernel(inp_shape)
    result_fft = np.multiply(inp_fft, kernel_fft)
    result = do_ifft(result_fft)
    return np.abs(result)

def median_filter(img):
    img_padded = np.pad(img, (1, 1), 'constant', constant_values=(0))
    filtered_img = np.zeros_like(img)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            filtered_img[i, j] = np.median(img_padded[i:i+3, j:j+3])
    return filtered_img

def segmentation(img):
    kernel = np.ones((5, 5), np.uint8)
    img_erosion = cv2.erode(img, kernel, iterations=1)
    img_dilation = cv2.dilate(img, kernel, iterations=1)
    return img_erosion, img_dilation

def filter_extraction(img):
    ret, thresh1 = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh1

def pre_processing(img):
    img_rm_small = morphology.remove_small_objects(img > 0, min_size=5, connectivity=2)
    img_rm_small = img_rm_small.astype(np.uint8) * 255
    img_otsu = filter_extraction(img_rm_small)
    im_floodfill = img_otsu.copy()
    h, w = img_otsu.shape[:2]
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(im_floodfill, mask, (0, 0), 255)
    im_floodfill_inv = cv2.bitwise_not(im_floodfill)
    img_filled = img_otsu | im_floodfill_inv
    final_pre_processing_img = np.zeros(img.shape)
    for i in range(len(img)):
        for j in range(len(img[0])):
            if img_filled[i][j] == 0:
                final_pre_processing_img[i][j] = 0
            else:
                final_pre_processing_img[i][j] = img[i][j]
    return final_pre_processing_img, img_otsu, img_filled, final_pre_processing_img

def enhancement(img):
    img_gaussian = gaussian(img)
    img_median = median_filter(img_gaussian)
    return img_gaussian, img_median

def detection(img):
    final_pre_processing_img, img_otsu, img_filled, final_pre_processing_img_2 = pre_processing(img)
    img_gaussian, img_median = enhancement(final_pre_processing_img_2)
    img_erosion, img_dilation = segmentation(img_median)

    img_erosion[img_erosion < 200] = 0
    img_dilation[img_dilation < 200] = 0

    # Plot all images at once in a single figure
    plt.figure(figsize=(15, 15))

    # Input Image
    plt.subplot(3, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title("Input Image")
    plt.xticks([]) 
    plt.yticks([])

    # Otsu Thresholded Image
    plt.subplot(3, 3, 2)
    plt.imshow(img_otsu, cmap='gray')
    plt.title("Otsu Thresholding")
    plt.xticks([]) 
    plt.yticks([])

    # Flood Fill Image
    plt.subplot(3, 3, 3)
    plt.imshow(img_filled, cmap='gray')
    plt.title("Flood Fill Image")
    plt.xticks([]) 
    plt.yticks([])

    # Final Pre-processed Image
    plt.subplot(3, 3, 4)
    plt.imshow(final_pre_processing_img, cmap='gray')
    plt.title("Final Pre-processing")
    plt.xticks([]) 
    plt.yticks([])

    # Gaussian Filtered Image
    plt.subplot(3, 3, 5)
    plt.imshow(img_gaussian, cmap='gray')
    plt.title("Gaussian Filter")
    plt.xticks([]) 
    plt.yticks([])

    # Median Filtered Image
    plt.subplot(3, 3, 6)
    plt.imshow(img_median, cmap='gray')
    plt.title("Median Filter")
    plt.xticks([]) 
    plt.yticks([])

    # Erosion Image
    plt.subplot(3, 3, 7)
    plt.imshow(img_erosion, cmap='gray')
    plt.title("Erosion")
    plt.xticks([]) 
    plt.yticks([])

    # Dilation Image
    plt.subplot(3, 3, 8)
    plt.imshow(img_dilation, cmap='gray')
    plt.title("Dilation")
    plt.xticks([]) 
    plt.yticks([])

    # Final Output (Dilation)
    plt.subplot(3, 3, 9)
    plt.imshow(img_dilation, cmap='gray')
    plt.title("Final Output")
    plt.xticks([]) 
    plt.yticks([])

    plt.show()

# Perform detection
detection(img)
