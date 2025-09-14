import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance
import os
from tkinter import Tk, filedialog
import time
import traceback

# Function: Show Histogram
def show_histogram(img, title="Histogram"):
    if isinstance(img, Image.Image):
        img = np.array(img)
    plt.figure(figsize=(6, 4))
    if img.ndim == 2:  # Grayscale
        plt.hist(img.ravel(), bins=256, color='gray')
    else:  # Color
        colors = ('b', 'g', 'r')
        for i, col in enumerate(colors):
            plt.hist(img[:, :, i].ravel(), bins=256, color=col, alpha=0.5)
    plt.title(title)
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Frequency")
    plt.show()

# Function: Adjust Brightness
def adjust_brightness(img, factor):
    enhancer = ImageEnhance.Brightness(img)
    return enhancer.enhance(factor)

# Function: Adjust Contrast
def adjust_contrast(img, factor):
    enhancer = ImageEnhance.Contrast(img)
    return enhancer.enhance(factor)

# Function: Histogram Equalization
def histogram_equalization(img):
    img_cv = np.array(img.convert("L"))
    eq_img = cv2.equalizeHist(img_cv)
    return Image.fromarray(eq_img)

# Function: Gamma Correction
def gamma_correction(img, gamma=1.0):
    invGamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** invGamma * 255 for i in np.arange(256)]).astype("uint8")
    img_cv = np.array(img)
    corrected = cv2.LUT(img_cv, table)
    return Image.fromarray(corrected)

# Function: Save Image (robust)
def save_output(img, name=None):
    try:
        # convert numpy array to PIL Image if needed
        if isinstance(img, np.ndarray):
            save_img = Image.fromarray(img)
        else:
            save_img = img

        # convert to RGB for JPEG compatibility
        if save_img.mode not in ("RGB", "L"):
            save_img = save_img.convert("RGB")

        # prepare output folder
        output_folder = os.path.abspath("brain_output")
        os.makedirs(output_folder, exist_ok=True)

        # default timestamped filename if none provided
        if not name:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            name = f"enhanced_{timestamp}.jpg"

        output_path = os.path.join(output_folder, name)

        # save as JPEG with quality setting
        save_img.save(output_path, format="JPEG", quality=95)
        print("Image saved at:", output_path)
        return output_path

    except Exception as e:
        print("Error saving image:", e)
        traceback.print_exc()
        print("Current working directory:", os.getcwd())
        return None

# CLI Menu
def main():
    print("=== Brain Tumor Image Enhancer (CLI Version with File Chooser) ===")

    # Open file dialog
    Tk().withdraw()  # hide the root window
    file_path = filedialog.askopenfilename(title="Select an Image", filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
    if not file_path:
        print("No file selected. Exiting...")
        return

    # load image
    try:
        original = Image.open(file_path)
    except Exception as e:
        print("Failed to open image:", e)
        traceback.print_exc()
        return

    processed = original.copy()

    while True:
        print("\nChoose Enhancement Technique:")
        print("1. Adjust Brightness")
        print("2. Adjust Contrast")
        print("3. Histogram Equalization")
        print("4. Gamma Correction")
        print("5. Show Histogram")
        print("6. Save & Exit")

        choice = input("Enter choice (1-6): ").strip()

        if choice == "1":
            try:
                factor = float(input("Enter brightness factor (0.5 = dark, 2.0 = bright): ").strip())
            except:
                print("Invalid number, using factor=1.0")
                factor = 1.0
            processed = adjust_brightness(original, factor)
            processed.show(title="Brightness Adjusted")

        elif choice == "2":
            try:
                factor = float(input("Enter contrast factor (0.5 = low, 2.0 = high): ").strip())
            except:
                print("Invalid number, using factor=1.0")
                factor = 1.0
            processed = adjust_contrast(original, factor)
            processed.show(title="Contrast Adjusted")

        elif choice == "3":
            processed = histogram_equalization(original)
            processed.show(title="Histogram Equalized")

        elif choice == "4":
            try:
                gamma = float(input("Enter gamma value (0.1 - 3.0): ").strip())
            except:
                print("Invalid number, using gamma=1.0")
                gamma = 1.0
            processed = gamma_correction(original, gamma)
            processed.show(title="Gamma Corrected")

        elif choice == "5":
            show_histogram(processed, "Current Image Histogram")

        elif choice == "6":
            # save with default timestamped name
            saved_path = save_output(processed, None)
            if saved_path:
                print("Saved successfully, exiting.")
            else:
                print("Save failed, exiting.")
            break

        else:
            print("Invalid choice, try again!")

# Run Program
if __name__ == "__main__":
    main()
