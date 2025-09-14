import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk, ImageEnhance
import cv2
import numpy as np
import os
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

class ImageEnhancerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Brain Tumor Image Enhancement Studio")
        self.root.geometry("1100x650")
        self.root.configure(bg="#1e1e2f")

        # Variables
        self.original_image = None
        self.processed_image = None
        self.technique = tk.StringVar(value="none")
        self.gamma_value = tk.DoubleVar(value=1.0)

        # Setup GUI
        self.setup_gui()

    # GUI Setup
    def setup_gui(self):
        # Controls Panel (Left)
        control_frame = tk.Frame(self.root, bg="#252538", padx=15, pady=15)
        control_frame.pack(side=tk.LEFT, fill=tk.Y)

        # File Operations
        tk.Label(control_frame, text="File Operations", fg="cyan", bg="#252538", font=("Arial", 12, "bold")).pack(anchor="w")
        ttk.Button(control_frame, text="Upload Image", command=self.load_image).pack(pady=5, fill="x")
        self.save_button = ttk.Button(control_frame, text="Save Output", command=self.save_output, state=tk.DISABLED)
        self.save_button.pack(pady=5, fill="x")

        # Enhancement Techniques
        tk.Label(control_frame, text="Enhancement Techniques", fg="cyan", bg="#252538", font=("Arial", 12, "bold")).pack(anchor="w", pady=(20,5))
        ttk.Radiobutton(control_frame, text="None (Show Original)", variable=self.technique, value="none", command=self.update_image).pack(anchor="w")
        ttk.Radiobutton(control_frame, text="Histogram Equalization", variable=self.technique, value="hist", command=self.update_image).pack(anchor="w")
        ttk.Radiobutton(control_frame, text="Gamma Correction", variable=self.technique, value="gamma", command=self.update_image).pack(anchor="w")
        ttk.Radiobutton(control_frame, text="Brightness/Contrast", variable=self.technique, value="bc", command=self.update_image).pack(anchor="w")

        # Parameters
        tk.Label(control_frame, text="Parameters", fg="cyan", bg="#252538", font=("Arial", 12, "bold")).pack(anchor="w", pady=(20,5))
        tk.Label(control_frame, text="Gamma (γ)", fg="white", bg="#252538").pack(anchor="w")
        gamma_slider = ttk.Scale(control_frame, from_=0.5, to=3.0, orient=tk.HORIZONTAL, variable=self.gamma_value, command=lambda e: self.update_image())
        gamma_slider.pack(fill="x", pady=5)

        # Image Display Frame
        display_frame = tk.Frame(self.root, bg="#1e1e2f")
        display_frame.pack(side=tk.LEFT, expand=True, fill=tk.BOTH, padx=10, pady=10)

        # Original and Enhanced Images
        self.orig_label = tk.Label(display_frame, text="Original Image", fg="cyan", bg="#1e1e2f", font=("Arial", 11, "bold"))
        self.orig_label.grid(row=0, column=0, pady=5)
        self.enh_label = tk.Label(display_frame, text="Enhanced Image", fg="cyan", bg="#1e1e2f", font=("Arial", 11, "bold"))
        self.enh_label.grid(row=0, column=1, pady=5)

        self.orig_canvas = tk.Label(display_frame, bg="#1e1e2f")
        self.orig_canvas.grid(row=1, column=0, padx=10, pady=5)
        self.enh_canvas = tk.Label(display_frame, bg="#1e1e2f")
        self.enh_canvas.grid(row=1, column=1, padx=10, pady=5)

        # Histogram Display
        self.fig = Figure(figsize=(6,3), dpi=100)
        self.ax_orig = self.fig.add_subplot(121)
        self.ax_enh = self.fig.add_subplot(122)
        self.canvas_hist = FigureCanvasTkAgg(self.fig, master=display_frame)
        self.canvas_hist.get_tk_widget().grid(row=2, column=0, columnspan=2, pady=10)

    # Load Image
    def load_image(self):
        file_path = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")]
        )
        if file_path:
            self.original_image = Image.open(file_path)
            self.processed_image = self.original_image.copy()
            self.save_button.config(state=tk.NORMAL)
            self.update_image()

    # Update Image According to Technique
    def update_image(self):
        if not self.original_image:
            return

        technique = self.technique.get()
        if technique == "none":
            self.processed_image = self.original_image.copy()
        elif technique == "hist":
            img_array = np.array(self.original_image.convert("L"))
            eq_img = cv2.equalizeHist(img_array)
            self.processed_image = Image.fromarray(eq_img)
        elif technique == "gamma":
            gamma = self.gamma_value.get()
            img_array = np.array(self.original_image) / 255.0
            corrected = np.power(img_array, gamma)
            corrected = np.uint8(corrected * 255)
            self.processed_image = Image.fromarray(corrected)
        elif technique == "bc":
            bright = ImageEnhance.Brightness(self.original_image).enhance(1.2)
            contrast = ImageEnhance.Contrast(bright).enhance(1.3)
            self.processed_image = contrast

        self.display_images()
        self.plot_histograms()

    # Display Images
    def display_images(self):
        if self.original_image:
            orig_tk = ImageTk.PhotoImage(self.original_image.resize((300, 300)))
            self.orig_canvas.config(image=orig_tk)
            self.orig_canvas.image = orig_tk

        if self.processed_image:
            proc_tk = ImageTk.PhotoImage(self.processed_image.resize((300, 300)))
            self.enh_canvas.config(image=proc_tk)
            self.enh_canvas.image = proc_tk

    # Plot Histograms
    def plot_histograms(self):
        if self.original_image and self.processed_image:
            self.ax_orig.clear()
            self.ax_enh.clear()
            orig_gray = np.array(self.original_image.convert("L")).flatten()
            enh_gray = np.array(self.processed_image.convert("L")).flatten()
            self.ax_orig.hist(orig_gray, bins=256, color="cyan", alpha=0.7)
            self.ax_orig.set_title("Original Histogram")
            self.ax_enh.hist(enh_gray, bins=256, color="magenta", alpha=0.7)
            self.ax_enh.set_title("Enhanced Histogram")
            self.canvas_hist.draw()

    # Save Output
    def save_output(self):
        if self.processed_image:
            output_folder = "brain_output"
            if not os.path.exists(output_folder):
                os.makedirs(output_folder)

            # Technique-based filename
            technique = self.technique.get()
            filename_map = {
                "none": "enhanced_original.jpg",
                "hist": "enhanced_histogram.jpg",
                "gamma": "enhanced_gamma.jpg",
                "bc": "enhanced_bc.jpg"
            }
            file_name = filename_map.get(technique, "enhanced_image.jpg")
            output_path = os.path.join(output_folder, file_name)

            # Ensure PIL Image before saving
            if isinstance(self.processed_image, np.ndarray):
                save_img = Image.fromarray(self.processed_image)
            else:
                save_img = self.processed_image

            save_img.save(output_path)
            print(f"Image saved successfully at {output_path}")

# Main
if __name__ == "__main__":
    root = tk.Tk()
    app = ImageEnhancerApp(root)
    root.mainloop()
