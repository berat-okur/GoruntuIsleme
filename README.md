# 🖼️ Görüntü İşleme (Image Processing)

Weekly assignments from my university **Image Processing** course at Nişantaşı University.
Most exercises are written in **C++ with OpenCV**. Some include **CUDA** versions to compare CPU and GPU performance, and several classic algorithms are implemented from scratch.

![C++](https://img.shields.io/badge/C++17-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Java](https://img.shields.io/badge/Java-ED8B00?style=flat-square&logo=openjdk&logoColor=white)
![CMake](https://img.shields.io/badge/CMake-064F8C?style=flat-square&logo=cmake&logoColor=white)

![Stereo matching results](Hafta10/sonuclar/g1_panel.png)
*Week 10: disparity maps from OpenCV StereoBM / StereoSGBM on the Middlebury Tsukuba dataset.*

## 📂 Contents

| Week | Folder | Topics | Language |
|---|---|---|---|
| 2 | `Hafta_2` | Reading images, grayscale, splitting an image into blocks, global vs. block-wise histogram equalization | Python |
| 3 | `Hafta3` | Linear contrast stretching and pixel-level operations with OpenCV | Java |
| 3 | `Hafta_3_Odevler_Cpp_Cuda` | Linear scaling, histogram equalization, 3×3 mean filter, 5×5 median filter (CPU vs. CUDA) | C++, CUDA |
| 4 | `Hafta4` | Edge detection: Prewitt, Sobel, Laplacian, LoG, Canny | C++ |
| 4 | `Hafta4_Odevler` | **Canny edge detector from scratch** (with theory notes) | C++ |
| 5 | `Hafta5`, `Hafta_5_Odev` | Custom grayscale conversion and histogram, image comparison, pseudo-color palettes, CUDA grayscale and histogram kernels (`atomicAdd`) | C++, CUDA |
| 6 | `hafta6` | Median filtering, Canny, standard and probabilistic Hough line transform, CUDA Hough | C++, CUDA |
| 7 | [`Hafta_7`](Hafta_7/README.md) | **Signals and frequency domain**: sine/noise generators, 1D Gauss/median filters, DFT from definition + own radix-2 FFT (validated against `cv::dft`), threshold frequency filter, own separable 2D DFT, Gauss/salt-pepper noise spectra, inverse-DFT restoration with ZMNCC/MSE/PSNR/MAE/SSIM, ideal and Gaussian LP/HP/BP/BR filters | C++ |
| 9 | [`hafta9`](hafta9/README.md) | **Color images**: 1000x1000 BMP to grayscale (bit-exact with `cvtColor`) and BMP file-size analysis, 8K BMP per-pixel division with 6 timed methods, HSV/HSI/YUV/Lab conversions validated against OpenCV, skin detection in RGB/YCbCr/HSV measured on the Monk Skin Tone scale | C++ |
| 9 | [`Hafta9_Odev`](Hafta9_Odev/README.md) | Motion-based ROI with skin detection on webcam video, red circular traffic sign detection | C++ |
| 10 | [`Hafta10`](Hafta10/README.md) | **Stereo matching**: StereoBM/SGBM, custom block matching, SAD/SSD/ZNCC, Semi-Global Matching, sparse stereo, accuracy evaluation | C++ |
| 11 | [`Hafta11`](Hafta11/README.md) | **Feature extraction**: local histogram mode filter, LBP, HOG, SIFT, ORB; FAST/BRIEF/ORB/SIFT/HOG/LBP/color histogram comparison under rotation, scale, lighting, blur and noise (LBP, HOG, BRIEF from scratch) | C++ |
| 12 | [`Hafta12`](Hafta12/README.md) | **Template matching**: 6 OpenCV methods, threshold + NMS fixture inspection, custom NumPy SSD/NCC (FFT + integral image), conveyor part counting with tracking, threshold analysis | Python |
| 13 | [`Hafta13`](Hafta13/README.md) | **Feature vectors**: ROI color histograms (BGR, 3D, H-S), LBP (uniform/riu2, grid), HOG (bit-exact with `cv::HOGDescriptor`), color and Hu moments, combined vector; 8 similarity measures validated against `cv::compareHist` and a proposed combined distance, sliding-window search | C++ |
| 14 | [`Hafta14`](Hafta14/README.md) | **Object classification** (Caltech-101, 5 classes): stratified 70/30 split, color + LBP + HOG feature matrix, own k-NN with last week's combined distance vs `cv::ml::KNearest`, `cv::ml::SVM` (linear/RBF, `trainAuto`) and `cv::ml::RTrees` saved/loaded from files, confusion matrices, feature ablation, error analysis | C++ |

## 🛠️ Build

**Requirements:** a C++17 compiler, OpenCV 4 and CMake 3.10+. The CUDA exercises (`.cu` files) also need the CUDA Toolkit.

Build every exercise at once with CMake:

```bash
cmake -S . -B build
cmake --build build -j
```

Each `main.cpp` becomes its own executable, named after its folder path (for example `build/Hafta10_gorev_1`).

Or build a single exercise directly:

```bash
g++ -std=c++17 -O2 Hafta4/Gorev3_Sobel/main.cpp -o sobel $(pkg-config --cflags --libs opencv4)
```

CUDA exercises:

```bash
nvcc -O2 Hafta_3_Odevler_Cpp_Cuda/Gorev5_Medyan_Filtre_5x5/main_cuda.cu -o median_cuda
```
