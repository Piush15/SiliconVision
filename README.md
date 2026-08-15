\# SiliconVision



\### Restoring Vision for the Future of Semiconductors



AI-based semiconductor inspection image restoration using a lightweight PyTorch U-Net.



\## Overview



SiliconVision is an AI-powered prototype designed to restore degraded semiconductor inspection images affected by noise and reduced spatial resolution.



The system focuses on restoring visual quality while preserving important inspection structures and providing quantitative evaluation of restoration quality.



\## Problem



Semiconductor inspection images can become degraded due to noise and reduced spatial resolution. This can make microscopic structures harder to inspect and potentially affect downstream analysis.



SiliconVision addresses this problem through an end-to-end image restoration pipeline that combines deep learning, quantitative image-quality evaluation, and an interactive web interface.



\## Solution



SiliconVision uses a lightweight U-Net restoration model trained with synthetically degraded inspection images.



The pipeline is:



\*\*Degraded Image → U-Net Restoration → Restored Image → Quality Evaluation\*\*



The application provides two operating modes:



\### Restoration Mode



Upload a degraded inspection image and generate its restored version.



The interface provides:



\* Restored image visualization

\* Before/after comparison

\* Downloadable restored image

\* Model inference time



Reference-based metrics are not displayed in Restoration Mode because a clean ground-truth image is not available.



\### Evaluation Mode



Upload both:



1\. A degraded image

2\. Its clean reference image



The system performs restoration and calculates:



\* PSNR

\* SSIM

\* LPIPS

\* Metric changes

\* Inference time



\## Model



\* Architecture: PyTorch U-Net

\* Input resolution: 256 × 256

\* Input channels: RGB

\* Output: Restored RGB image

\* Hardware acceleration: CUDA

\* GPU used during development: NVIDIA GeForce RTX 4050 Laptop GPU



The project uses a practical lightweight restoration architecture rather than claiming a novel neural-network architecture.



\## Training



The training pipeline uses synthetically degraded images generated from clean inspection images.



Training configuration:



\* Training images: 3,172

\* Validation images: 907

\* Training epochs: 10

\* Best validation PSNR: 23.4878 dB



Model checkpoints:



```text

models/

├── siliconvision\_best.pth

├── siliconvision\_latest.pth

└── siliconvision\_unet.pth

```



\## Evaluation Results



Full evaluation over 907 validation images:



| Metric               |          Result |

| -------------------- | --------------: |

| Average PSNR         |      24.5331 dB |

| Average SSIM         |        0.642114 |

| Average LPIPS        |        0.408381 |

| Model inference time |        \~5.40 ms |

| Approx. throughput   | \~185 images/sec |



Before-versus-after evaluation:



| Metric |   Degraded |   Restored |     Change |

| ------ | ---------: | ---------: | ---------: |

| PSNR   | 24.3921 dB | 24.5331 dB | +0.1410 dB |

| SSIM   |   0.622497 |   0.642114 |  +0.019617 |

| LPIPS  |   0.404554 |   0.408381 |  +0.003827 |



For LPIPS, lower values indicate greater perceptual similarity.



The \~5.4 ms figure represents model inference benchmarking. End-to-end web/API execution can be higher because it also includes request handling and image processing.



\## Technology Stack



\### Machine Learning



\* Python

\* PyTorch

\* U-Net

\* NumPy

\* OpenCV

\* LPIPS



\### Backend



\* FastAPI

\* Uvicorn



\### Frontend



\* HTML

\* CSS

\* JavaScript



\### Hardware



\* NVIDIA GeForce RTX 4050 Laptop GPU

\* CUDA



\## Project Structure



```text

SiliconVision/

│

├── backend/

│   ├── api.py

│   └── utils/

│

├── frontend/

│   ├── index.html

│   ├── style.css

│   └── script.js

│

├── models/

│   ├── siliconvision\_best.pth

│   ├── siliconvision\_latest.pth

│   └── siliconvision\_unet.pth

│

├── data/

│   └── Local dataset (not included in repository)

│

├── requirements.txt

├── README.md

└── .gitignore

```



The local semiconductor image dataset is intentionally excluded from this public repository because of its size.



\## Running the Project



\### 1. Create and activate the virtual environment



```bash

python -m venv .venv

.venv\\Scripts\\activate

```



\### 2. Install dependencies



```bash

pip install -r requirements.txt

```



\### 3. Start the backend



```bash

python -m uvicorn backend.api:app --reload

```



The FastAPI backend will be available locally.



\### 4. Start the frontend



Open another terminal in the project directory:



```bash

python -m http.server 5500 --directory frontend

```



Then open:



```text

http://127.0.0.1:5500

```



\## API



The main restoration endpoint is:



```text

POST /restore

```



It accepts an image and returns the restored image together with available restoration and inference information.



The API can also be tested through the FastAPI Swagger interface.



\## Practical Impact



SiliconVision demonstrates how AI-based image restoration can be integrated into a practical semiconductor inspection workflow.



Potential benefits include:



\* Improving visibility of degraded inspection imagery

\* Supporting inspection and analysis workflows

\* Providing quantitative restoration evaluation

\* Enabling GPU-accelerated inference

\* Providing an accessible browser-based prototype



The current prototype is intended as a demonstration of the restoration pipeline and its practical integration rather than a claim of production deployment.



\## Team



\*\*SiliconVision\*\*



\* Piush Dhar

\* Abhishek Madhav



KLA Hackathon Project



\### Tagline



\*\*Restoring Vision for the Future of Semiconductors\*\*



