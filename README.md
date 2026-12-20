# Chest X-Ray Classification

An academic team project comparing deep learning architectures for chest X-ray classification. It integrates a PyTorch inference service, a Java/Spring Boot REST API and a React web interface for image upload, model selection and prediction comparison.

## Highlights

- Six model architectures evaluated using five-fold cross-validation.
- InceptionV3 achieved 96.43% accuracy and 96.42% F1 in the reported academic experiments.
- Supports single-model inference and comparison across six models.
- [Read the project report](Makale_22011616_22011627.pdf) for the experimental methodology and results.

## Architecture

```mermaid
flowchart LR
  A[React / Vite :5173] --> B[Spring Boot REST API :8080]
  B --> C[Ngrok tunnel]
  C --> D[FastAPI / PyTorch on Colab :8000]
  D --> E[Trained model weights]
```

## Supported models

| Model | Checkpoint filename |
| --- | --- |
| Swin Transformer-Tiny | `best_swin_t_fold_2.pth` |
| ViT-B/16 | `best_vit_b_16_fold_3.pth` |
| ResNet-50 | `best_resnet50_fold_4.pth` |
| VGG16 | `best_vgg16_fold_2.pth` |
| CheXNet (DenseNet-121) | `best_chexnet_fold_1.pth` |
| InceptionV3 | `best_inception_v3_fold_1.pth` |

Download the [trained model checkpoints from Google Drive](https://drive.google.com/drive/folders/1OxC7QTzs4fAQUVm6-v95yN1O51I30gZZ?usp=sharing) and place the six `.pth` files in your Google Drive before launching the inference notebook.

## Repository structure

| Path | Purpose |
| --- | --- |
| `Backend/` | Java REST API |
| `Frontend/` | React application |
| `XRay_Colab_Notebook.ipynb` | Google Colab inference notebook |
| `backend_script_colab.py` | Alternative Colab inference script |
| `Makale_22011616_22011627.pdf` | Academic project report |

## Local setup

### Prerequisites

- JDK 21
- Node.js 20.19+ (20.x) or 22.12+, with npm
- Google Colab, Google Drive and an ngrok account
- The trained checkpoints listed above

### 1. Start the AI service

1. Upload `XRay_Colab_Notebook.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Select a GPU runtime.
3. Place the checkpoints in `MyDrive/XRay_Models`, or update `DRIVE_BASE_PATH` in the notebook to match your Drive folder.
4. Run the notebook cells in order, mount Google Drive when prompted, and enter your own [ngrok authtoken](https://dashboard.ngrok.com/get-started/your-authtoken) at the hidden input prompt.
5. Copy the generated ngrok URL and append `/predict` if it is not already present. Keep the Colab runtime running.

### 2. Start the Java backend

Open `Backend/src/main/resources/application.properties` and set `ai.service.url` to your generated URL ending in `/predict`.

From a terminal in the repository root on Windows:

```cmd
cd Backend
mvnw.cmd spring-boot:run
```

Alternatively, open `Backend/` in IntelliJ IDEA and run `XRayProjectApplication` with JDK 21.

The API runs at `http://localhost:8080`.

### 3. Start the React frontend

Open a separate terminal from the repository root:

```bash
cd Frontend
npm ci
npm run dev
```

Keep all three services running and open <http://localhost:5173>.

## Screenshots

![Chest X-ray analysis interface](https://github.com/user-attachments/assets/620925ad-67bc-408c-a39a-84ba0b874010)

![Model comparison results](https://github.com/user-attachments/assets/3f4a854e-1ac2-43a0-9c8d-bdf29497870a)

## Scope

This application is an academic research prototype. The reported evaluation metrics are specific to the experimental configuration. Verify the class-index mapping against the training metadata before interpreting predictions, as the notebook and alternative script currently define different labels for some indices. Use appropriately licensed public or de-identified research samples.

## Contributors

- [Enes Kulpu](https://github.com/enes-09)
- [Berkay Özer](https://github.com/theberkayozer)
