# Chest Cancer Classification

A reproducible deep-learning project for classifying chest CT images into four categories. It combines a VGG16 transfer-learning pipeline, DVC pipeline tracking, optional local MLflow experiment logging, a Flask prediction interface, and Docker-based deployment to AWS EC2 using GitHub Actions and Amazon ECR.

> **Medical disclaimer:** This project is for educational and research use only. Its predictions are not a medical diagnosis and must not be used to guide clinical decisions.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![VGG16](https://img.shields.io/badge/Model-VGG16-8A2BE2)
![DVC](https://img.shields.io/badge/DVC-Pipelines-945DD6?logo=dvc&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?logo=mlflow&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Container-2496ED?logo=docker&logoColor=white)
![AWS EC2](https://img.shields.io/badge/AWS-EC2-FF9900?logo=amazonaws&logoColor=white)
![Amazon ECR](https://img.shields.io/badge/AWS-ECR-FF9900?logo=amazonaws&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-CI%2FCD-2088FF?logo=githubactions&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?logo=git&logoColor=white)
 

## Table of contents

- [What it does](#what-it-does)
- [Project workflow](#project-workflow)
- [Screenshots](#screenshots)
- [Project structure](#project-structure)
- [Requirements](#requirements)
- [Run locally](#run-locally)
- [DVC workflow](#dvc-workflow)
- [MLflow on localhost](#mlflow-on-localhost)
- [Run the prediction web app](#run-the-prediction-web-app)
- [Docker](#docker)
- [AWS CI/CD deployment](#aws-cicd-deployment)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)

## What it does

The model classifies an uploaded image as one of the following:

1. Adenocarcinoma
2. Large Cell Carcinoma
3. Normal
4. Squamous Cell Carcinoma

The class order follows the alphabetical folder order used by Keras `flow_from_directory`. Training and prediction both resize images to `224 × 224` and apply VGG16 preprocessing.

The training pipeline uses an ImageNet-pretrained VGG16 convolutional base with a four-class softmax output. The current training settings are in [`params.yaml`](params.yaml); dataset and model paths are in [`config/config.yaml`](config/config.yaml).

## Project workflow

The pipeline is divided into four DVC stages:

1. **Data ingestion** — downloads the dataset archive from Google Drive and extracts the training images.
2. **Prepare model** — creates the ImageNet VGG16 base and adds the classification head.
3. **Training** — trains the model and saves `artifacts/training/model.h5`.
4. **Evaluation** — evaluates the saved model and writes loss and accuracy to `scores.json`.

The stage commands, dependencies, parameters, outputs, and metrics are declared in [`dvc.yaml`](dvc.yaml). [`main.py`](main.py) also runs the stages sequentially without DVC.

## Screenshots

### MLflow

| Experiment overview | Metrics |
| --- | --- |
| ![MLflow experiment overview](docs/screenshots/mlflow-01-experiment-overview.png) | ![Metrics](docs/screenshots/mlflow-02-metrics.png) |

| Parameters  | Logged model |
| --- | --- |
| ![Parameters](docs/screenshots/mlflow-03-parameters-metrics.png) | ![Logged Model](docs/screenshots/mlflow-04-model-logged.png) |

### DVC

| DVC pipeline graph |
| --- |
| ![DVC pipelibe graph](docs/screenshots/dvc-01-pipeline.png) |

### Web UI

| Chest CT prediction interface |
| --- |
| ![Chest CT prediction interface](docs/screenshots/ui-01-prediction.png) |

### AWS EC2

| Application running on EC2 |
| --- |
| ![Application running on EC2](docs/screenshots/aws-ec2-01-running.png) |

### CI/CD

| GitHub Actions deployment workflow |
| --- |
| ![GitHub Actions deployment workflow](docs/screenshots/cicd-01-github-actions.png) |

## Project structure

```text
.
├── .github/workflows/main.yaml  # GitHub Actions build and EC2 deployment
├── artifacts/                   # Downloaded data and generated models (DVC outputs)
├── config/config.yaml           # Dataset and artifact paths
├── dvc.yaml                     # Reproducible pipeline stages
├── model/model.h5               # Model bundled for Flask inference
├── params.yaml                  # Image, training, and class parameters
├── src/cnnClassifier/
│   ├── components/              # Ingestion, model preparation, training, evaluation
│   ├── config/                  # Configuration loading
│   └── pipeline/                # Pipeline entry points and prediction logic
├── templates/index.html         # Flask user interface
├── app.py                       # Flask application
├── Dockerfile
└── requirements.txt
```

`artifacts/`, MLflow's local database/artifacts, and generated scores are ignored by Git. The trained inference model at `model/model.h5` is included in the repository and Docker image.

## Requirements

- Python 3.11 (the Docker image uses Python 3.11)
- Git
- DVC
- Docker Desktop for local image builds (optional)
- An internet connection for the initial dataset download and ImageNet weights

## Run locally

From the repository root, create and activate a virtual environment in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Run the complete pipeline:

```powershell
python main.py
```

The first run downloads the dataset and pretrained VGG16 weights. Generated training artifacts are stored under `artifacts/`; evaluation metrics are written to `scores.json`.

## DVC workflow

Install the requirements above, then use DVC from the repository root:

```powershell
dvc dag
dvc repro
dvc status
dvc metrics show
```

`dvc repro` runs only stages whose declared dependencies or parameters have changed. The DVC cache is local until a remote is configured. To share/cache data and models between machines, configure a DVC remote appropriate for your storage and credentials, then use:

```powershell
dvc push
```

On a new machine with access to that remote, retrieve tracked outputs with:

```powershell
dvc pull
```

Do not commit cloud credentials or private remote credentials to the repository.

## MLflow on localhost

The evaluation component is configured to use `http://localhost:5000`. Start a local MLflow tracking server in a separate terminal:

```powershell
python -m mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination .\mlartifacts
```

Open the tracking UI at <http://localhost:5000>.

**Current code note:** the evaluation component contains MLflow parameter, metric, and model logging, but the call to `evaluation.log_into_mlflow()` is currently commented out in `src/cnnClassifier/pipeline/model_eval.py`. As checked in, evaluation writes `scores.json`; it will not create an MLflow run unless that call is enabled. The MLflow server is for local experiment tracking and is not started by the Flask app or Docker image.

## Run the prediction web app

The Flask app loads `model/model.h5` and serves the upload interface on port `8000`:

```powershell
python app.py
```

Visit <http://127.0.0.1:8000>. Upload a PNG or JPEG image (up to 10 MB) to see the predicted class and confidence scores for all four classes.

If you retrain the model, make sure the newly trained model is copied to `model/model.h5` before starting the app or building the Docker image. That is the model path configured by the current Flask app.

## Docker

Build and run the inference application locally:

```powershell
docker build -t chest-cancer-classifier .
docker run --rm -p 8080:8000 --name cnncls chest-cancer-classifier
```

Then open <http://localhost:8080>. The host port `8080` maps to the Flask container port `8000`. The Docker image starts `app.py`; it does not run training or start an MLflow server.

## AWS CI/CD deployment

The GitHub Actions workflow at [`.github/workflows/main.yaml`](.github/workflows/main.yaml) runs on pushes to `main` (README-only pushes are ignored). It:

1. Runs the current CI placeholder steps.
2. Builds the Docker image and pushes it to Amazon ECR with the `latest` tag.
3. Runs the deployment job on a self-hosted GitHub Actions runner, pulls the image, replaces the `cnncls` container, and maps EC2 port `8080` to container port `8000`.

Configure these GitHub repository settings before using the workflow:

| Name | GitHub setting | Purpose |
| --- | --- | --- |
| `AWS_ACCESS_KEY_ID` | Secret | AWS credentials used by the workflow |
| `AWS_SECRET_ACCESS_KEY` | Secret | AWS credentials used by the workflow |
| `AWS_REGION` | Secret | Region containing the ECR repository |
| `ECR_REPOSITORY_NAME` | Variable | Name of the existing ECR repository |

The deployment runner must be registered as a **self-hosted** runner, have Docker installed and running, and have network access to the EC2 instance and ECR. The ECR repository must exist, and the AWS identity needs permission to authenticate, push, and pull images.

To access the deployed app, browse to:

```text
http://<EC2-public-IP-or-DNS>:8080/
```

Allow inbound TCP port `8080` in the EC2 security group (and any host firewall). The workflow deploys a Docker container directly to its self-hosted runner; it does not create an ECS service or load balancer.

**Security note:** the current workflow uses long-lived AWS access-key secrets. For production, prefer GitHub Actions OIDC with a narrowly scoped AWS IAM role, and restrict network access to the application as appropriate.

## Configuration

Common settings are in [`params.yaml`](params.yaml):

| Setting | Current value | Meaning |
| --- | --- | --- |
| `IMAGE_SIZE` | `[224, 224, 3]` | Model input dimensions |
| `BATCH_SIZE` | `16` | Training/evaluation batch size |
| `EPOCHS` | `1` | Maximum training epochs |
| `CLASSES` | `4` | Number of output classes |
| `WEIGHTS` | `imagenet` | VGG16 pretrained weights |
| `AUGMENTATION` | `True` | Enable training-time augmentation |

Update the parameters and use `dvc repro` to reproduce affected stages.

## Troubleshooting

- **Model file not found:** verify `model/model.h5` exists before running the Flask app or building the image.
- **Wrong number of model outputs:** the classifier expects four output classes; keep `CLASSES` and the dataset class folders aligned.
- **MLflow artifacts URI error:** ensure the local tracking server is running at `http://localhost:5000`, and enable the MLflow logging call in the evaluation pipeline if you want runs logged.
- **Cannot access the AWS app:** check that the container is running, the EC2 security group allows TCP `8080`, and the URL uses the instance's public IP or DNS name.
- **DVC cannot retrieve outputs:** check that a DVC remote is configured and that your local credentials can access it.
