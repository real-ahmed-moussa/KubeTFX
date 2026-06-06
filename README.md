# 📌 KubeTFX: Kubernetes-Native ML Pipeline

> TFX-based medical insurance cost prediction pipeline orchestrated via Kubeflow Pipelines on Minikube, demonstrating container-isolated, cloud-ready ML workflow execution.

## 📖 Overview
 - Implements a 10-stage TFX ML pipeline for medical insurance cost regression (features: age, BMI, region, smoker status, children), orchestrated with Kubeflow Pipelines on a local Minikube Kubernetes cluster.
 - Adapted from *Building Machine Learning Pipelines* (Hapke & Nelson, 2020) with a custom dataset and a tunable Wide & Deep Keras model with Keras Tuner RandomSearch hyperparameter optimization.
 - Each TFX component runs as an isolated Docker pod on Minikube, closely mirroring a managed cloud Kubernetes deployment without requiring any cloud infrastructure.
 - Infrastructure is defined entirely in code: PersistentVolume and PersistentVolumeClaim YAML manifests handle shared storage, and the Kubeflow pipeline YAML is compiled and submitted programmatically via `pipeline_run.py`.

## 🏢 Business Impact
Kubernetes-based ML orchestration solves the scalability and deployment-readiness gap that local Airflow pipelines leave open. By executing each pipeline component as an isolated Docker pod, this project demonstrates how teams can achieve reproducible, container-isolated workflows on local hardware that require minimal modification to deploy to GKE, EKS, or AKS. The infrastructure-as-code approach — YAML-defined storage, programmatic pipeline compilation, and SQLite artifact lineage — gives ML teams a fully auditable and portable pipeline that reduces manual intervention at every stage from ingestion to model serving.

## 🚀 Features
✅ **End-to-End Orchestration:** Automates all 10 stages — ExampleGen, StatisticsGen, SchemaGen, ExampleValidator, Transform, Tuner, Trainer, Model Resolver, Evaluator, and Pusher — under Kubeflow Pipelines.  
✅ **Pod-Level Component Isolation:** Each TFX component runs in its own Docker container on Minikube, enabling independent scaling and failure isolation without affecting other pipeline stages.  
✅ **Automated Hyperparameter Tuning:** Keras Tuner RandomSearch explores layer widths and learning rates across 10 trials before final training, with best hyperparameters passed automatically to the Trainer component.  
✅ **Infrastructure-as-Code Storage:** PersistentVolume and PersistentVolumeClaim YAML manifests provision a 3Gi shared volume across pods, decoupling storage configuration from pipeline logic.  
✅ **Full Artifact Lineage:** SQLite metadata store tracks all component inputs, outputs, and execution states for reproducibility and auditability across pipeline runs.  
✅ **Cloud-Ready Architecture:** Minikube deployment requires minimal changes (driver and resource flags) to run on any managed Kubernetes service, bridging local development and cloud production.  

## ⚙️ Tech Stack
| Technology                   | Purpose                                                                  |
| ---------------------------- | ------------------------------------------------------------------------ |
| `Python`                     | Primary language for pipeline definition, preprocessing, and model code  |
| `TensorFlow 2.12`            | Wide & Deep Keras model construction, training, and SavedModel export    |
| `TFX 1.13`                   | Standardized ML pipeline framework defining all 10 component stages      |
| `Kubeflow Pipelines 1.8`     | Compiles TFX DAG to YAML and orchestrates pod execution on Kubernetes    |
| `Minikube`                   | Local Kubernetes cluster simulating a cloud-native execution environment  |
| `Docker`                     | Container runtime providing isolated execution environments per pod      |
| `TF Data Validation 1.13`    | Infers schema and detects anomalies between training and evaluation data  |
| `TF Transform 1.13`          | Applies vocabulary encoding and 0–1 scaling consistently across splits   |
| `TF Model Analysis 0.44`     | Evaluates MAE, MSE, and RMSE with configurable thresholds and slicing    |
| `Keras Tuner 1.3`            | RandomSearch over layer widths and learning rate before final training   |
| `SQLite`                     | Stores pipeline metadata and artifact lineage for reproducibility        |
| `absl-py`                    | Structured logging and CLI argument parsing for pipeline entry points    |

## 📂 Project Structure
<pre>
📦 KubeTFX - Kubernetes-Native ML Pipeline Orchestration with TFX and Kubeflow
 ┣ 📂 imgs
 ┃ ┣ 📜 KubeTFX.png
 ┃ ┣ 📜 pipeline_graph.png
 ┃ ┣ 📜 succ_run.png
 ┃ ┣ 📜 minikube_stats.png
 ┃ ┗ 📜 pods_state.png
 ┣ 📂 pl_comps
 ┃ ┣ 📂 data
 ┃ ┃ ┗ 📂 span-1
 ┃ ┃   ┣ 📂 train
 ┃ ┃   ┃ ┗ 📜 train.csv
 ┃ ┃   ┗ 📂 eval
 ┃ ┃     ┗ 📜 eval.csv
 ┃ ┗ 📜 module.py
 ┣ 📂 pl_yaml_output
 ┃ ┗ 📜 tfx_pipeline_kubeflow.yaml
 ┣ 📜 base_pipeline.py
 ┣ 📜 pipeline_run.py
 ┣ 📜 pv.yaml
 ┣ 📜 pvc.yaml
 ┣ 📜 LICENSE
 ┣ 📜 requirements.txt
 ┗ 📜 README.md
</pre>

> **Why `pv.yaml` and `pvc.yaml`?** Kubeflow Pipelines pods do not share a filesystem by default. A PersistentVolume (backed by a Minikube hostPath at `/home/ahmedmoussa/kf_tfx/pl_comps`) and a PersistentVolumeClaim (bound in the `kubeflow` namespace) are required so all 10 component pods can read the input data and write TFX artifacts to a common location.

## 🛠️ Installation

1️⃣ **Install Prerequisites**
<pre>
# Install kubectl, kustomize, and minikube via your package manager or official installers
# Verify Docker is reachable
docker ps
kubectl config current-context
</pre>

2️⃣ **Start Minikube**
<pre>
# Remove any broken cluster and start fresh with sufficient resources
minikube delete --all --purge
minikube start --driver=docker --cpus=4 --memory=8192
kubectl config use-context minikube
minikube update-context

# Verify node and API
kubectl get nodes
kubectl cluster-info
</pre>

3️⃣ **Install Kubeflow Pipelines (Standalone)**
<pre>
export PIPELINE_VERSION=2.14.0

# Cluster-scoped resources
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=$PIPELINE_VERSION"

# Namespace-scoped resources
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/env/platform-agnostic?ref=$PIPELINE_VERSION"
</pre>

4️⃣ **Wait for Pods to Be Ready**
<pre>
kubectl get pods -n kubeflow -w
</pre>

5️⃣ **Apply Persistent Volume and Claim**
<pre>
kubectl apply -f pv.yaml
kubectl apply -f pvc.yaml

# Verify binding
kubectl get pv tfx-pv
kubectl -n kubeflow get pvc tfx-pvc
</pre>

6️⃣ **Copy Pipeline Files into the Minikube Container**
<pre>
# Create the target directory inside Minikube (path must match pv.yaml and the compiled YAML)
minikube ssh -- 'sudo mkdir -p /home/ahmedmoussa/kf_tfx/pl_comps && sudo chown -R docker:docker /home/ahmedmoussa'

# Copy pl_comps contents (data + module.py) into the Minikube container
docker cp /home/ahmedmoussa/kf_tfx/pl_comps/. minikube:/home/ahmedmoussa/kf_tfx/pl_comps/
</pre>

7️⃣ **Clone the Repository and Activate the Environment**
<pre>
git clone https://github.com/real-ahmed-moussa/KubeTFX.git
cd KubeTFX
source kf_env/bin/activate
</pre>

8️⃣ **Compile and Submit the Pipeline**
<pre>
python pipeline_run.py --training-steps 500 --eval-steps 100
</pre>

The compiled YAML is saved to `pl_yaml_output/tfx_pipeline_kubeflow.yaml` and submitted to Kubeflow Pipelines automatically.

9️⃣ **Access the Kubeflow Pipelines UI**
<pre>
kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8080:80
</pre>

Open `http://localhost:8080` to monitor runs, inspect component logs, and view the pipeline graph.

## 📂 Pipeline Runs

### Pipeline Graph (compiled TFX pipeline in KFP UI)

  ![Pipeline Graph](imgs/pipeline_graph.png)

### Successful Run (all components green)

  ![Successful Run](imgs/succ_run.png)

### Minikube Resource Stats During Run

  ![Minikube Stats](imgs/minikube_stats.png)

### Pods State in `kubeflow` Namespace

  ![Kubeflow Pods](imgs/pods_state.png)

## 📊 Results
 - **Prediction Task:** Regression model for medical insurance cost prediction using age, BMI, region, smoker status, and number of children.
 - **Pipeline Validation:** All 10 TFX stages (ExampleGen through Pusher) executed successfully as isolated Kubernetes pods on Minikube.
 - **Hyperparameter Tuning:** Keras Tuner RandomSearch ran 10 trials (2 executions each) optimizing dense layer widths (64–256 deep, 32–128 hidden) and learning rate (1e-4 to 1e-2), with the best configuration passed automatically to the Trainer.
 - **Evaluation Metrics:** MAE, MSE, and RMSE tracked via TFMA with a change threshold enforcing LOWER_IS_BETTER against the latest blessed baseline model.
 - **Cloud-Ready Outcome:** Pipeline compiles to a portable YAML artifact and deploys to any Kubernetes cluster with no code changes — only cluster connection configuration differs between Minikube and a managed cloud service.

## 📝 License
This project is shared for portfolio purposes only and may not be used for commercial purposes without permission.
