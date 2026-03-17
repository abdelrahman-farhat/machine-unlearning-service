\# Machine Unlearning Service using SISA Retraining

================================================



\## Overview

================================================

This project implements a machine learning service with machine unlearning capabilities. The system allows trained models to remove the influence of specific user data without retraining the entire model, addressing growing privacy requirements in modern AI systems.



The implementation demonstrates SISA (Sharded, Isolated, Sliced, Aggregated) training, a method designed to make machine unlearning efficient and scalable.



The project provides:



A REST API for machine learning training and inference



User-level machine unlearning functionality



Shard-based retraining



Automated experiment pipeline



Visualization of experimental results



The system is evaluated using the MNIST handwritten digits dataset.



================================================



\## Project Structure

================================================

ml\_service

│

├── app

│   ├── main.py

│   ├── model.py

│   └── unlearning.py

│

├── data

│   └── dataset\_variants.py

│

├── experiments

│   ├── experiment\_runner.py

│   └── plot\_results.py

│

├── models

│   └── shard\_models

│

├── logs

│   ├── predictions.log

│   └── unlearning.log

│

├── figures

│   ├── accuracy\_vs\_method.png

│   ├── runtime\_comparison.png

│   └── forgetting\_effectiveness.png

│

├── report

│   └── report.pdf

│

├── requirements.txt

└── README.md

================================================



\## Installation

================================================

1\. Clone the repository

&#x09;git clone <repository-url>

&#x09;cd ml\_service

2\. Create a virtual environment

&#x09;python -m venv venv

3\. Activate the environment

&#x09;venv\\Scripts\\activate

4\. Install dependencies

&#x09;pip install -r requirements.txt



================================================



\## Running the ML Service

================================================

1. Start the FastAPI server:

&#x09;uvicorn app.main:app --reload --port 8001

2\. Open API documentation:

&#x09;http://127.0.0.1:8001/docs



================================================



\## API Endpoints

================================================

1. Train Model

&#x09;POST /train

&#x09;Example request:

&#x09;	{

&#x20; 			"epochs": 5

&#x09;	}

2\. Predict Digit

&#x09;POST /predict

&#x09;



3\. Unlearn User

&#x09;{

&#x20; 		"user\_id": 3

&#x09;}



================================================



\## Experiments

================================================

The project includes an automated experiment pipeline to evaluate machine unlearning.

&#x09;Run experiments with: 

&#x09;	python experiments/experiment\_runner.py



================================================



\## Generating Result Plots

================================================

Run:

&#x09;python experiments/plot\_results.py



















