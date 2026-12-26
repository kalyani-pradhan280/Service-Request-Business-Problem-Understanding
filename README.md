# AI Service Request Prioritisation System

## Project overview
This student demo accepts a written service request and predicts:
- a request category (Account, Network, Hardware, Software, or Facility)
- a suggested priority (High, Medium, or Low)

## How it works
1. The text is converted into TF-IDF features.
2. Two Logistic Regression classifiers are trained: one for category and one for priority.
3. The Streamlit interface displays both predictions.
4. `train_and_evaluate.py` evaluates both models on a held-out test split.

## Project structure
```text
AI_Service_Request_Prioritisation_System/
├── app.py
├── train_and_evaluate.py
├── requirements.txt
├── README.md
└── data/
    └── service_requests.csv
```

## Run the project
Use Python 3.10 or newer.

```bash
pip install -r requirements.txt
streamlit run app.py
```

To evaluate the models:
```bash
python train_and_evaluate.py
```

## Important limitation
The included CSV is a small sample/demo dataset created to demonstrate the workflow. It is not an official company dataset and does not prove production-level accuracy. Before real deployment, collect representative service requests, have domain experts label category and priority, check class balance, evaluate performance, and review predictions with a human. Do not rely on the model alone for safety-critical or urgent decisions.

## Current status
This is a working starter implementation for the Classification & Prioritisation Model / AI Component deliverable. It is not evidence that the complete internship project or all mentor requirements have been approved.
