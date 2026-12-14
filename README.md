# Option 2 – AI Business Data Analyst
### CISB 63 - Generative Artificial Intelligence, Large Language Models, and Natural Language Processing in Business — Final Project

**Author:** Thi My Hanh Phan  
**Course:** CISB 63  
**Professor:** Angel Martinon Hernandez 
**Term:** Fall 2026


>
> This repository contains my original academic project work. Please use it respectfully. Dataset rights and course materials remain with their respective owners.

## Project Overview

In this project, I will analyze a company's sales data and develop a simple AI Business Data Analyst that helps the company analyze sales information, identify business trends, and answer questions about its operations by using Natural Language Processing (NLP), TF-IDF, semantic similarity, Large Language Models (LLMs), prompt engineering, Python functions, and responsible AI practices.
The project uses the **retail_sales.csv** and **business_question.csv** dataset provided for CISB 63 to apply Natural Language Processing (NLP), TF-IDF, semantic similarity, Large Language Models (LLMs), prompt engineering, Python functions, and responsible AI practices to develop a business analysis assistant.

## Dataset

**retail_sales.csv**: 500 transaction information from the UK-based online retailer. 

| Field | Description |
| :--- | :--- |
| **InvoiceNo**| Transaction or invoice identifier. |
| **Description** | Product description used for NLP and text representation. |
| **Quantity** | Number of units purchased. |
| **UnitPrice** | Price per unit in British pounds. |
| **Country** | Country associated with the transaction. |

**Dataset source:** The Online Retail Dataset from the UCI Machine Learning Repository containing transactions from a UK-based online retailer.

**business_questions.csv**

| Field | Description |
| :--- | :--- |
| **QuestionID** | Question ID |
| **Question** | Question text |
| **Intent** | Business requirement type | 

**Dataset source:** Course-provided dataset for CISB 63 final project. The dataset is included for project reproducibility.

## Methods and Workflow

1. **Section 1 – Text Preprocessing and TF-IDF** — Use the product descriptions and sample business questions to demonstrate NLP preprocessing and numerical text representation.
2. **Section 2 – Word Embeddings and Semantic Similarity** — Demonstrate how semantic similarity can help a business assistant recognize related questions or product descriptions.
3. **Section 3 – LLMs, Generative AI, and Prompt Engineering** — Explore how a Large Language Model can help explain verified business results.
4. **Section 4 – AI Agents and Python Function Integration** — Develop or customize Python functions that answer business questions using the retail dataset.
5. **Section 5 Testing, Interpretation, and Responsible AI** — Evaluate the accuracy of business calculations and the reliability of AI-generated explanations.
6. **Section 6 – Python-Based or Interactive AI Application** — Demonstrate a simple application or notebook workflow that allows a user to ask business questions or select an analysis and receive meaningful results from the retail dataset.

## Tools:
1.	Jupyter Notebook
2.	Libraries (will be introduced detail in jupyter notebook file)
3.	“sentence-transformers/all-MiniLM-L6-v2” embedding model
4.	“Qwen/Qwen2.5-0.5B-Instruct” LLM
5.	Ollama to run a local language model
6.	Streamlit, a Python framework for creating interactive web applications

## Selected Results

**Reliable AI Routing:** Combining semantic similarity with Python functions ensures 100% numerical accuracy on financial calculations while using LLMs for natural language explanation.

## Business Value

Businesses can build AI Business Data Analyst to review product performance, customer activity, revenue, and geographic sales trends. Generative AI can help explain these findings, while Python and pandas provide reliable numerical calculations


## Repository Contents

```text
.
├── CISB_63_Final_Project.ipynb
├── CISB_63_Final_Project.pdf
├── business_questions.csv
├── final_project_app.py
├── retail_sales.csv
├── README.md
├── retail_sales.csv
└── requirements.txt
```

Keep the notebook and datasets in the same folder so the notebook can load the dataset using the relative paths.

## How to Run

1. Read or download this repository.

2. Install the required packages:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Start Jupyter:

4. Open `CISB_63_Final_Project.ipynb` and run the cells in order.


## Requirements

See requirements.txt for the Python packages used by the project.

## Author

**Thi My Hanh Phan**  
CISB 63 Final Project — Fall 2026
**Professor:** Angel Martinon Hernandez 

