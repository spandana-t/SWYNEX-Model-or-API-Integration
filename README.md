# Smart Complaint Matcher

**SWYNEX Technologies – Task 2: Model or API Integration**

Smart Complaint Matcher is an AI-powered college complaint management system built with Python, Streamlit, and Sentence Transformers. It automatically identifies and groups similar student complaints even when students describe the same problem using different words.

---

## Problem Statement

In a college campus, many students often report the exact same issue (for example, broken classroom fans or poor canteen food) using different phrasing. Traditional keyword matching fails to connect these complaints, causing duplicate tickets and slower resolution.

## Project Objective

- Provide a simple portal for students to submit campus complaints.
- Store all complaints persistently in a CSV file.
- Use a pretrained Hugging Face / Sentence Transformer model (`all-MiniLM-L6-v2`) to convert complaint descriptions into vector embeddings.
- Calculate cosine similarity to detect similar complaints and group them automatically.

## Features

1. **Dashboard**: Displays Total Complaints, Similar Complaint Groups, Most Reported Category, and a one-click button to load sample data without duplicates.
2. **Submit Complaint**: Clean form with Student Name, Complaint Title, Complaint Description, Category, and Location, plus immediate AI similarity checks upon submission.
3. **View Complaints**: Displays all saved complaints with Complaint ID, Title, Description, Category, and Location.
4. **AI Complaint Matching**: Compares a new or existing complaint against all stored complaints and displays actual AI-calculated similarity percentages.
5. **Complaint Grouping**: Groups semantically similar complaints together and shows the number of complaints in each group.

## Technologies Used

- **Python** (3.11 / 3.12+)
- **Streamlit** (Web UI)
- **Sentence Transformers** (`all-MiniLM-L6-v2` via Hugging Face)
- **Scikit-learn** (Cosine Similarity)
- **Pandas & CSV** (Data handling and persistent storage)

## AI Model Integration

The project integrates the pretrained **`all-MiniLM-L6-v2`** model from Sentence Transformers (`model.py`).

> **Note on First Run:** The pretrained model (`all-MiniLM-L6-v2`) requires internet access the very first time you run the application so it can download and cache the model weights locally. Subsequent runs use the cached model.

## How the AI Matching Works

1. Each complaint description is passed to `all-MiniLM-L6-v2`, which converts the sentence into a 384-dimensional numerical vector (embedding) capturing its meaning.
2. `scikit-learn`'s `cosine_similarity` computes the angle-based similarity score between embeddings (from `0.0` to `1.0`, displayed as `0%` to `100%`).
3. Complaints whose similarity score meets or exceeds the threshold (default `50%`) are flagged as similar and grouped together using connected-components clustering.

## Project Structure

```text
SWYNEX-Model-or-API-Integration/
├── app.py
├── model.py
├── database.py
├── matching.py
├── requirements.txt
├── README.md
├── .gitignore
└── data/
    └── complaints.csv
```

## Installation Instructions (Windows)

1. Create a virtual environment:
   ```powershell
   python -m venv .venv
   ```

2. Activate the virtual environment:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```

3. Install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```

## How to Run the Project

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal (usually `http://localhost:8501`) in your browser.

## Example Inputs and Outputs

- **Complaint 1:** *"The fans in our classroom are not working."*
- **Complaint 2:** *"The ceiling fans have stopped functioning."*
- **AI Result:** Identified as similar with a high cosine similarity score and placed into the same complaint group.

## Future Enhancements

- Admin status tracking (Pending / In Progress / Resolved).
- SQLite or PostgreSQL database backend for larger campuses.
- Automated email or notification alerts when a complaint group exceeds a threshold.
