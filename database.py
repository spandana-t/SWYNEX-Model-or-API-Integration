"""
database.py
Simple CSV-based storage for Smart Complaint Matcher.
Handles reading, writing, and loading sample complaints without duplicates.
"""

from pathlib import Path
import pandas as pd

# Path to the CSV file inside the data/ folder
DATA_DIR = Path(__file__).resolve().parent / "data"
CSV_PATH = DATA_DIR / "complaints.csv"

COLUMNS = [
    "complaint_id",
    "student_name",
    "title",
    "description",
    "category",
    "location",
]

CATEGORIES = [
    "Classroom",
    "Canteen",
    "Library",
    "Hostel",
    "Transport",
    "Electricity",
    "Water Supply",
    "Other",
]

SAMPLE_COMPLAINTS = [
    {
        "student_name": "Aarav Sharma",
        "title": "Classroom Fan Problem",
        "description": "The fans in our classroom are not working.",
        "category": "Classroom",
        "location": "Room 101",
    },
    {
        "student_name": "Priya Patel",
        "title": "Ceiling Fan Issue",
        "description": "The ceiling fans have stopped functioning.",
        "category": "Classroom",
        "location": "Room 102",
    },
    {
        "student_name": "Rohan Verma",
        "title": "Canteen Food Problem",
        "description": "The food served in the college canteen is not fresh.",
        "category": "Canteen",
        "location": "Main Canteen",
    },
    {
        "student_name": "Sneha Reddy",
        "title": "Poor Food Quality",
        "description": "The canteen food quality is very bad.",
        "category": "Canteen",
        "location": "Main Canteen",
    },
    {
        "student_name": "Karan Mehta",
        "title": "Water Supply Problem",
        "description": "There is no proper drinking water supply in college.",
        "category": "Water Supply",
        "location": "Block B Ground Floor",
    },
]


def init_database() -> None:
    """Create the data directory and an empty complaints.csv if missing."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not CSV_PATH.exists():
        empty_df = pd.DataFrame(columns=COLUMNS)
        empty_df.to_csv(CSV_PATH, index=False)


def load_complaints() -> pd.DataFrame:
    """Load all complaints from the CSV file as a pandas DataFrame."""
    init_database()
    try:
        df = pd.read_csv(CSV_PATH, dtype=str).fillna("")
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=COLUMNS)

    # Ensure all expected columns exist
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = ""

    return df[COLUMNS]


def _generate_next_id(df: pd.DataFrame) -> str:
    """Generate the next sequential complaint ID like CMP-001."""
    if df.empty:
        return "CMP-001"

    numeric_ids = []
    for cid in df["complaint_id"]:
        text = str(cid).strip()
        if text.startswith("CMP-"):
            part = text.replace("CMP-", "")
            if part.isdigit():
                numeric_ids.append(int(part))
        elif text.isdigit():
            numeric_ids.append(int(text))

    next_num = max(numeric_ids, default=0) + 1
    return f"CMP-{next_num:03d}"


def add_complaint(
    student_name: str,
    title: str,
    description: str,
    category: str,
    location: str,
) -> dict:
    """Add a single complaint to the CSV file and return the saved record."""
    df = load_complaints()
    new_record = {
        "complaint_id": _generate_next_id(df),
        "student_name": student_name.strip(),
        "title": title.strip(),
        "description": description.strip(),
        "category": category.strip(),
        "location": location.strip(),
    }

    updated_df = pd.concat([df, pd.DataFrame([new_record])], ignore_index=True)
    updated_df.to_csv(CSV_PATH, index=False)
    return new_record


def load_sample_data() -> int:
    """
    Insert sample complaints into the CSV file, skipping any duplicates.
    Returns the number of new sample records added.
    """
    df = load_complaints()

    existing_descriptions = {
        str(desc).strip().lower() for desc in df["description"].tolist()
    }

    added_count = 0
    for sample in SAMPLE_COMPLAINTS:
        if sample["description"].strip().lower() not in existing_descriptions:
            new_record = {
                "complaint_id": _generate_next_id(df),
                "student_name": sample["student_name"],
                "title": sample["title"],
                "description": sample["description"],
                "category": sample["category"],
                "location": sample["location"],
            }
            df = pd.concat([df, pd.DataFrame([new_record])], ignore_index=True)
            existing_descriptions.add(sample["description"].strip().lower())
            added_count += 1

    if added_count > 0:
        df.to_csv(CSV_PATH, index=False)

    return added_count
