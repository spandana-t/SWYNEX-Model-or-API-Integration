"""
matching.py
AI-powered similarity calculation and complaint grouping using
Sentence Transformer embeddings and Scikit-learn cosine similarity.
"""

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from model import generate_embeddings

DEFAULT_SIMILARITY_THRESHOLD = 0.55


def find_similar_complaints(
    query_text: str,
    complaints_df: pd.DataFrame,
    model,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    exclude_complaint_id: str | None = None,
) -> list[dict]:
    """
    Compare a query complaint description against all existing complaints
    and return matches whose cosine similarity meets or exceeds the threshold.
    """
    if complaints_df.empty or not query_text.strip():
        return []

    filtered_df = complaints_df
    if exclude_complaint_id:
        filtered_df = complaints_df[
            complaints_df["complaint_id"] != exclude_complaint_id
        ]

    if filtered_df.empty:
        return []

    descriptions = filtered_df["description"].tolist()
    existing_embeddings = generate_embeddings(model, descriptions)
    query_embedding = generate_embeddings(model, [query_text.strip()])

    scores = cosine_similarity(query_embedding, existing_embeddings)[0]

    matches = []
    for idx, score in enumerate(scores):
        if score >= threshold:
            row = filtered_df.iloc[idx]
            matches.append(
                {
                    "complaint_id": row["complaint_id"],
                    "title": row["title"],
                    "description": row["description"],
                    "category": row["category"],
                    "location": row["location"],
                    "similarity_percent": round(float(score) * 100, 1),
                }
            )

    matches.sort(key=lambda item: item["similarity_percent"], reverse=True)
    return matches


def group_similar_complaints(
    complaints_df: pd.DataFrame,
    model,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> list[dict]:
    """
    Group complaints with similar descriptions using pairwise cosine similarity
    and simple connected components.
    """
    if complaints_df.empty:
        return []

    descriptions = complaints_df["description"].tolist()
    embeddings = generate_embeddings(model, descriptions)
    similarity_matrix = cosine_similarity(embeddings)

    n = len(complaints_df)
    visited = [False] * n
    groups = []

    for i in range(n):
        if visited[i]:
            continue

        # Breadth-first search to collect all connected similar complaints
        queue = [i]
        visited[i] = True
        member_indices = []

        while queue:
            current = queue.pop(0)
            member_indices.append(current)
            for neighbor in range(n):
                if not visited[neighbor] and similarity_matrix[current][neighbor] >= threshold:
                    visited[neighbor] = True
                    queue.append(neighbor)

        members = []
        for idx in member_indices:
            row = complaints_df.iloc[idx]
            members.append(
                {
                    "complaint_id": row["complaint_id"],
                    "title": row["title"],
                    "description": row["description"],
                    "category": row["category"],
                    "location": row["location"],
                }
            )

        lead_title = members[0]["title"]
        groups.append(
            {
                "group_name": f"Group {len(groups) + 1} - {lead_title}",
                "count": len(members),
                "complaints": members,
            }
        )

    return groups
