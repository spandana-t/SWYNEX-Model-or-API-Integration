"""
app.py
Main Streamlit application for Smart Complaint Matcher.
"""

import streamlit as st

from database import (
    CATEGORIES,
    add_complaint,
    init_database,
    load_complaints,
    load_sample_data,
)
from matching import (
    DEFAULT_SIMILARITY_THRESHOLD,
    find_similar_complaints,
    group_similar_complaints,
)
from model import load_embedding_model

st.set_page_config(
    page_title="Smart Complaint Matcher",
    page_icon="🎓",
    layout="wide",
)

# Clean, minimal styling for a modern college portal look
st.markdown(
    """
    <style>
        .main-header {
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%);
            color: #ffffff;
            margin-bottom: 1.5rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.9rem;
            font-weight: 700;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            font-size: 0.98rem;
            opacity: 0.92;
        }
        .metric-card {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 1.1rem 1.25rem;
            text-align: left;
        }
        .metric-label {
            font-size: 0.85rem;
            color: #475569;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .metric-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: #0f172a;
            margin-top: 0.25rem;
        }
        .info-card {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-left: 4px solid #2563eb;
            border-radius: 8px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.75rem;
        }
        .sim-badge {
            display: inline-block;
            background-color: #dbeafe;
            color: #1e40af;
            font-weight: 700;
            font-size: 0.82rem;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading AI model (all-MiniLM-L6-v2)...")
def get_model():
    """Cache the pretrained Sentence Transformer model across reruns."""
    return load_embedding_model()


def render_header():
    st.markdown(
        """
        <div class="main-header">
            <h1>🎓 Smart Complaint Matcher</h1>
            <p>AI-Powered College Complaint Management & Semantic Similarity System</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard(complaints_df, model):
    st.subheader("Campus Complaint Dashboard")

    total_complaints = len(complaints_df)

    if complaints_df.empty:
        total_groups = 0
        most_reported = "N/A"
    else:
        groups = group_similar_complaints(
            complaints_df, model, threshold=DEFAULT_SIMILARITY_THRESHOLD
        )
        total_groups = len(groups)
        most_reported = complaints_df["category"].mode().iloc[0]

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Total Complaints</div>
                <div class="metric-value">{total_complaints}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Similar Complaint Groups</div>
                <div class="metric-value">{total_groups}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Most Reported Category</div>
                <div class="metric-value">{most_reported}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("Quick Start: Sample Data")
    st.write(
        "Load 5 realistic college complaints to test AI matching and automatic grouping."
    )
    if st.button("Load Sample Data", type="primary"):
        added = load_sample_data()
        if added > 0:
            st.success(f"Added {added} sample complaint(s) to the database.")
            st.rerun()
        else:
            st.info("Sample complaints are already loaded. No duplicates were added.")

    if not complaints_df.empty:
        st.markdown("---")
        st.subheader("Recent Complaints")
        display_df = complaints_df[
            ["complaint_id", "title", "description", "category", "location"]
        ].rename(
            columns={
                "complaint_id": "Complaint ID",
                "title": "Complaint Title",
                "description": "Description",
                "category": "Category",
                "location": "Location",
            }
        )
        st.dataframe(display_df.tail(5), use_container_width=True, hide_index=True)


def render_submit_complaint(complaints_df, model):
    st.subheader("Submit a New Complaint")

    with st.form("complaint_form", clear_on_submit=True):
        col1, col2 = st.columns(2)
        with col1:
            student_name = st.text_input(
                "Student Name", placeholder="e.g., Rahul Sharma"
            )
            category = st.selectbox("Category", CATEGORIES)
        with col2:
            title = st.text_input(
                "Complaint Title", placeholder="e.g., Classroom Fan Not Working"
            )
            location = st.text_input(
                "Location", placeholder="e.g., Block A - Room 204"
            )

        description = st.text_area(
            "Complaint Description",
            placeholder="Describe the issue clearly...",
            height=110,
        )

        submitted = st.form_submit_button("Submit Complaint", type="primary")

    if submitted:
        if not all(
            [
                student_name.strip(),
                title.strip(),
                description.strip(),
                location.strip(),
            ]
        ):
            st.error("Please fill in all fields before submitting.")
            return

        saved = add_complaint(
            student_name=student_name,
            title=title,
            description=description,
            category=category,
            location=location,
        )
        st.success(
            f"Complaint submitted successfully! Assigned ID: **{saved['complaint_id']}**"
        )

        # Immediately check for similar existing complaints using AI
        if not complaints_df.empty:
            matches = find_similar_complaints(
                query_text=description,
                complaints_df=complaints_df,
                model=model,
                threshold=DEFAULT_SIMILARITY_THRESHOLD,
            )
            if matches:
                st.info("AI found similar existing complaint(s):")
                for match in matches:
                    st.markdown(
                        f"""
                        <div class="info-card">
                            <span class="sim-badge">{match['similarity_percent']}% Match</span>
                            <strong> {match['complaint_id']} - {match['title']}</strong><br>
                            <span>{match['description']}</span><br>
                            <small>Category: {match['category']} | Location: {match['location']}</small>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.write("No similar existing complaints found.")


def render_view_complaints(complaints_df):
    st.subheader("All Submitted Complaints")

    if complaints_df.empty:
        st.info(
            "No complaints found yet. Submit a new complaint or load sample data from the Dashboard."
        )
        return

    display_df = complaints_df[
        ["complaint_id", "title", "description", "category", "location"]
    ].rename(
        columns={
            "complaint_id": "Complaint ID",
            "title": "Complaint Title",
            "description": "Description",
            "category": "Category",
            "location": "Location",
        }
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)


def render_ai_matching(complaints_df, model):
    st.subheader("AI Complaint Matching")
    st.write(
        "Compare a complaint description against existing complaints using the pretrained "
        "`all-MiniLM-L6-v2` Sentence Transformer model and cosine similarity."
    )

    if complaints_df.empty:
        st.info(
            "No complaints in the database yet. Load sample data from the Dashboard or submit a complaint first."
        )
        return

    mode = st.radio(
        "Choose input method:",
        ["Enter a new description", "Select an existing complaint"],
        horizontal=True,
    )

    threshold_pct = st.slider(
        "Minimum Similarity Threshold (%)",
        min_value=20,
        max_value=90,
        value=int(DEFAULT_SIMILARITY_THRESHOLD * 100),
        step=5,
    )
    threshold = threshold_pct / 100.0

    query_text = ""
    exclude_id = None

    if mode == "Enter a new description":
        query_text = st.text_area(
            "Enter complaint description to match:",
            placeholder="e.g., Ceiling fans have stopped functioning in the lecture hall.",
            height=100,
        )
    else:
        options = {
            f"{row['complaint_id']} - {row['title']}": row
            for _, row in complaints_df.iterrows()
        }
        selected_label = st.selectbox("Select a complaint:", list(options.keys()))
        selected_row = options[selected_label]
        query_text = selected_row["description"]
        exclude_id = selected_row["complaint_id"]
        st.caption(f"Selected Description: {query_text}")

    if st.button("Find Similar Complaints", type="primary"):
        if not query_text.strip():
            st.warning("Please enter a complaint description.")
            return

        matches = find_similar_complaints(
            query_text=query_text,
            complaints_df=complaints_df,
            model=model,
            threshold=threshold,
            exclude_complaint_id=exclude_id,
        )

        if not matches:
            st.info(
                f"No complaints matched with similarity >= {threshold_pct}%."
            )
            return

        st.success(f"Found {len(matches)} similar complaint(s):")
        for match in matches:
            st.markdown(
                f"""
                <div class="info-card">
                    <span class="sim-badge">{match['similarity_percent']}% Similar</span>
                    <strong> {match['complaint_id']} - {match['title']}</strong><br>
                    <span>{match['description']}</span><br>
                    <small>Category: {match['category']} | Location: {match['location']}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_complaint_grouping(complaints_df, model):
    st.subheader("Complaint Grouping")
    st.write(
        "Automatically groups complaints that describe the same underlying problem, "
        "even when worded differently."
    )

    if complaints_df.empty:
        st.info(
            "No complaints available to group. Load sample data from the Dashboard or submit complaints first."
        )
        return

    threshold_pct = st.slider(
        "Grouping Similarity Threshold (%)",
        min_value=20,
        max_value=90,
        value=int(DEFAULT_SIMILARITY_THRESHOLD * 100),
        step=5,
        key="grouping_threshold",
    )

    groups = group_similar_complaints(
        complaints_df, model, threshold=threshold_pct / 100.0
    )

    st.write(f"**Total Groups Found:** {len(groups)}")

    for group in groups:
        with st.expander(
            f"{group['group_name']} ({group['count']} complaint{'s' if group['count'] != 1 else ''})",
            expanded=True,
        ):
            for item in group["complaints"]:
                st.markdown(
                    f"- **{item['complaint_id']} ({item['title']})**: {item['description']} "
                    f"*[{item['category']} | {item['location']}]*"
                )


def main():
    init_database()
    render_header()

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        [
            "Dashboard",
            "Submit Complaint",
            "View Complaints",
            "AI Complaint Matching",
            "Complaint Grouping",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.caption("AI Model: `all-MiniLM-L6-v2`")
    st.sidebar.caption("SWYNEX Technologies - Task 2")

    complaints_df = load_complaints()
    model = get_model()

    if page == "Dashboard":
        render_dashboard(complaints_df, model)
    elif page == "Submit Complaint":
        render_submit_complaint(complaints_df, model)
    elif page == "View Complaints":
        render_view_complaints(complaints_df)
    elif page == "AI Complaint Matching":
        render_ai_matching(complaints_df, model)
    elif page == "Complaint Grouping":
        render_complaint_grouping(complaints_df, model)


if __name__ == "__main__":
    main()
