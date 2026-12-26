# Librivo

A college library book finder and circulation app built with Streamlit.

Try it here: [https://librivo.streamlit.app/](https://librivo.streamlit.app/)

## What it does
- **Book Search (Student View):** Search books by topic, title, author, or rough idea — combines keyword search (TF-IDF), semantic matching (`all-mpnet-base-v2`), and typo tolerance. You can also see key topics and place holds on books that are currently checked out.
- **Borrow & Return Desk:** Self-service checkout with barcode input (USB scanner or webcam), loan limits, due-date tracking, renewals, and returns.
- **Hidden Gems:** Surfaces good textbooks that don't get borrowed often so they're easier to discover.
- **Librarian View:** Collection stats, catalog audit checks, common search gaps, active holds, and live loan tracking.

## Running locally
```bash
git clone https://github.com/Balavignesh-TN/Library-Book-Recommender.git
cd Library-Book-Recommender
pip install -r requirements.txt
streamlit run app.py
```

*Note: Loan and hold records are stored in a local SQLite database (`circulation.db`), which resets on the live demo whenever the free server restarts or goes to sleep.*
