# Librivo

College Library Book Finder & Circulation System built with Streamlit.

## Features
- **Student View:** Hybrid semantic (`all-mpnet-base-v2`) + TF-IDF + typo-tolerant search, key topics, and hold/reservation placement.
- **Borrow a Book:** Self-service checkout desk with barcode input, loan tracking, renewals, and returns.
- **Hidden Gems:** Discovery of overlooked high-value textbooks (bottom 25% borrow count).
- **Librarian View:** Collection analytics, catalog audit, acquisition gaps, active holds, and live circulation monitoring.

## Free Public Hosting (Streamlit Community Cloud)
1. Push or upload all files in this folder to a **public GitHub repository**.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app** -> choose your repository, branch `main`, and main file `app.py`.
4. (Optional) Under **Advanced settings**, choose Python `3.12`.
5. Click **Deploy** — you'll get a free public `*.streamlit.app` link anyone can open.

> Note: `circulation.db` is created automatically at runtime on free ephemeral storage, so loans/holds reset when the app sleeps or redeploys.
