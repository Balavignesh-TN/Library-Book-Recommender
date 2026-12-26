# app.py
"""
================================================================================
COLLEGE LIBRARY BOOK FINDER & CIRCULATION SYSTEM (UNIFIED SINGLE FILE)
================================================================================
A self-contained Streamlit web application providing:
  1. Student View: Hybrid semantic (mpnet) + TF-IDF + typo-tolerant book search.
  2. Borrow a Book: Barcode scanner (USB & webcam) self-service checkout desk.
  3. Hidden Gems: Discovery of high-quality overlooked textbooks (bottom 25% borrows).
  4. Librarian View: Visual collection analytics (Pie/Bar/Table), catalog audit,
     search demand acquisition gaps, and live circulation monitoring.
================================================================================
"""

# ==============================================================================
# SECTION 1: IMPORTS & PRECOMPILED REGEX
# ==============================================================================
import os
import sys
import json
import html
import hashlib
import sqlite3
import re
from datetime import datetime, timedelta
from functools import lru_cache

import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import torch

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import rapidfuzz.fuzz as fuzz
from sentence_transformers import SentenceTransformer

# Pre-compiled regex patterns to avoid repeated compilation in hot loops
WORD_RE = re.compile(r"\w+")
AUTHOR_SPLIT_RE = re.compile(r",|\band\b|&|;")
HONORIFIC_RE = re.compile(r"^(?:Dr\.|Prof\.|Mr\.|Mrs\.|Ms\.)\s+", flags=re.IGNORECASE)
BRACKET_RE = re.compile(r"\(.*?\)|\[.*?\]")
ORDINAL_ED_RE = re.compile(
    r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+(?:st|nd|rd|th)?)\s+edition\b",
    flags=re.IGNORECASE,
)
EDITION_WORD_RE = re.compile(r"\bedition\b", flags=re.IGNORECASE)
VOLUME_FULL_RE = re.compile(r"\bvolume\s+\d+(?:\s*(?:&|and)\s*\d+)?\b", flags=re.IGNORECASE)
VOL_SHORT_RE = re.compile(r"\bvol\.?\s*\d+\b", flags=re.IGNORECASE)
PUNCT_SPACE_RE = re.compile(r"[-–—:;,.]")
MULTI_SPACE_RE = re.compile(r"\s+")


# ==============================================================================
# SECTION 2: CIRCULATION & SQLITE DATABASE BACKEND
# ==============================================================================
DB_PATH = "circulation.db"
STUDENTS_CSV = "students.csv"
CATALOG_IDS_CSV = "catalog_ids.csv"

# Track initialized DB paths in-process to avoid redundant DDL queries on every call
_INITIALIZED_DBS: set[str] = set()


def get_db_path(db_path=None):
    if db_path:
        return db_path
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_dir, DB_PATH)


def init_db(db_path=None):
    """Initializes the SQLite loans table and indexes if they do not already exist."""
    path = get_db_path(db_path)
    abs_path = os.path.abspath(path)
    if (path in _INITIALIZED_DBS or abs_path in _INITIALIZED_DBS) and os.path.exists(abs_path) and os.path.getsize(abs_path) > 0:
        _INITIALIZED_DBS.add(path)
        _INITIALIZED_DBS.add(abs_path)
        return True
    try:
        conn = sqlite3.connect(abs_path)
        try:
            cursor = conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA synchronous=NORMAL;")
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS loans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT NOT NULL,
                    book_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    borrowed_at TEXT NOT NULL,
                    due_at TEXT NOT NULL,
                    source TEXT NOT NULL
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_loans_student_id ON loans(student_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_loans_book_id ON loans(book_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_loans_borrowed_at ON loans(borrowed_at);")

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS feedbacks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT,
                    student_name TEXT,
                    category TEXT NOT NULL,
                    message TEXT NOT NULL,
                    submitted_at TEXT NOT NULL,
                    status TEXT DEFAULT 'New'
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_feedbacks_submitted_at ON feedbacks(submitted_at);")

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS holds (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    book_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    student_id TEXT NOT NULL,
                    student_name TEXT NOT NULL,
                    placed_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Waiting',
                    notified_at TEXT
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_holds_book_status ON holds(book_id, status);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_holds_student_status ON holds(student_id, status);")
            conn.commit()
        finally:
            conn.close()
        _INITIALIZED_DBS.add(path)
        _INITIALIZED_DBS.add(abs_path)
        return True
    except Exception as e:
        print(f"Database init error: {e}")
        return False


def get_db_connection(db_path=None, row_factory=False):
    """Provides an optimized, high-throughput SQLite connection with WAL, memory cache, and memory mapping."""
    path = get_db_path(db_path)
    init_db(path)
    conn = sqlite3.connect(path, timeout=10.0)
    if row_factory:
        conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA cache_size = -32000;")
    conn.execute("PRAGMA temp_store = MEMORY;")
    conn.execute("PRAGMA mmap_size = 268435456;")
    return conn


_STUDENTS_CACHE: dict[str, tuple[float, dict[str, str]]] = {}


@st.cache_data(show_spinner=False)
def _load_students_cached(filepath: str, mtime: float) -> dict[str, str]:
    df = pd.read_csv(filepath)
    return dict(zip(df["student_id"].str.strip().str.lower(), df["display_name"].str.strip()))


def load_students(filepath=None) -> dict[str, str]:
    """Loads valid registered demo students from students.csv (fast memory cache & mtime verified)."""
    if filepath is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        filepath = os.path.join(base_dir, STUDENTS_CSV)
    try:
        if not os.path.exists(filepath):
            return {}
        mtime = os.path.getmtime(filepath)
        cached = _STUDENTS_CACHE.get(filepath)
        if cached and cached[0] == mtime:
            return cached[1]
        data = _load_students_cached(filepath, mtime)
        _STUDENTS_CACHE[filepath] = (mtime, data)
        return data
    except Exception as e:
        print(f"Error loading students.csv: {e}")
        return {}


_CATALOG_CACHE: dict[str, tuple[float, dict[str, str]]] = {}


@st.cache_data(show_spinner=False)
def _load_catalog_ids_cached(filepath: str, mtime: float) -> dict[str, str]:
    df = pd.read_csv(filepath)
    return dict(zip(df["book_id"].str.strip().str.upper(), df["title"].str.strip()))


def load_catalog_ids(filepath=None) -> dict[str, str]:
    """Loads catalog book IDs mapping: {book_id: title} (fast memory cache & mtime verified)."""
    if filepath is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        filepath = os.path.join(base_dir, CATALOG_IDS_CSV)
    try:
        if not os.path.exists(filepath):
            return {}
        mtime = os.path.getmtime(filepath)
        cached = _CATALOG_CACHE.get(filepath)
        if cached and cached[0] == mtime:
            return cached[1]
        data = _load_catalog_ids_cached(filepath, mtime)
        _CATALOG_CACHE[filepath] = (mtime, data)
        return data
    except Exception as e:
        print(f"Error loading catalog_ids.csv: {e}")
        return {}


@st.cache_data(show_spinner=False)
def get_catalog_mappings(filepath=None):
    """Loads catalog book IDs mapping and reverse mapping once, fully cached."""
    c_ids = load_catalog_ids(filepath)
    t_to_bid = {t: bid for bid, t in c_ids.items()}
    return c_ids, t_to_bid


def borrow_book(student_id: str, book_id: str, source: str = "typed", db_path=None):
    """
    Attempts to borrow a book for a student under the following validation rules:
      1. Student ID must exist in students.csv.
      2. Book ID must exist in catalog_ids.csv.
      3. The book must not already be on loan.
      4. A student cannot borrow more than 3 books (4th active loan rejected).
    Returns (success: bool, message: str, loan_record: dict | None)
    """
    sid = str(student_id).strip().lower()
    bid = str(book_id).strip().upper()
    src = str(source).strip().lower()
    if src not in ("scan", "typed", "seeded"):
        src = "typed"

    # 1. Student ID validation
    students = load_students()
    if sid not in students:
        return False, f"Invalid Student ID '{student_id}'. Please use a registered ID (student01 to student05).", None

    # 2. Book ID validation
    catalog = load_catalog_ids()
    if bid not in catalog:
        return False, f"Unknown Book ID '{book_id}'. Valid IDs range from BK001 to BK085.", None

    book_title = catalog[bid]
    student_name = students[sid]
    path = get_db_path(db_path)

    try:
        conn = get_db_connection(path)
        try:
            cursor = conn.cursor()

            # 3. Already on loan check (indexed by idx_loans_book_id)
            cursor.execute("SELECT id, student_id, borrowed_at FROM loans WHERE book_id = ? LIMIT 1", (bid,))
            if cursor.fetchone():
                return False, f"Book {bid} ('{book_title}') is already on loan and cannot be borrowed again.", None

            # Check if book is reserved for pickup by another student
            cursor.execute("""
                SELECT student_id, student_name FROM holds
                WHERE book_id = ? AND status = 'Ready for Pickup'
                ORDER BY id ASC LIMIT 1
            """, (bid,))
            reserved_for = cursor.fetchone()
            if reserved_for and reserved_for[0] != sid:
                return False, f"Book {bid} ('{book_title}') is currently held on reservation for {reserved_for[1]} ({reserved_for[0]}).", None

            # 4. Max 3 active loans limit (indexed by idx_loans_student_id)
            cursor.execute("SELECT COUNT(*) FROM loans WHERE student_id = ?", (sid,))
            active_count = cursor.fetchone()[0]
            if active_count >= 3:
                return (
                    False,
                    f"Borrow limit reached: {student_name} ({sid}) already has 3 active loans. A 4th loan cannot be issued.",
                    None,
                )

            # Create new loan record (14 days loan period)
            now = datetime.now()
            borrowed_at = now.strftime("%Y-%m-%d %H:%M:%S")
            due_at = (now + timedelta(days=14)).strftime("%Y-%m-%d %H:%M:%S")

            cursor.execute(
                """
                INSERT INTO loans (student_id, book_id, title, borrowed_at, due_at, source)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (sid, bid, book_title, borrowed_at, due_at, src),
            )
            loan_id = cursor.lastrowid

            # Fulfill any active hold this student had on this book
            cursor.execute("""
                UPDATE holds
                SET status = 'Fulfilled'
                WHERE student_id = ? AND book_id = ? AND status IN ('Waiting', 'Ready for Pickup')
            """, (sid, bid))

            conn.commit()
        finally:
            conn.close()

        loan_record = {
            "id": loan_id,
            "student_id": sid,
            "student_name": student_name,
            "book_id": bid,
            "title": book_title,
            "borrowed_at": borrowed_at,
            "due_at": due_at,
            "source": src,
        }
        return True, f"Successfully checked out '{book_title}' ({bid}) to {student_name}!", loan_record

    except Exception as e:
        return False, f"Database operation failed: {e}", None


def get_student_loans(student_id: str, db_path=None) -> list[dict]:
    """Retrieves all active loans for a specific student using high-speed tuple indexing."""
    sid = str(student_id).strip().lower()
    try:
        conn = get_db_connection(db_path, row_factory=False)
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, student_id, book_id, title, borrowed_at, due_at, source FROM loans WHERE student_id = ? ORDER BY id DESC",
                (sid,),
            )
            return [
                {
                    "id": r[0],
                    "student_id": r[1],
                    "book_id": r[2],
                    "title": r[3],
                    "borrowed_at": r[4],
                    "due_at": r[5],
                    "source": r[6],
                }
                for r in cursor.fetchall()
            ]
        finally:
            conn.close()
    except Exception as e:
        print(f"Error fetching student loans: {e}")
        return []


def get_all_loans_and_lookup(db_path=None) -> tuple[list[dict], dict[str, dict]]:
    """Retrieves all loan records and an indexed dictionary by book_id in a single high-speed query."""
    try:
        conn = get_db_connection(db_path, row_factory=False)
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, student_id, book_id, title, borrowed_at, due_at, source FROM loans ORDER BY id DESC"
            )
            all_loans = []
            loans_by_bid = {}
            for r in cursor.fetchall():
                loan = {
                    "id": r[0],
                    "student_id": r[1],
                    "book_id": r[2],
                    "title": r[3],
                    "borrowed_at": r[4],
                    "due_at": r[5],
                    "source": r[6],
                }
                all_loans.append(loan)
                loans_by_bid[r[2]] = loan
            return all_loans, loans_by_bid
        finally:
            conn.close()
    except Exception as e:
        print(f"Error fetching all loans and lookup: {e}")
        return [], {}


def get_all_loans(db_path=None) -> list[dict]:
    """Retrieves all loan records from the circulation database."""
    loans, _ = get_all_loans_and_lookup(db_path)
    return loans


def get_circulation_stats(db_path=None):
    """Computes real-time circulation metrics for the Librarian View."""
    students = load_students()
    try:
        conn = get_db_connection(db_path, row_factory=True)
        try:
            cursor = conn.cursor()

            today_prefix = datetime.now().strftime("%Y-%m-%d") + "%"
            cursor.execute(
                """
                SELECT
                    COUNT(*) AS total_loans,
                    COALESCE(SUM(CASE WHEN borrowed_at LIKE ? THEN 1 ELSE 0 END), 0) AS borrowed_today
                FROM loans
                """,
                (today_prefix,),
            )
            summary_row = cursor.fetchone()
            total_loans = int(summary_row["total_loans"]) if summary_row else 0
            borrowed_today = int(summary_row["borrowed_today"]) if summary_row else 0

            # Loans per student
            cursor.execute(
                "SELECT student_id, COUNT(*) as loan_count FROM loans GROUP BY student_id ORDER BY loan_count DESC"
            )
            per_student = [
                {
                    "Student ID": r["student_id"],
                    "Student Name": students.get(r["student_id"], r["student_id"]),
                    "Active Loans": r["loan_count"],
                }
                for r in cursor.fetchall()
            ]

            # Most borrowed books
            cursor.execute(
                "SELECT book_id, title, COUNT(*) as borrow_count FROM loans GROUP BY book_id, title ORDER BY borrow_count DESC, book_id ASC LIMIT 5"
            )
            most_borrowed = [
                {"Book ID": r["book_id"], "Book Title": r["title"], "Loans": r["borrow_count"]}
                for r in cursor.fetchall()
            ]
        finally:
            conn.close()

        return {
            "total_loans": total_loans,
            "borrowed_today": borrowed_today,
            "loans_per_student": (
                pd.DataFrame(per_student)
                if per_student
                else pd.DataFrame(columns=["Student ID", "Student Name", "Active Loans"])
            ),
            "most_borrowed_books": (
                pd.DataFrame(most_borrowed)
                if most_borrowed
                else pd.DataFrame(columns=["Book ID", "Book Title", "Loans"])
            ),
        }
    except Exception as e:
        print(f"Error calculating circulation stats: {e}")
        return {
            "total_loans": 0,
            "borrowed_today": 0,
            "loans_per_student": pd.DataFrame(columns=["Student ID", "Student Name", "Active Loans"]),
            "most_borrowed_books": pd.DataFrame(columns=["Book ID", "Book Title", "Loans"]),
        }


def seed_demo_loans(db_path=None):
    """
    Inserts a realistic scripted set of demo loans for student01 to student05:
      - 1 to 2 books each (total 8 loans across 5 students)
      - Distinct academic subjects
      - Includes 3 qualifying Hidden Gem books (BK014, BK020, BK024)
      - Spread across the last 3 days
      - source="seeded"
    """
    path = get_db_path(db_path)
    catalog = load_catalog_ids()
    students = load_students()

    scripted = [
        ("student01", "BK001", 3),  # Database System Concepts
        ("student01", "BK014", 2),  # Hidden Gem: Mechanical
        ("student02", "BK005", 2),  # Algorithms
        ("student03", "BK020", 1),  # Hidden Gem: Civil
        ("student03", "BK009", 1),  # Electrical
        ("student04", "BK012", 0),  # Electronics (Borrowed today)
        ("student05", "BK024", 1),  # Hidden Gem: Math
        ("student05", "BK030", 0),  # Physics (Borrowed today)
    ]

    try:
        now = datetime.now()
        rows_to_insert = []
        for sid, bid, days_ago in scripted:
            if bid in catalog and sid in students:
                title = catalog[bid]
                loan_time = now - timedelta(days=days_ago, hours=days_ago * 2)
                borrowed_at = loan_time.strftime("%Y-%m-%d %H:%M:%S")
                due_at = (loan_time + timedelta(days=14)).strftime("%Y-%m-%d %H:%M:%S")
                rows_to_insert.append((sid, bid, title, borrowed_at, due_at, "seeded"))

        conn = get_db_connection(path)
        try:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM loans")
            cursor.executemany(
                """
                INSERT INTO loans (student_id, book_id, title, borrowed_at, due_at, source)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )
            conn.commit()
        finally:
            conn.close()

        inserted = len(rows_to_insert)
        return True, f"Successfully seeded {inserted} demo loans for 5 students.", inserted
    except Exception as e:
        return False, f"Seeding demo loans failed: {e}", 0


def clear_demo_loans(db_path=None):
    """Clears all records from the loans and holds tables."""
    path = get_db_path(db_path)
    try:
        conn = get_db_connection(path)
        try:
            conn.execute("DELETE FROM loans")
            conn.execute("DELETE FROM holds")
            conn.commit()
        finally:
            conn.close()
        return True, "All circulation loans and holds have been cleared."
    except Exception as e:
        return False, f"Failed to clear loans and holds: {e}"


def return_book(loan_id: int | None = None, book_id: str | None = None, db_path=None):
    """
    Removes an active loan record from circulation.db when a book is returned.
    Matches by loan_id (if provided) or by book_id (normalized uppercase).
    Returns (success: bool, message: str, returned_record: dict | None)
    """
    if loan_id is None and not book_id:
        return False, "Neither loan_id nor book_id was provided.", None

    path = get_db_path(db_path)

    try:
        conn = get_db_connection(path, row_factory=True)
        try:
            cursor = conn.cursor()
            if loan_id is not None:
                cursor.execute("SELECT * FROM loans WHERE id = ? LIMIT 1", (int(loan_id),))
            else:
                bid = str(book_id).strip().upper()
                cursor.execute("SELECT * FROM loans WHERE book_id = ? LIMIT 1", (bid,))

            row = cursor.fetchone()
            if not row:
                identifier = f"Loan ID #{loan_id}" if loan_id is not None else f"Book ID '{book_id}'"
                return False, f"No active loan found for {identifier}.", None

            loan_record = dict(row)
            cursor.execute("DELETE FROM loans WHERE id = ?", (loan_record["id"],))

            # Check if there is a waiting reservation hold on this book
            cursor.execute("""
                SELECT id, student_id, student_name FROM holds
                WHERE book_id = ? AND status = 'Waiting'
                ORDER BY id ASC LIMIT 1
            """, (loan_record["book_id"],))
            waiting_hold = cursor.fetchone()
            hold_notif = ""
            if waiting_hold:
                h_id = waiting_hold["id"]
                h_sid = waiting_hold["student_id"]
                h_sname = waiting_hold["student_name"]
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                cursor.execute("""
                    UPDATE holds
                    SET status = 'Ready for Pickup', notified_at = ?
                    WHERE id = ?
                """, (now_str, h_id))
                hold_notif = f" (Reserved for pickup by {h_sname} [{h_sid}])"

            conn.commit()
        finally:
            conn.close()

        return True, f"Successfully returned '{loan_record['title']}' ({loan_record['book_id']})!{hold_notif}", loan_record
    except Exception as e:
        return False, f"Failed to return book: {e}", None


def renew_book_loan(loan_id: int, extension_days: int = 7, db_path=None):
    """
    Extends the due_at date of an active loan by extension_days (default 7 days).
    Returns (success: bool, message: str, new_due_at: str).
    """
    path = get_db_path(db_path)
    try:
        conn = get_db_connection(path)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT id, due_at, title FROM loans WHERE id = ? LIMIT 1;", (int(loan_id),))
            row = cursor.fetchone()
            if not row:
                return False, f"Loan #{loan_id} not found.", ""

            curr_due_str = row[1]
            try:
                curr_dt = datetime.strptime(curr_due_str, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                curr_dt = datetime.strptime(curr_due_str.split()[0], "%Y-%m-%d")

            new_dt = curr_dt + timedelta(days=extension_days)
            new_due_str = new_dt.strftime("%Y-%m-%d %H:%M:%S")

            cursor.execute("UPDATE loans SET due_at = ? WHERE id = ?;", (new_due_str, int(loan_id)))
            conn.commit()
            return True, f"Loan for '{row[2]}' extended by {extension_days} days (Due: {new_dt.strftime('%b %d, %Y')}).", new_due_str
        finally:
            conn.close()
    except Exception as e:
        return False, f"Error renewing loan: {e}", ""


def place_hold(student_id: str, book_id: str, db_path=None) -> tuple[bool, str, dict | None]:
    """
    Places a reservation hold on a book that is currently on loan.
    Validation:
      1. Student ID must be valid in students.csv.
      2. Book ID must be valid in catalog_ids.csv.
      3. Book MUST currently be on loan.
      4. Student cannot already have an active hold on this book.
      5. Student cannot have more than 3 active holds.
    Returns (success: bool, message: str, hold_record: dict | None)
    """
    sid = str(student_id).strip().lower()
    bid = str(book_id).strip().upper()

    students = load_students()
    if sid not in students:
        return False, f"Invalid Student ID '{student_id}'. Please use a registered ID (student01 to student05).", None

    catalog = load_catalog_ids()
    if bid not in catalog:
        return False, f"Unknown Book ID '{book_id}'.", None

    book_title = catalog[bid]
    student_name = students[sid]
    path = get_db_path(db_path)

    try:
        conn = get_db_connection(path, row_factory=True)
        try:
            cursor = conn.cursor()

            # Must be currently on loan
            cursor.execute("SELECT id, due_at FROM loans WHERE book_id = ? LIMIT 1", (bid,))
            loan_row = cursor.fetchone()
            if not loan_row:
                return False, f"'{book_title}' ({bid}) is currently available on the shelf. You can borrow it directly without a hold.", None

            # Student cannot already have an active hold on this book
            cursor.execute("""
                SELECT id, status FROM holds
                WHERE student_id = ? AND book_id = ? AND status IN ('Waiting', 'Ready for Pickup')
                LIMIT 1
            """, (sid, bid))
            if cursor.fetchone():
                return False, f"You already have an active reservation hold on '{book_title}' ({bid}).", None

            # Maximum 3 active holds
            cursor.execute("""
                SELECT COUNT(*) FROM holds
                WHERE student_id = ? AND status IN ('Waiting', 'Ready for Pickup')
            """, (sid,))
            active_holds_count = cursor.fetchone()[0]
            if active_holds_count >= 3:
                return False, "Reservation limit reached: You can have a maximum of 3 active holds at a time.", None

            # Queue position
            cursor.execute("""
                SELECT COUNT(*) FROM holds
                WHERE book_id = ? AND status = 'Waiting'
            """, (bid,))
            queue_pos = cursor.fetchone()[0] + 1

            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cursor.execute("""
                INSERT INTO holds (book_id, title, student_id, student_name, placed_at, status)
                VALUES (?, ?, ?, ?, ?, 'Waiting')
            """, (bid, book_title, sid, student_name, now_str))
            hold_id = cursor.lastrowid
            conn.commit()

            hold_record = {
                "id": hold_id,
                "book_id": bid,
                "title": book_title,
                "student_id": sid,
                "student_name": student_name,
                "placed_at": now_str,
                "status": "Waiting",
                "queue_position": queue_pos,
            }
            return True, f"Reservation hold placed on '{book_title}' ({bid})! You are #{queue_pos} in the waiting queue.", hold_record
        finally:
            conn.close()
    except Exception as e:
        return False, f"Failed to place hold: {e}", None


def cancel_hold(hold_id: int, student_id: str | None = None, db_path=None) -> tuple[bool, str]:
    """Cancels an active reservation hold."""
    path = get_db_path(db_path)
    try:
        conn = get_db_connection(path)
        try:
            cursor = conn.cursor()
            if student_id:
                sid = str(student_id).strip().lower()
                cursor.execute(
                    "UPDATE holds SET status = 'Cancelled' WHERE id = ? AND student_id = ? AND status IN ('Waiting', 'Ready for Pickup')",
                    (int(hold_id), sid),
                )
            else:
                cursor.execute(
                    "UPDATE holds SET status = 'Cancelled' WHERE id = ? AND status IN ('Waiting', 'Ready for Pickup')",
                    (int(hold_id),),
                )
            conn.commit()
            if cursor.rowcount > 0:
                return True, "Reservation hold cancelled successfully."
            return False, "Hold record not found or already cancelled/fulfilled."
        finally:
            conn.close()
    except Exception as e:
        return False, f"Error cancelling hold: {e}"


def get_student_holds_and_lookup(student_id: str, db_path=None) -> tuple[list[dict], dict[str, dict]]:
    """Retrieves all active reservation holds for a student and an indexed dictionary by book_id."""
    sid = str(student_id).strip().lower()
    if not sid:
        return [], {}
    try:
        conn = get_db_connection(db_path, row_factory=False)
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, book_id, title, student_id, student_name, placed_at, status, notified_at
                FROM holds
                WHERE student_id = ? AND status IN ('Waiting', 'Ready for Pickup')
                ORDER BY CASE status WHEN 'Ready for Pickup' THEN 1 ELSE 2 END, id ASC
            """, (sid,))
            holds_list = []
            holds_by_bid = {}
            for r in cursor.fetchall():
                hold = {
                    "id": r[0],
                    "book_id": r[1],
                    "title": r[2],
                    "student_id": r[3],
                    "student_name": r[4],
                    "placed_at": r[5],
                    "status": r[6],
                    "notified_at": r[7],
                }
                holds_list.append(hold)
                holds_by_bid[r[1]] = hold
            return holds_list, holds_by_bid
        finally:
            conn.close()
    except Exception as e:
        print(f"Error fetching student holds and lookup: {e}")
        return [], {}


def get_student_holds(student_id: str, db_path=None) -> list[dict]:
    """Retrieves all active reservation holds for a student."""
    holds, _ = get_student_holds_and_lookup(student_id, db_path)
    return holds


def get_student_ready_holds(student_id: str, db_path=None) -> list[dict]:
    """Retrieves holds that are currently ready for pickup for a student."""
    sid = str(student_id).strip().lower()
    try:
        conn = get_db_connection(db_path, row_factory=False)
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, book_id, title, student_id, student_name, placed_at, status, notified_at
                FROM holds
                WHERE student_id = ? AND status = 'Ready for Pickup'
                ORDER BY id ASC
            """, (sid,))
            return [
                {
                    "id": r[0],
                    "book_id": r[1],
                    "title": r[2],
                    "student_id": r[3],
                    "student_name": r[4],
                    "placed_at": r[5],
                    "status": r[6],
                    "notified_at": r[7],
                }
                for r in cursor.fetchall()
            ]
        finally:
            conn.close()
    except Exception as e:
        print(f"Error fetching ready holds: {e}")
        return []


def get_all_active_holds(db_path=None) -> list[dict]:
    """Retrieves all active reservation holds in the library for staff review."""
    try:
        conn = get_db_connection(db_path, row_factory=False)
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, book_id, title, student_id, student_name, placed_at, status, notified_at
                FROM holds
                WHERE status IN ('Waiting', 'Ready for Pickup')
                ORDER BY id DESC
            """)
            return [
                {
                    "id": r[0],
                    "book_id": r[1],
                    "title": r[2],
                    "student_id": r[3],
                    "student_name": r[4],
                    "placed_at": r[5],
                    "status": r[6],
                    "notified_at": r[7],
                }
                for r in cursor.fetchall()
            ]
        finally:
            conn.close()
    except Exception as e:
        print(f"Error fetching all holds: {e}")
        return []


def decode_barcode_image(image_bytes_or_file):
    """
    Decodes a barcode from an uploaded or camera image using zxing-cpp or pyzbar.
    Never crashes; returns None if library is missing or no barcode detected.
    """
    try:
        from PIL import Image

        img = Image.open(image_bytes_or_file)

        # Try zxing-cpp
        try:
            import zxingcpp

            results = zxingcpp.read_barcodes(img)
            if results:
                for r in results:
                    text = r.text.strip().upper()
                    if text.startswith("BK") or len(text) >= 5:
                        return text
                return results[0].text.strip().upper()
        except ImportError:
            pass

        # Try pyzbar fallback
        try:
            import pyzbar.pyzbar as pyzbar

            decoded = pyzbar.decode(img)
            if decoded:
                for d in decoded:
                    text = d.data.decode("utf-8").strip().upper()
                    if text.startswith("BK") or len(text) >= 5:
                        return text
                return decoded[0].data.decode("utf-8").strip().upper()
        except ImportError:
            pass

        return None
    except Exception as e:
        print(f"Barcode decode exception: {e}")
        return None


def submit_feedback(category: str, message: str, student_id: str = "", student_name: str = "", db_path=None) -> tuple[bool, str]:
    """Records student feedback persistently into SQLite database."""
    if not message or not message.strip():
        return False, "Feedback message cannot be empty."
    path = get_db_path(db_path)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sid = (student_id or "").strip() or "Anonymous"
    sname = (student_name or "").strip() or "Patron / Student"
    cat = (category or "").strip() or "General Feedback"
    msg = message.strip()
    try:
        conn = get_db_connection(path)
        try:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO feedbacks (student_id, student_name, category, message, submitted_at, status) VALUES (?, ?, ?, ?, ?, ?);",
                (sid, sname, cat, msg, now_str, "New"),
            )
            conn.commit()
            return True, "Feedback recorded successfully."
        finally:
            conn.close()
    except Exception as e:
        return False, f"Failed to record feedback: {e}"


def get_all_feedbacks(db_path=None) -> list[dict]:
    """Retrieves all student feedbacks ordered newest first."""
    try:
        conn = get_db_connection(db_path, row_factory=False)
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, student_id, student_name, category, message, submitted_at, status FROM feedbacks ORDER BY id DESC;"
            )
            return [
                {
                    "id": r[0],
                    "student_id": r[1],
                    "student_name": r[2],
                    "category": r[3],
                    "message": r[4],
                    "submitted_at": r[5],
                    "status": r[6],
                }
                for r in cursor.fetchall()
            ]
        finally:
            conn.close()
    except Exception as e:
        print(f"Error fetching feedbacks: {e}")
        return []


def delete_feedback(feedback_id: int, db_path=None) -> bool:
    """Deletes a specific student feedback record from SQLite."""
    try:
        conn = get_db_connection(db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM feedbacks WHERE id = ?;", (feedback_id,))
            conn.commit()
            return True
        finally:
            conn.close()
    except Exception:
        return False


def clear_all_feedbacks(db_path=None) -> bool:
    """Clears all student feedback records from SQLite."""
    try:
        conn = get_db_connection(db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM feedbacks;")
            conn.commit()
            return True
        finally:
            conn.close()
    except Exception:
        return False


# ==============================================================================
# SECTION 3: CATALOG DATA & COVERS
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_books_data(csv_path="books.csv"):
    if not os.path.exists(csv_path):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        alt_path = os.path.join(base_dir, csv_path)
        if os.path.exists(alt_path):
            csv_path = alt_path

    df = pd.read_csv(csv_path)
    df["title"] = df["title"].fillna("")
    df["author"] = df["author"].fillna("")
    df["subject"] = df["subject"].fillna("")
    df["description"] = df["description"].fillna("")
    df["combined_text"] = (
        df["title"] + " " + df["author"] + " " + df["subject"] + " " + df["description"]
    )
    return df


@st.cache_data(show_spinner=False)
def get_book_metadata_lookup(csv_path="books.csv") -> dict[str, dict]:
    """O(1) dictionary lookup by book title to eliminate DataFrame filtering in UI loops."""
    df = load_books_data(csv_path)
    return {
        t: {"author": a, "subject": s, "description": d}
        for t, a, s, d in zip(df["title"], df["author"], df["subject"], df["description"])
    }


@st.cache_data(show_spinner=False)
def load_covers(covers_path="covers.json"):
    """Loads pre-fetched Open Library cover IDs mapping: {title: cover_id or None}."""
    if not os.path.exists(covers_path):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        alt_path = os.path.join(base_dir, covers_path)
        if os.path.exists(alt_path):
            covers_path = alt_path
        else:
            return {}
    try:
        with open(covers_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


@lru_cache(maxsize=512)
def get_cover_url(cover_id):
    """Builds Open Library image URL, or returns None if missing."""
    if cover_id is not None and not pd.isna(cover_id):
        try:
            cid = int(cover_id)
            return f"https://covers.openlibrary.org/b/id/{cid}-M.jpg?default=false"
        except (ValueError, TypeError):
            return None
    return None


@lru_cache(maxsize=512)
def render_cover_html(cover_id, title, width=80, height=116):
    """Renders HTML snippet with automatic fallback to placeholder if offline/missing (Phosphor Dark theme)."""
    escaped_title = html.escape(str(title))
    url = get_cover_url(cover_id)

    placeholder_html = (
        f'<div style="width: {width}px; height: {height}px; border-radius: 6px; '
        f'background: linear-gradient(145deg, #1C221F 0%, #161A18 100%); '
        f'display: flex; flex-direction: column; align-items: center; justify-content: center; '
        f'border: 1px solid #262E2A; border-left: 3.5px solid #D94E28; box-shadow: 0 2px 6px rgba(0,0,0,0.4); text-align: center; padding: 4px; box-sizing: border-box;">'
        f'<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#D94E28" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" style="display:block; margin: 0 auto;"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"></path><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"></path></svg>'
        f'<span style="font-size: 9.5px; color: #76857C; font-family: \'Plus Jakarta Sans\', sans-serif; font-weight: 500; margin-top: 5px; line-height: 1.1;">No cover</span>'
        f'</div>'
    )

    if not url:
        return placeholder_html

    return (
        f'<div style="width: {width}px; height: {height}px; border-radius: 6px; overflow: hidden; '
        f'background: #161A18; border: 1px solid #262E2A; box-shadow: 0 2px 6px rgba(0,0,0,0.4); '
        f'display: flex; align-items: center; justify-content: center; position: relative; box-sizing: border-box;">'
        f'<img src="{url}" alt="{escaped_title}" loading="lazy" '
        f'style="width: 100%; height: 100%; object-fit: cover; display: block;" '
        f'onerror="this.style.display=\'none\'; this.nextElementSibling.style.display=\'flex\';" />'
        f'<div style="display: none; width: 100%; height: 100%; '
        f'background: linear-gradient(145deg, #1C221F 0%, #161A18 100%); '
        f'flex-direction: column; align-items: center; justify-content: center; text-align: center; padding: 4px; box-sizing: border-box; border-left: 3.5px solid #D94E28;">'
        f'<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#D94E28" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" style="display:block; margin: 0 auto;"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"></path><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"></path></svg>'
        f'<span style="font-size: 9.5px; color: #76857C; font-family: \'Plus Jakarta Sans\', sans-serif; font-weight: 500; margin-top: 5px; line-height: 1.1;">No cover</span>'
        f'</div>'
        f'</div>'
    )


def compute_due_urgency(due_at_str: str) -> tuple[str, str, int]:
    """Computes days remaining and returns (badge_text, css_class, days_left). Zero emojis."""
    try:
        clean_str = str(due_at_str).split()[0]
        due_date = datetime.strptime(clean_str, "%Y-%m-%d").date()
        today = datetime.now().date()
        delta_days = (due_date - today).days

        if delta_days < 0:
            return f"Overdue by {-delta_days} day(s)", "badge-urgency-overdue", delta_days
        elif delta_days == 0:
            return "Due today", "badge-urgency-critical", delta_days
        elif delta_days <= 3:
            return f"Due in {delta_days} day(s)", "badge-urgency-warning", delta_days
        else:
            return f"{delta_days} days remaining", "badge-urgency-normal", delta_days
    except Exception:
        return "14 days remaining", "badge-urgency-normal", 14


TOPIC_RULES = [
    (r"database", ["Relational Algebra", "SQL Indexing", "Transactions & ACID", "Storage Engines"]),
    (r"algorithm|data structure", ["Divide & Conquer", "Dynamic Programming", "Graph Search", "Complexity Analysis"]),
    (r"network", ["TCP/IP Stack", "Routing Protocols", "Socket Programming", "Transport Layer"]),
    (r"operating system", ["Process Scheduling", "Virtual Memory", "Concurrency & Locks", "File Systems"]),
    (r"compiler", ["Lexical Analysis", "Context-Free Grammars", "Abstract Syntax Trees", "Code Optimization"]),
    (r"artificial intelligence|machine learning|pattern recognition", ["Supervised Learning", "Neural Architectures", "Heuristic Search", "Bayesian Inference"]),
    (r"clean code|clean coder|refactoring|design pattern", ["Refactoring Patterns", "Unit Testing & TDD", "SOLID Principles", "Object-Oriented Design"]),
    (r"microservice|distributed", ["Service Decomposition", "Event-Driven Messaging", "Data Consistency", "Distributed Tracing"]),
    (r"continuous delivery|devops", ["Deployment Pipelines", "Automated Testing", "Configuration as Code", "Release Management"]),
    (r"thermodynamics", ["First & Second Laws", "Entropy & Exergy", "Gas Power Cycles", "Vapor Compression"]),
    (r"heat|mass transfer", ["Conduction & Convection", "Radiation Networks", "Heat Exchangers", "Boundary Layer"]),
    (r"internal combustion|engine", ["Four-Stroke Cycles", "Fuel Injection", "Emissions Control", "Thermal Efficiency"]),
    (r"concrete", ["Flexural Design", "Shear & Torsion", "Limit State Method", "Prestressed Members"]),
    (r"mechanics of materials|strength", ["Stress-Strain Relations", "Beam Deflection", "Torsion", "Mohr Circle"]),
    (r"electrical engineering|circuits", ["AC/DC Network Theorems", "Kirchhoff Laws", "Transformers", "Three-Phase Systems"]),
    (r"microelectronic|electronic", ["MOSFET & BJT Amplifiers", "Operational Amplifiers", "Frequency Response", "IC Fabrication"]),
    (r"signal|systems", ["Fourier Transforms", "Laplace & Z-Transforms", "LTI Systems", "Sampling Theorem"]),
    (r"machinery|motor", ["Induction Motors", "Synchronous Generators", "Magnetic Circuits", "DC Drives"]),
    (r"mathematics|calculus|algebra", ["Differential Equations", "Linear Systems & Matrices", "Vector Calculus", "Numerical Methods"]),
    (r"aptitude", ["Quantitative Arithmetic", "Probability & Combinatorics", "Data Interpretation", "Logical Reasoning"]),
    (r"gate", ["Syllabus Review", "Previous Year Problems", "Core Theory", "Mock Test Strategy"]),
    (r"palaeontology|cambrian", ["Fossil Record", "Stratigraphic Dating", "Morphological Taxonomy", "Cambrian Radiation"]),
    (r"geodesy|sub-arctic", ["Geodetic Triangulation", "Polar Coordinate Systems", "Gravimetry", "Crustal Deformation"]),
]

TOPIC_RULES_COMPILED = [(re.compile(p, re.IGNORECASE), topics) for p, topics in TOPIC_RULES]


@lru_cache(maxsize=512)
def get_book_key_topics(title: str, subject: str = "", description: str = "") -> list[str]:
    """Extracts 3-4 concise editorial topic tags for a book without emojis (fast precompiled regex)."""
    t_str = title or ""
    for pattern_re, topics in TOPIC_RULES_COMPILED:
        if pattern_re.search(t_str):
            return topics
    comb_str = f"{subject} {description}"
    for pattern_re, topics in TOPIC_RULES_COMPILED:
        if pattern_re.search(comb_str):
            return topics
    return [subject or "Core Reading", "Theoretical Foundations", "Applied Problems", "Case Studies"]


@lru_cache(maxsize=512)
def render_key_topics_html(title: str, subject: str = "", description: str = "") -> str:
    """Renders sleek editorial key topics micro-tags."""
    topics = get_book_key_topics(title, subject, description)
    badges_html = " ".join(f'<span class="badge-topic">{html.escape(t)}</span>' for t in topics)
    return (
        f'<div class="topics-row">'
        f'<span class="topics-heading">Key Topics:</span> '
        f'{badges_html}'
        f'</div>'
    )


@st.cache_data(show_spinner=False)
def get_demo_borrowing_data(df):
    """Simulated borrow counts with realistic spread and preserved audit edge cases (vectorized & cached)."""
    demo_borrow_counts = {
        "Database System Concepts (6th Edition)": 38,
        "Database System Concepts - Sixth Edition": 1,  # Duplicate edition
        "Higher Engineering Mathematics": 45,
        "Higher Engineering Mathematics (44th Edition)": 1,  # Duplicate edition
        "Advanced Palaeontology of the Cambrian Era": 0,  # Unsearched niche subject
        "Obsolete Telex Switching Systems Handbook": 0,  # Unsearched obsolete subject
        "Rare Monograph on Sub-Arctic Geodesy": 0,  # Missing description
        "Unindexed Laboratory Field Notes (Volume 4)": 0,  # Missing description
    }

    rng = np.random.RandomState(42)
    raw = rng.lognormal(mean=2.4, sigma=0.8, size=len(df))
    tail_counts = np.clip(np.round(raw).astype(int), 2, 55)

    titles = df["title"].tolist()
    counts = [
        demo_borrow_counts[t] if t in demo_borrow_counts else int(tail_counts[i])
        for i, t in enumerate(titles)
    ]

    df_with_borrows = df.copy()
    df_with_borrows["times_borrowed"] = counts
    return df_with_borrows


@st.cache_data(show_spinner=False)
def get_borrowing_lookup_and_dept_avg(csv_path="books.csv"):
    """Pre-computes borrowing lookup and department averages once, fully cached."""
    df = load_books_data(csv_path)
    borrow_df = get_demo_borrowing_data(df)
    b_lookup = dict(zip(borrow_df["title"], borrow_df["times_borrowed"]))
    d_avg = borrow_df.groupby("subject")["times_borrowed"].mean().round(1).to_dict()
    return b_lookup, d_avg


@lru_cache(maxsize=1024)
def get_first_author_surname(author_str: str) -> str:
    """Extracts lowercase surname of first author, ignoring honorifics."""
    if not author_str or pd.isna(author_str):
        return ""
    first_author = AUTHOR_SPLIT_RE.split(str(author_str))[0].strip()
    first_author = HONORIFIC_RE.sub("", first_author)
    parts = [p for p in MULTI_SPACE_RE.split(first_author) if p]
    return parts[-1].lower() if parts else ""


@lru_cache(maxsize=1024)
def clean_title_for_dups(title_str: str) -> str:
    """Normalizes title by removing bracketed text, edition words, ordinals, and punctuation."""
    t = str(title_str)
    t = BRACKET_RE.sub("", t)
    t = ORDINAL_ED_RE.sub("", t)
    t = EDITION_WORD_RE.sub("", t)
    t = VOLUME_FULL_RE.sub("", t)
    t = VOL_SHORT_RE.sub("", t)
    t = PUNCT_SPACE_RE.sub(" ", t)
    t = MULTI_SPACE_RE.sub(" ", t).strip().lower()
    return t


@st.cache_data(show_spinner=False)
def find_duplicate_editions(df: pd.DataFrame) -> dict[str, str]:
    """Unified duplicate detector: {duplicate_edition_title: main_edition_title}."""
    groups = {}
    for row in df.to_dict("records"):
        surname = get_first_author_surname(row.get("author", ""))
        c_title = clean_title_for_dups(row.get("title", ""))
        if surname and c_title:
            groups.setdefault((surname, c_title), []).append(row)

    dup_map = {}
    for (_, _), rows in groups.items():
        if len(rows) > 1:
            sorted_rows = sorted(
                rows,
                key=lambda r: (-r.get("times_borrowed", 0), len(str(r.get("title", "")))),
            )
            main_title = sorted_rows[0]["title"]
            for dup_row in sorted_rows[1:]:
                dup_map[dup_row["title"]] = main_title
    return dup_map


@st.cache_data(show_spinner=False)
def get_hidden_gems(df):
    """Returns qualifying Hidden Gems in bottom 25% borrows with complete descriptions."""
    borrow_df = get_demo_borrowing_data(df)
    p25 = float(borrow_df["times_borrowed"].quantile(0.25))
    audit_keywords = ("palaeontology", "telex", "geodesy", "field notes")
    dup_map = find_duplicate_editions(borrow_df)

    gems = []
    for row in borrow_df.to_dict("records"):
        title = row["title"]
        borrows = row["times_borrowed"]
        desc = str(row["description"]).strip()

        if borrows > p25:
            continue
        if not desc or desc.lower() == "nan":
            continue
        t_lower = title.lower()
        if any(k in t_lower for k in audit_keywords):
            continue
        if title in dup_map:
            continue

        gems.append(row)

    return pd.DataFrame(gems), p25


@st.cache_data(show_spinner=False)
def _load_demo_search_log_cached(filepath: str, mtime: float) -> list[str]:
    with open(filepath, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def load_demo_search_log(filepath="demo_search_log.txt"):
    if not os.path.exists(filepath):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        alt_path = os.path.join(base_dir, filepath)
        if os.path.exists(alt_path):
            filepath = alt_path
        else:
            return []
    return _load_demo_search_log_cached(filepath, os.path.getmtime(filepath))


DOMAIN_MAP = [
    (frozenset({"quantum", "qiskit", "qubit"}), "Quantum Computing"),
    (frozenset({"swift", "ios", "android", "flutter", "mobile"}), "Mobile App Development"),
    (frozenset({"blockchain", "crypto", "cryptocurrency", "bitcoin"}), "Blockchain & Cryptography"),
    (frozenset({"culinary", "cooking", "recipes", "recipe", "kitchen", "food"}), "Culinary Arts & Nutrition"),
    (frozenset({"art", "painting", "sculpture", "drawing"}), "Fine Arts & Design"),
    (frozenset({"chemistry", "chemical", "organic", "inorganic", "synthesis"}), "Chemistry"),
    (frozenset({"astronomy", "astrophysics", "cosmology", "space"}), "Astronomy & Astrophysics"),
    (frozenset({"biology", "genetics", "medical", "medicine", "anatomy"}), "Life Sciences & Medicine"),
    (frozenset({"french", "german", "spanish", "language", "linguistics"}), "Foreign Languages & Linguistics"),
    (frozenset({"economics", "finance", "accounting", "business", "marketing"}), "Economics & Business"),
    (frozenset({"psychology", "sociology", "philosophy", "history"}), "Humanities & Social Sciences"),
]


@lru_cache(maxsize=512)
def derive_subject_gap(query: str) -> str:
    """Classifies search demand gaps into curriculum departments."""
    tokens = set(WORD_RE.findall(query.lower()))
    for keywords, domain in DOMAIN_MAP:
        if tokens.intersection(keywords):
            return domain
    return "Unclassified"


@st.cache_data(show_spinner=False)
def get_librarian_analytics():
    """Calculates search appearance frequencies, diagnostic reasons, and acquisition gaps."""
    df = INDEX.df
    search_log = load_demo_search_log("demo_search_log.txt")

    query_freqs: dict[str, int] = {}
    for q in search_log:
        query_freqs[q] = query_freqs.get(q, 0) + 1

    unique_queries = list(query_freqs.keys())

    # Batch-encode all unique queries at once (8x-15x faster than encoding 1-by-1 in a loop)
    INDEX.warm_query_cache(unique_queries)

    appearances = {t: 0 for t in df["title"]}
    zero_results = []

    for q in unique_queries:
        count = query_freqs[q]
        top_matches = recommend(q, top_k=3)
        if not top_matches:
            zero_results.append((q, count))
        else:
            for b in top_matches:
                t = b["title"]
                appearances[t] = appearances.get(t, 0) + count

    borrow_df = get_demo_borrowing_data(df)
    dup_map = find_duplicate_editions(borrow_df)

    diagnoses, categories, app_counts = [], [], []
    for row in borrow_df.to_dict("records"):
        title = row["title"]
        app_cnt = appearances.get(title, 0)
        app_counts.append(app_cnt)
        borrows = row["times_borrowed"]
        desc = str(row["description"]).strip()

        if title in dup_map:
            category = "Duplicate Edition"
            reason = f"Duplicate edition: Students find and borrow '{dup_map[title]}' instead."
        elif borrows > 1:
            category = "Active & Borrowed"
            reason = "Active: Discovered in searches and regularly borrowed by students."
        else:
            if not desc:
                category = "Missing Description"
                reason = "Missing description: Students cannot discover this book via topic searches because its description is empty."
            elif app_cnt == 0:
                category = "Zero Search Demand"
                reason = "Zero search demand: Never appeared in any student search results in the demo search log."
            else:
                category = "Found But Not Borrowed"
                reason = f"Found but not borrowed: Appeared {app_cnt} time(s) in top-3 search results, but students rarely borrow it."

        diagnoses.append(reason)
        categories.append(category)

    borrow_df["search_appearances"] = app_counts
    borrow_df["status_category"] = categories
    borrow_df["likely_reason"] = diagnoses

    zero_rows = []
    for z_query, z_count in zero_results:
        gap_label = derive_subject_gap(z_query)
        if z_count >= 3:
            if gap_label != "Unclassified":
                action = f"Recommend acquisition: High student demand ({z_count} searches). Consider purchasing introductory textbooks in {gap_label}."
            else:
                action = f"Recommend acquisition: High student demand ({z_count} searches) for '{z_query}'. Review curriculum relevance."
        else:
            action = "Not enough demand yet"

        zero_rows.append(
            {
                "Student Search Query": z_query,
                "Times searched (Demo data)": z_count,
                "Search Outcome": "No good match in the library",
                "Identified Subject Gap": gap_label,
                "Recommended Collection Action": action,
            }
        )

    zero_df = pd.DataFrame(zero_rows)
    if not zero_df.empty:
        zero_df = zero_df.sort_values(by="Times searched (Demo data)", ascending=False)
    return borrow_df, zero_df


# ==============================================================================
# SECTION 4: SEARCH ENGINE (TF-IDF + ALL-MPNET + FUZZY TYPO MATCHING)
# ==============================================================================
def _extract_book_fuzzy_tokens(books_df: pd.DataFrame) -> list[tuple[str, ...]]:
    """Extracts unique lowercase tokens (len >= 3) from title and author for each book row."""
    token_sets = []
    for t, a in zip(books_df["title"], books_df["author"]):
        t_words = [w for w in WORD_RE.findall(str(t).lower()) if len(w) >= 3]
        a_words = [w for w in WORD_RE.findall(str(a).lower()) if len(w) >= 3]
        token_sets.append(tuple(dict.fromkeys(t_words + a_words)))
    return token_sets


def compute_fuzzy_scores(query: str, books_df, vocabulary=None, threshold: float = 88.0):
    q = query.lower()
    q_words = [w for w in WORD_RE.findall(q) if len(w) >= 4]
    if not q_words:
        return np.zeros(len(books_df))

    if vocabulary is not None:
        typo_words = [w for w in q_words if w not in vocabulary]
    else:
        typo_words = q_words

    if not typo_words:
        return np.zeros(len(books_df))

    idx_obj = get_index()
    if books_df is idx_obj.df and hasattr(idx_obj, "fuzzy_token_tuples"):
        row_tokens_list = idx_obj.fuzzy_token_tuples
    else:
        row_tokens_list = _extract_book_fuzzy_tokens(books_df)

    scores = np.zeros(len(books_df), dtype=float)
    for i, candidate_words in enumerate(row_tokens_list):
        max_s = 0.0
        for qw in typo_words:
            cutoff = max(threshold, max_s)
            for cw in candidate_words:
                s = fuzz.ratio(qw, cw, score_cutoff=cutoff)
                if s > max_s:
                    max_s = s
                    cutoff = max_s
        if max_s >= threshold:
            scores[i] = max_s / 100.0
    return scores


def get_file_hash(filepath: str) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            hasher.update(chunk)
    return hasher.hexdigest()


class SearchIndex:
    def __init__(
        self,
        csv_path="books.csv",
        emb_path="book_embeddings_mpnet.npy",
        hash_path="book_embeddings_mpnet_hash.txt",
    ):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.csv_path = csv_path if os.path.exists(csv_path) else os.path.join(base_dir, csv_path)
        self.emb_path = emb_path if os.path.isabs(emb_path) else os.path.join(base_dir, emb_path)
        self.hash_path = hash_path if os.path.isabs(hash_path) else os.path.join(base_dir, hash_path)

        self.df = load_books_data(self.csv_path)

        # Weighted corpus (Title 3x, Author 3x, Subject 2x, Description 1x)
        self.weighted_text = (
            (self.df["title"] + " ") * 3
            + (self.df["author"] + " ") * 3
            + (self.df["subject"] + " ") * 2
            + self.df["description"]
        )

        self.tfidf = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self.tfidf.fit_transform(self.weighted_text)
        self.tfidf_matrix_T = self.tfidf_matrix.T.tocsc()
        self.stop_words = frozenset(self.tfidf.get_stop_words())

        # Precompute lowercased text and token sets per book
        self.doc_texts_lower: list[str] = [
            f"{t} {a} {s} {d}".lower()
            for t, a, s, d in zip(
                self.df["title"], self.df["author"], self.df["subject"], self.df["description"]
            )
        ]
        self.doc_word_sets: list[frozenset[str]] = [
            frozenset(WORD_RE.findall(doc_txt)) for doc_txt in self.doc_texts_lower
        ]
        self.fuzzy_token_tuples: list[tuple[str, ...]] = _extract_book_fuzzy_tokens(self.df)

        self.model = SentenceTransformer("all-mpnet-base-v2")
        self.model.eval()

        current_hash = get_file_hash(self.csv_path)
        need_recompute = True

        if os.path.exists(self.emb_path) and os.path.exists(self.hash_path):
            try:
                with open(self.hash_path, "r", encoding="utf-8") as f:
                    saved_hash = f.read().strip()
                if saved_hash == current_hash:
                    self.embeddings = np.load(self.emb_path)
                    if len(self.embeddings) == len(self.df):
                        need_recompute = False
            except Exception:
                need_recompute = True

        if need_recompute:
            texts = [
                f"{r['title']} by {r['author']}. Subject: {r['subject']}. {r['description']}"
                for _, r in self.df.iterrows()
            ]
            self.embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            np.save(self.emb_path, self.embeddings)
            with open(self.hash_path, "w", encoding="utf-8") as f:
                f.write(current_hash)

        # Pre-normalize embeddings for fast dot-product cosine similarity
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.embeddings_norm = self.embeddings / norms

        # In-memory query embedding cache
        self._query_emb_cache: dict[str, np.ndarray] = {}

    def get_query_embedding(self, query: str) -> np.ndarray:
        """Returns 1D normalized embedding vector for a query, using cache if available."""
        if query not in self._query_emb_cache:
            with torch.inference_mode():
                vec = self.model.encode([query], convert_to_numpy=True, show_progress_bar=False)[0]
            norm = np.linalg.norm(vec)
            self._query_emb_cache[query] = vec / norm if norm > 0 else vec
        return self._query_emb_cache[query]

    def warm_query_cache(self, queries: list[str]) -> None:
        """Batch-encodes all uncached queries in one forward pass."""
        missing = [q for q in queries if q and q.strip() and q not in self._query_emb_cache]
        if not missing:
            return
        with torch.inference_mode():
            vecs = self.model.encode(missing, batch_size=32, convert_to_numpy=True, show_progress_bar=False)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vecs_norm = vecs / norms
        for q, v in zip(missing, vecs_norm):
            self._query_emb_cache[q] = v


@st.cache_resource(show_spinner=False)
def get_index() -> SearchIndex:
    return SearchIndex()


class _LazyIndexProxy:
    """Lazy proxy for SearchIndex so st.set_page_config runs first and module imports stay fast."""

    def __getattr__(self, name):
        return getattr(get_index(), name)


INDEX = _LazyIndexProxy()


def generate_match_reason(
    query: str,
    row: pd.Series,
    tfidf_val: float,
    sem_val: float,
    fuzzy_val: float,
    doc_words: frozenset[str] | None = None,
) -> str:
    idx_obj = get_index()
    q_words = [w for w in WORD_RE.findall(query.lower()) if len(w) >= 3 and w not in idx_obj.stop_words]
    if doc_words is not None:
        matched_words = [w for w in q_words if w in doc_words]
    else:
        doc_text = f"{row['title']} {row['author']} {row['subject']} {row['description']}".lower()
        matched_words = [w for w in q_words if w in doc_text]

    if matched_words:
        return f"matched words: {', '.join(sorted(set(matched_words)))}"
    elif fuzzy_val > 0.8:
        return "matched words: typo/fuzzy match in title or author"
    else:
        return "similar meaning"


@lru_cache(maxsize=512)
def _recommend_cached(query: str, top_k: int = 3) -> tuple[dict, ...]:
    if not query or not query.strip():
        return ()

    idx_obj = get_index()
    q_lower = query.lower()
    all_words = [w for w in WORD_RE.findall(q_lower) if len(w) >= 3]
    tokens = [w for w in all_words if w not in idx_obj.stop_words]
    if not tokens:
        tokens = all_words
    n_content_words = max(1, len(tokens))

    # 1. TF-IDF (high-speed sparse transposed dot product)
    query_vector = idx_obj.tfidf.transform([query])
    tfidf_scores = (query_vector @ idx_obj.tfidf_matrix_T).toarray().ravel()
    best_tfidf = float(np.max(tfidf_scores))

    # 2. Dense Semantic (fast dot product against pre-normalized embeddings)
    query_emb_norm = idx_obj.get_query_embedding(query)
    semantic_scores = np.dot(idx_obj.embeddings_norm, query_emb_norm)
    best_sem = float(np.max(semantic_scores))

    # 3. Fuzzy Typo
    fuzzy_scores = compute_fuzzy_scores(
        query, idx_obj.df, vocabulary=idx_obj.tfidf.vocabulary_, threshold=88.0
    )
    best_fuzzy = float(np.max(fuzzy_scores))

    # 4. Coverage (using pre-tokenized doc_word_sets)
    top_tfidf_idx = int(np.argmax(tfidf_scores))
    doc_words = idx_obj.doc_word_sets[top_tfidf_idx]
    matched_cnt = sum(1 for w in tokens if w in doc_words)
    coverage = matched_cnt / n_content_words

    is_typo = best_fuzzy >= 0.88
    is_semantic = best_sem >= 0.28
    is_full_keyword = coverage >= 0.99 and best_tfidf >= 0.20
    is_partial_keyword = coverage >= 0.50 and best_tfidf >= 0.20 and best_sem >= 0.25

    if not (is_typo or is_semantic or is_full_keyword or is_partial_keyword):
        return ()

    combined_scores = 0.45 * tfidf_scores + 0.45 * semantic_scores + 0.10 * fuzzy_scores
    top_indices = np.argsort(-combined_scores)[:top_k]

    results = []
    for idx in top_indices:
        row = idx_obj.df.iloc[idx]
        score = float(combined_scores[idx])
        reason = generate_match_reason(
            query,
            row,
            tfidf_val=float(tfidf_scores[idx]),
            sem_val=float(semantic_scores[idx]),
            fuzzy_val=float(fuzzy_scores[idx]),
            doc_words=idx_obj.doc_word_sets[idx],
        )
        results.append(
            {
                "title": row["title"],
                "author": row["author"],
                "subject": row["subject"],
                "score": round(score, 4),
                "reason": reason,
            }
        )

    return tuple(results)


def recommend(query: str, top_k: int = 3) -> list[dict]:
    """
    Search and recommend top matching books for a query.
    Multi-Signal Decision Rule Architecture:
      1. Typo Channel: best_fuzzy >= 0.88
      2. Semantic Understanding Channel: best_sem >= 0.28
      3. Full Keyword Coverage Channel: coverage >= 0.99 and best_tfidf >= 0.20
      4. Partial Keyword Channel: coverage >= 0.50 and best_tfidf >= 0.20 and best_sem >= 0.25
    Ranking:
      score = 0.45 * tfidf + 0.45 * semantic + 0.10 * fuzzy
    """
    if not query or not str(query).strip():
        return []
    cached = _recommend_cached(str(query).strip(), top_k)
    return [dict(d) for d in cached]


# ==============================================================================
# SECTION 5: STREAMLIT USER INTERFACE & NAVIGATION
# ==============================================================================

def get_audit_action_metadata(status_cat):
    """Maps a catalog status category into an actionable librarian remediation tag and CSS class."""
    if status_cat == "Duplicate Edition":
        return "Action: Consolidate Edition Records", "action-audit-consolidate"
    elif status_cat == "Missing Description":
        return "Action: Enrich Metadata Summary", "action-audit-metadata"
    elif status_cat == "Zero Search Demand":
        return "Action: Academic Syllabus Review", "action-audit-curriculum"
    elif status_cat == "Found But Not Borrowed":
        return "Action: Inspect Physical Shelf Copy", "action-audit-shelf"
    else:
        return "Status: Active Collection Health", "action-audit-healthy"

def main():
    st.set_page_config(page_title="Librivo", layout="wide")

    # Inject custom styling for Phosphor Dark palette
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Playfair+Display:ital,wght@0,600;0,700;1,400&family=JetBrains+Mono:wght@500;600&display=swap');

        :root {
            --bg-primary: #0D0F0E;           /* Background: Deep, matte charcoal-black */
            --bg-sidebar: #121514;           /* Surface Panels: Dark oxidized iron sidebar */
            --bg-card: #161A18;              /* Surface Panels: Dark oxidized iron */
            --bg-elevated: #1B211E;          /* Elevated surface for nested items */
            --bg-input: #111413;             /* Recessed input background */
            --text-primary: #E2ECE5;         /* Crisp high-contrast phosphor readout heading */
            --text-body: #B8C4BC;            /* Text / Readouts: Muted phosphor grey-green */
            --text-muted: #728278;           /* Low-contrast technical annotations */
            --accent: #D94E28;               /* Active Accent: Hardware warning orange/rust */
            --accent-hover: #EB5F35;         /* Bright hardware warning hover */
            --accent-glow: rgba(217, 78, 40, 0.22);
            --border-color: #262E2A;         /* Borders: Low-contrast technical grid line */
            --border-strong: #36423C;        /* Emphasized structural grid line */
            --badge-avail-bg: rgba(34, 197, 94, 0.12);
            --badge-avail-text: #4ADE80;     /* Phosphor green status */
            --badge-avail-border: rgba(74, 222, 128, 0.3);
            --badge-loan-bg: rgba(217, 78, 40, 0.14);
            --badge-loan-text: #D94E28;      /* Hardware warning orange */
            --badge-loan-border: rgba(217, 78, 40, 0.35);
            --radius-sm: 6px;
            --radius-md: 10px;
            --radius-lg: 14px;
        }

        /* Global App Canvas */
        html, body, .stApp {
            background-color: var(--bg-primary) !important;
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
            color: var(--text-body) !important;
        }

        /* Enhanced Sidebar Styling */
        [data-testid="stSidebar"] {
            background-color: var(--bg-sidebar) !important;
            border-right: 1px solid var(--border-color) !important;
        }
        [data-testid="stSidebar"] h1, 
        [data-testid="stSidebar"] h2, 
        [data-testid="stSidebar"] h3 {
            font-family: 'Playfair Display', Georgia, serif !important;
            color: var(--text-primary) !important;
            letter-spacing: -0.01em;
        }

        /* Sidebar Masthead */
        .sidebar-masthead {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 4px 2px 16px 2px;
            border-bottom: 1px solid var(--border-color);
            margin-bottom: 18px;
        }
        .masthead-labels {
            display: flex;
            flex-direction: column;
        }
        .masthead-tag {
            font-size: 9px;
            font-weight: 700;
            letter-spacing: 1.2px;
            color: var(--accent);
            text-transform: uppercase;
            font-family: 'Plus Jakarta Sans', sans-serif;
            line-height: 1;
            margin-bottom: 3px;
        }
        .masthead-title {
            font-family: 'Playfair Display', Georgia, serif;
            font-size: 18px;
            font-weight: 700;
            color: var(--text-primary);
            line-height: 1.2;
            letter-spacing: -0.01em;
        }
        .sidebar-nav-header {
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 1px;
            color: var(--text-muted);
            text-transform: uppercase;
            font-family: 'Plus Jakarta Sans', sans-serif;
            margin-bottom: 8px;
            padding-left: 2px;
        }

        /* Transformed Navigation Pills in Sidebar (Radio Circle & Select Page Hidden) */
        [data-testid="stSidebar"] [data-testid="stRadio"] > label,
        [data-testid="stSidebar"] [data-testid="stRadio"] [data-testid="stWidgetLabel"] {
            display: none !important;
            visibility: hidden !important;
            height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
            display: flex;
            flex-direction: column;
            gap: 6px;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            background: var(--bg-card) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 8px !important;
            padding: 9px 14px !important;
            margin: 0 !important;
            cursor: pointer !important;
            transition: all 0.18s cubic-bezier(0.16, 1, 0.3, 1) !important;
            display: flex !important;
            align-items: center !important;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.3) !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child,
        [data-testid="stSidebar"] [data-testid="stRadio"] div[data-baseweb="radio"] > div:first-child,
        [data-testid="stSidebar"] [data-testid="stRadio"] input[type="radio"],
        [data-testid="stSidebar"] [data-testid="stRadio"] svg {
            display: none !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
            border-color: var(--accent) !important;
            background: var(--bg-elevated) !important;
            transform: translateX(3px) !important;
            box-shadow: 0 3px 8px var(--accent-glow) !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
            background: var(--bg-elevated) !important;
            border-color: var(--border-strong) !important;
            border-left: 4px solid var(--accent) !important;
            box-shadow: 0 3px 10px rgba(0, 0, 0, 0.45) !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p {
            color: var(--text-primary) !important;
            font-weight: 700 !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label p {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 13.5px !important;
            color: var(--text-body) !important;
            font-weight: 500 !important;
            margin: 0 !important;
        }

        /* Patron Card */
        .sidebar-patron-card {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-left: 3.5px solid var(--accent);
            border-radius: 8px;
            padding: 12px 14px;
            margin-top: 18px;
            margin-bottom: 8px;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.3);
        }
        .patron-header {
            font-size: 9.5px;
            font-weight: 700;
            letter-spacing: 0.8px;
            color: var(--text-muted);
            text-transform: uppercase;
            font-family: 'Plus Jakarta Sans', sans-serif;
            margin-bottom: 4px;
        }
        .patron-name {
            font-family: 'Playfair Display', Georgia, serif;
            font-size: 15px;
            font-weight: 700;
            color: var(--text-primary);
            margin-bottom: 2px;
        }
        .patron-id {
            font-size: 12px;
            color: var(--text-muted);
            margin-bottom: 4px;
        }
        .patron-quota {
            font-size: 11px;
            color: var(--text-body);
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        /* Sidebar Collection Status Glance Card */
        .sidebar-info-card {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 13px 14px;
            margin-top: 20px;
            margin-bottom: 14px;
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.3);
        }
        .info-card-title {
            font-size: 9.5px;
            font-weight: 700;
            letter-spacing: 0.9px;
            color: var(--text-muted);
            text-transform: uppercase;
            font-family: 'Plus Jakarta Sans', sans-serif;
            padding-bottom: 6px;
            border-bottom: 1px solid var(--border-color);
            margin-bottom: 8px;
        }
        .info-stat-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 12px;
            margin-bottom: 5px;
        }
        .info-stat-row:last-child {
            margin-bottom: 0;
        }
        .stat-label {
            color: var(--text-muted);
            font-family: 'Plus Jakarta Sans', sans-serif;
        }
        .stat-value {
            color: var(--text-primary);
            font-weight: 600;
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        /* Sidebar Footer */
        .sidebar-footer {
            text-align: center;
            padding-top: 12px;
            margin-top: 12px;
            border-top: 1px solid var(--border-color);
            font-size: 11px;
            color: var(--text-muted);
            font-family: 'Plus Jakarta Sans', sans-serif;
            letter-spacing: 0.3px;
        }

        /* Sidebar Feedback Card */
        .sidebar-feedback-card {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-left: 3.5px solid var(--accent);
            border-radius: 8px;
            padding: 12px 14px;
            margin-top: 16px;
            margin-bottom: 10px;
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.3);
        }
        .feedback-card-title {
            font-size: 9.5px;
            font-weight: 700;
            letter-spacing: 0.9px;
            color: var(--accent);
            text-transform: uppercase;
            font-family: 'Plus Jakarta Sans', sans-serif;
            margin-bottom: 4px;
        }
        .feedback-card-subtitle {
            font-size: 11px;
            color: var(--text-muted);
            line-height: 1.35;
        }

        /* Sidebar Saved Reading List Card */
        .sidebar-saved-card {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-left: 3.5px solid var(--accent);
            border-radius: 8px;
            padding: 12px 14px;
            margin-top: 14px;
            margin-bottom: 8px;
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.3);
        }
        .saved-card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .saved-card-title {
            font-size: 9.5px;
            font-weight: 700;
            letter-spacing: 0.9px;
            color: var(--accent);
            text-transform: uppercase;
            font-family: 'Plus Jakarta Sans', sans-serif;
        }
        .saved-card-count {
            font-size: 11px;
            font-weight: 600;
            color: var(--text-muted);
            font-family: 'JetBrains Mono', 'Consolas', monospace;
        }

        /* Student Feedback Display Cards (Librarian View) */
        .feedback-display-card {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-left: 4px solid var(--accent);
            border-radius: var(--radius-sm);
            padding: 16px 20px;
            margin-top: 10px;
            margin-bottom: 12px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.3);
        }
        .feedback-header-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 9px;
        }
        .badge-feedback-cat {
            font-size: 11px;
            font-weight: 700;
            color: var(--text-primary);
            background: var(--bg-elevated);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 2px 10px;
            letter-spacing: 0.3px;
        }
        .feedback-time {
            font-size: 11.5px;
            color: var(--text-muted);
            font-family: 'JetBrains Mono', 'Consolas', monospace;
        }
        .feedback-message-body {
            font-size: 14px;
            color: var(--text-body);
            line-height: 1.5;
            font-style: italic;
            margin-bottom: 10px;
            background: var(--bg-input);
            border: 1px solid var(--border-color);
            border-radius: 6px;
            padding: 10px 14px;
        }
        .feedback-patron-row {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 12px;
            color: var(--text-muted);
        }
        .feedback-patron-label {
            font-weight: 500;
        }
        .feedback-patron-name {
            font-weight: 600;
            color: var(--text-primary);
        }

        [data-testid="stHeader"] {
            background-color: transparent !important;
        }

        /* Elegant Headings */
        h1, h2, h3 {
            font-family: 'Playfair Display', Georgia, serif !important;
            color: var(--text-primary) !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em !important;
        }
        h4, h5, h6 {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            color: var(--text-primary) !important;
            font-weight: 700 !important;
            letter-spacing: -0.01em !important;
        }

        /* Active Accent Primary Action Buttons */
        .stButton > button {
            background-color: var(--accent) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: var(--radius-sm) !important;
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-weight: 600 !important;
            font-size: 14px !important;
            padding: 0.45rem 1.15rem !important;
            box-shadow: 0 2px 6px rgba(217, 78, 40, 0.28) !important;
            transition: all 0.18s cubic-bezier(0.16, 1, 0.3, 1) !important;
        }
        .stButton > button:hover {
            background-color: var(--accent-hover) !important;
            box-shadow: 0 4px 12px rgba(217, 78, 40, 0.45) !important;
            transform: translateY(-1px);
            color: #FFFFFF !important;
        }
        .stButton > button:active {
            transform: translateY(0);
            box-shadow: 0 1px 3px rgba(217, 78, 40, 0.2) !important;
        }

        /* Form Submit Buttons */
        .stForm [data-testid="stFormSubmitButton"] > button {
            background-color: var(--accent) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: var(--radius-sm) !important;
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-weight: 600 !important;
            box-shadow: 0 2px 6px rgba(217, 78, 40, 0.28) !important;
        }
        .stForm [data-testid="stFormSubmitButton"] > button:hover {
            background-color: var(--accent-hover) !important;
            box-shadow: 0 4px 12px rgba(217, 78, 40, 0.45) !important;
            color: #FFFFFF !important;
        }

        /* Secondary Download Buttons */
        .stDownloadButton > button {
            background-color: var(--bg-elevated) !important;
            color: var(--text-primary) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: var(--radius-sm) !important;
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-weight: 600 !important;
            transition: all 0.18s ease-in-out !important;
        }
        .stDownloadButton > button:hover {
            background-color: #242D29 !important;
            border-color: var(--border-strong) !important;
            box-shadow: 0 3px 8px rgba(0, 0, 0, 0.4) !important;
            color: #FFFFFF !important;
        }

        /* Input Controls */
        .stTextInput > div > div > input,
        .stSelectbox > div > div,
        .stTextArea textarea {
            background-color: var(--bg-input) !important;
            border: 1.5px solid var(--border-color) !important;
            border-radius: var(--radius-sm) !important;
            color: var(--text-primary) !important;
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 14px !important;
            transition: border-color 0.18s ease, box-shadow 0.18s ease !important;
        }
        .stTextInput > div > div > input:focus,
        .stSelectbox > div > div:focus-within {
            border-color: var(--accent) !important;
            box-shadow: 0 0 0 3px var(--accent-glow) !important;
        }

        /* Navigation Tabs */
        button[data-baseweb="tab"] {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-weight: 500 !important;
            color: var(--text-muted) !important;
            background-color: transparent !important;
            border-bottom: 2px solid transparent !important;
            padding: 10px 18px !important;
            transition: color 0.18s ease, border-color 0.18s ease !important;
        }
        button[data-baseweb="tab"]:hover {
            color: var(--text-primary) !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: var(--accent) !important;
            font-weight: 700 !important;
            border-bottom: 3px solid var(--accent) !important;
        }

        /* Elevated Metric Cards */
        [data-testid="stMetric"] {
            background: var(--bg-card) !important;
            border: 1px solid var(--border-color) !important;
            border-top: 3.5px solid var(--accent) !important;
            border-radius: var(--radius-md) !important;
            padding: 16px 20px !important;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.3) !important;
            transition: transform 0.2s ease, box-shadow 0.2s ease !important;
        }
        [data-testid="stMetric"]:hover {
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.5) !important;
            transform: translateY(-2px);
        }
        [data-testid="stMetricLabel"] {
            color: var(--text-muted) !important;
            font-weight: 600 !important;
            font-size: 11.5px !important;
            text-transform: uppercase !important;
            letter-spacing: 0.6px !important;
        }
        [data-testid="stMetricValue"] {
            color: var(--text-primary) !important;
            font-family: 'Playfair Display', Georgia, serif !important;
            font-weight: 700 !important;
            font-size: 28px !important;
        }

        /* Badges */
        .badge-bkid {
            display: inline-block;
            font-family: 'JetBrains Mono', 'SF Mono', monospace;
            font-size: 11.5px;
            font-weight: 600;
            color: var(--text-body);
            background: var(--bg-input);
            border: 1px solid var(--border-color);
            border-radius: 5px;
            padding: 3px 8px;
            letter-spacing: 0.5px;
            vertical-align: middle;
        }
        .badge-avail {
            display: inline-flex;
            align-items: center;
            font-size: 13px;
            font-weight: 700;
            color: var(--badge-avail-text);
            background: var(--badge-avail-bg);
            border: 1.5px solid var(--badge-avail-border);
            border-radius: 14px;
            padding: 4px 13px;
            vertical-align: middle;
            letter-spacing: 0.2px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.25);
        }
        .badge-avail::before {
            content: '';
            display: inline-block;
            width: 8px;
            height: 8px;
            background-color: var(--badge-avail-text);
            border-radius: 50%;
            margin-right: 7px;
            flex-shrink: 0;
        }
        .badge-loan {
            display: inline-flex;
            align-items: center;
            font-size: 13px;
            font-weight: 700;
            color: var(--badge-loan-text);
            background: var(--badge-loan-bg);
            border: 1.5px solid var(--badge-loan-border);
            border-radius: 14px;
            padding: 4px 13px;
            vertical-align: middle;
            letter-spacing: 0.2px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.25);
        }
        .badge-loan::before {
            content: '';
            display: inline-block;
            width: 8px;
            height: 8px;
            background-color: var(--badge-loan-text);
            border-radius: 50%;
            margin-right: 7px;
            flex-shrink: 0;
        }
        .badge-subject {
            display: inline-block;
            font-size: 11px;
            font-weight: 600;
            color: var(--text-body);
            background: var(--bg-elevated);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 2px 9px;
            vertical-align: middle;
        }

        /* Saved Book Indicator Badge */
        .badge-saved-indicator {
            display: inline-flex;
            align-items: center;
            font-size: 11px;
            font-weight: 700;
            color: var(--accent);
            background: rgba(217, 78, 40, 0.16);
            border: 1px solid rgba(217, 78, 40, 0.4);
            border-radius: 12px;
            padding: 2px 8px;
            margin-left: 6px;
            vertical-align: middle;
            letter-spacing: 0.3px;
        }

        /* Key Topics Micro-Tags (Idea #4) */
        .topics-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 5px;
            margin-top: 6px;
            margin-bottom: 8px;
        }
        .topics-heading {
            font-size: 10.5px;
            font-weight: 700;
            letter-spacing: 0.7px;
            text-transform: uppercase;
            color: var(--text-muted);
            margin-right: 2px;
        }
        .badge-topic {
            font-size: 11px;
            font-weight: 500;
            color: var(--text-body);
            background: var(--bg-input);
            border: 1px solid var(--border-color);
            border-radius: 4px;
            padding: 2px 7px;
            line-height: 1.3;
        }

        /* Loan Urgency Badges (Idea #2) */
        .badge-urgency-normal {
            display: inline-block;
            font-size: 11px;
            font-weight: 600;
            color: var(--text-body);
            background: var(--bg-elevated);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 2px 9px;
            vertical-align: middle;
        }
        .badge-urgency-warning {
            display: inline-block;
            font-size: 11px;
            font-weight: 700;
            color: #EAB308;
            background: rgba(234, 179, 8, 0.15);
            border: 1px solid rgba(234, 179, 8, 0.35);
            border-radius: 12px;
            padding: 2px 9px;
            vertical-align: middle;
        }
        .badge-urgency-critical, .badge-urgency-overdue {
            display: inline-block;
            font-size: 11px;
            font-weight: 700;
            color: #EF4444;
            background: rgba(239, 68, 68, 0.15);
            border: 1px solid rgba(239, 68, 68, 0.4);
            border-radius: 12px;
            padding: 2px 9px;
            vertical-align: middle;
        }

        /* Match Reason Box (Warm Editorial Citation Callout) */
        .match-reason-box {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-left: 3.5px solid var(--accent);
            border-radius: var(--radius-sm);
            padding: 10px 14px;
            margin-top: 8px;
            margin-bottom: 12px;
            font-size: 13.5px;
            color: var(--text-body);
            line-height: 1.45;
        }

        /* Official Library Checkout Receipt Slip */
        .library-slip {
            background: var(--bg-card);
            border: 1.5px dashed var(--accent);
            border-top: 5px solid var(--accent);
            border-radius: var(--radius-md);
            padding: 22px 24px;
            margin-top: 14px;
            margin-bottom: 20px;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.5);
        }

        /* Structural Dividers */
        hr {
            border-color: var(--border-color) !important;
            margin: 1.5rem 0 !important;
        }

        /* Hidden Gems Enhancements */
        .badge-dept-comp {
            display: inline-flex;
            align-items: center;
            font-size: 13px;
            font-weight: 600;
            color: var(--text-body);
            background: var(--bg-card);
            border: 1.5px solid var(--border-color);
            border-radius: 14px;
            padding: 4px 13px;
            margin-left: 8px;
            vertical-align: middle;
            letter-spacing: 0.2px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.25);
        }
        .badge-dept-comp::before {
            content: '';
            display: inline-block;
            width: 7px;
            height: 7px;
            background-color: var(--accent);
            border-radius: 50%;
            margin-right: 7px;
            flex-shrink: 0;
        }
        .gem-description-card {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-sm);
            padding: 12px 16px;
            margin-top: 10px;
            margin-bottom: 12px;
        }
        .gem-desc-header {
            font-size: 9.5px;
            font-weight: 700;
            letter-spacing: 0.9px;
            color: var(--text-muted);
            text-transform: uppercase;
            font-family: 'Plus Jakarta Sans', sans-serif;
            margin-bottom: 6px;
        }
        .gem-desc-body {
            font-size: 13.5px;
            color: var(--text-body);
            line-height: 1.5;
        }

        /* Action Audit Badges in Librarian View */
        .badge-action-audit {
            display: inline-block;
            font-size: 11px;
            font-weight: 600;
            border-radius: 12px;
            padding: 2px 10px;
            vertical-align: middle;
        }
        .action-audit-consolidate {
            color: #F59E0B;
            background: rgba(245, 158, 11, 0.15);
            border: 1px solid rgba(245, 158, 11, 0.35);
        }
        .action-audit-metadata {
            color: #EF4444;
            background: rgba(239, 68, 68, 0.15);
            border: 1px solid rgba(239, 68, 68, 0.35);
        }
        .action-audit-curriculum {
            color: #94A3B8;
            background: rgba(148, 163, 184, 0.15);
            border: 1px solid rgba(148, 163, 184, 0.3);
        }
        .action-audit-shelf {
            color: #A855F7;
            background: rgba(168, 85, 247, 0.15);
            border: 1px solid rgba(168, 85, 247, 0.35);
        }
        .action-audit-healthy {
            color: #22C55E;
            background: rgba(34, 197, 94, 0.15);
            border: 1px solid rgba(34, 197, 94, 0.35);
        }

        /* Librarian Takeaway KPI Cards */
        .audit-kpi-card {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-md);
            padding: 18px 20px;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.3);
            min-height: 160px;
        }
        .audit-kpi-card.alert {
            border-top: 4px solid #EF4444;
        }
        .audit-kpi-card.warning {
            border-top: 4px solid #F59E0B;
        }
        .audit-kpi-card.success {
            border-top: 4px solid #22C55E;
        }
        .audit-kpi-title {
            font-family: 'Playfair Display', Georgia, serif;
            font-size: 16px;
            font-weight: 700;
            color: var(--text-primary);
            margin-bottom: 10px;
        }
        .audit-kpi-body {
            font-size: 13px;
            color: var(--text-body);
            line-height: 1.55;
        }

        /* Active Hold / Reservation Badges & Notifications */
        .badge-hold-waiting {
            display: inline-flex;
            align-items: center;
            font-size: 11px;
            font-weight: 700;
            color: #EAB308;
            background: rgba(234, 179, 8, 0.15);
            border: 1px solid rgba(234, 179, 8, 0.35);
            border-radius: 12px;
            padding: 2px 9px;
            vertical-align: middle;
            letter-spacing: 0.3px;
        }
        .badge-hold-ready {
            display: inline-flex;
            align-items: center;
            font-size: 11px;
            font-weight: 700;
            color: #4ADE80;
            background: rgba(34, 197, 94, 0.14);
            border: 1.5px solid rgba(74, 222, 128, 0.35);
            border-radius: 12px;
            padding: 2px 9px;
            vertical-align: middle;
            letter-spacing: 0.3px;
        }
        .hold-notification-banner {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-left: 4.5px solid var(--accent);
            border-radius: var(--radius-sm);
            padding: 16px 20px;
            margin-bottom: 20px;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.4);
        }
        .hold-notif-title {
            font-family: 'Playfair Display', Georgia, serif;
            font-size: 16px;
            font-weight: 700;
            color: var(--accent);
            margin-bottom: 6px;
        }
        .hold-notif-body {
            font-size: 13.5px;
            color: var(--text-body);
            line-height: 1.5;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    idx_obj = get_index()
    books_df = idx_obj.df
    covers_map = load_covers()
    borrow_lookup, dept_borrow_avg = get_borrowing_lookup_and_dept_avg()
    book_meta_map = get_book_metadata_lookup()

    # Initialize SQLite database (cached after first verification)
    init_db()
    students_map = load_students()
    catalog_ids, title_to_bid = get_catalog_mappings()
    active_loans, loans_by_bid = get_all_loans_and_lookup()
    saved_books = st.session_state.setdefault("saved_books", {})
    current_sid = st.session_state.get("student_id", "")
    student_active_holds, student_active_hold_bids = (
        get_student_holds_and_lookup(current_sid) if current_sid else ([], {})
    )

    # --------------------------------------------------------------------------
    # SIDEBAR: SCHOLARLY MASTHEAD & NAVIGATION
    # --------------------------------------------------------------------------
    # Sidebar Header (Clean Typographic Masthead)
    st.sidebar.markdown(
        """
        <div class="sidebar-masthead">
            <div class="masthead-labels">
                <div class="masthead-tag">CAMPUS CIRCULATION</div>
                <div class="masthead-title">Librivo</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_options = ["Student View", "Borrow a Book", "Hidden Gems", "Librarian View"]
    if "nav_view_override" in st.session_state:
        override_view = st.session_state.pop("nav_view_override")
        if override_view in nav_options:
            st.session_state["nav_sidebar_radio"] = override_view

    view = st.sidebar.radio(
        label="Navigation Menu",
        options=nav_options,
        key="nav_sidebar_radio",
        label_visibility="collapsed",
    )

    # Student session badge & logout
    if st.session_state.get("student_logged_in", False):
        st.sidebar.markdown(
            f"""
            <div class="sidebar-patron-card">
                <div class="patron-header">ACTIVE BORROWER</div>
                <div class="patron-name">{html.escape(st.session_state.get('student_name', ''))}</div>
                <div class="patron-id">ID: <span class="badge-bkid">{html.escape(st.session_state.get('student_id', ''))}</span></div>
                <div class="patron-quota">Limit: 3 active loans</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.sidebar.button("Logout Student", use_container_width=True):
            st.session_state["student_logged_in"] = False
            st.session_state.pop("student_id", None)
            st.session_state.pop("student_name", None)
            st.rerun()

    # Librarian session badge & logout
    if st.session_state.get("librarian_authenticated", False):
        st.sidebar.markdown(
            """
            <div class="sidebar-patron-card">
                <div class="patron-header" style="color: #D94E28;">STAFF CREDENTIALS</div>
                <div class="patron-name">Librarian Active</div>
                <div class="patron-quota">Collection analytics unlocked</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.sidebar.button("Lock Librarian View", use_container_width=True):
            st.session_state["librarian_authenticated"] = False
            st.rerun()

    # Collection Quick Glance Widget
    st.sidebar.markdown(
        f"""
        <div class="sidebar-info-card">
            <div class="info-card-title">COLLECTION STATUS</div>
            <div class="info-stat-row">
                <span class="stat-label">Catalog Holdings</span>
                <span class="stat-value">{len(catalog_ids)} titles</span>
            </div>
            <div class="info-stat-row">
                <span class="stat-label">Loan Duration</span>
                <span class="stat-value">14 Days</span>
            </div>
            <div class="info-stat-row">
                <span class="stat-label">Circulation Desk</span>
                <span class="stat-value" style="color: #245A3E; font-weight: 600;">Online</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Saved Reading List Drawer (Idea #3)
    saved_count = len(saved_books)
    st.sidebar.markdown(
        f"""
        <div class="sidebar-saved-card">
            <div class="saved-card-header">
                <span class="saved-card-title">SAVED READING LIST</span>
                <span class="saved-card-count">{saved_count} {'title' if saved_count == 1 else 'titles'}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar.expander("Browse Saved Titles", expanded=(saved_count > 0)):
        if saved_count == 0:
            st.caption("No titles saved yet. Click 'Save to List' on any book in Student View or Hidden Gems to build your personal reading list.")
        else:
            for s_bid, s_info in list(saved_books.items()):
                s_title = s_info.get("title", "Untitled")
                s_subj = s_info.get("subject", "")
                st.markdown(
                    f"""
                    <div style="padding: 6px 0; border-bottom: 1px dashed var(--border-color);">
                        <div style="font-family: 'Playfair Display', Georgia, serif; font-size: 13px; font-weight: 700; color: var(--text-primary); line-height: 1.3;">{html.escape(s_title)}</div>
                        <div style="font-size: 11px; color: var(--text-muted); margin-top: 2px;">{html.escape(s_subj)} &bull; <span class="badge-bkid">{html.escape(s_bid)}</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                scol1, scol2 = st.columns([1, 1])
                with scol1:
                    if st.button("Borrow", key=f"side_borrow_{s_bid}", use_container_width=True):
                        st.session_state["prefill_book_id"] = s_bid
                        st.session_state["nav_view_override"] = "Borrow a Book"
                        st.rerun()
                with scol2:
                    if st.button("Remove", key=f"side_rm_{s_bid}", use_container_width=True):
                        saved_books.pop(s_bid, None)
                        st.rerun()
            if st.button("Clear Saved List", key="clear_all_saved", use_container_width=True):
                st.session_state["saved_books"] = {}
                st.rerun()

    # Student Feedback Desk in Sidebar
    st.sidebar.markdown(
        """
        <div class="sidebar-feedback-card">
            <div class="feedback-card-title">STUDENT FEEDBACK</div>
            <div class="feedback-card-subtitle">Share book suggestions, facilities feedback, or catalog notes.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.sidebar.form(key="sidebar_feedback_form", clear_on_submit=True):
        fb_category = st.selectbox(
            "Feedback Category",
            options=[
                "Book Suggestion",
                "Library Facilities",
                "Search & Discovery",
                "Catalog Discrepancy",
                "General Feedback",
            ],
            index=0,
            label_visibility="collapsed",
        )
        fb_message = st.text_area(
            "Message",
            placeholder="Type your suggestion or feedback here...",
            height=85,
            label_visibility="collapsed",
        )
        if st.session_state.get("student_logged_in", False):
            s_name = st.session_state.get("student_name", "Student")
            s_id = st.session_state.get("student_id", "student")
            st.caption(f"Submitting as: **{s_name}** (`{s_id}`)")
        else:
            s_name = st.text_input(
                "Name / Student ID",
                placeholder="Name or Student ID (optional)",
                label_visibility="collapsed",
            )
            s_id = s_name

        if st.form_submit_button("Submit Feedback", use_container_width=True):
            if not fb_message.strip():
                st.sidebar.warning("Please enter feedback before submitting.")
            else:
                ok, msg = submit_feedback(
                    category=fb_category,
                    message=fb_message.strip(),
                    student_id=s_id if s_id else "Anonymous",
                    student_name=s_name if s_name else "Student / Patron",
                )
                if ok:
                    st.toast("Thank you! Your feedback has been recorded.")
                    st.sidebar.success("Feedback submitted to librarians.")
                else:
                    st.sidebar.error(msg)

    # Footer
    st.sidebar.markdown(
        """
        <div class="sidebar-footer">
            <div>Academic Year 2026</div>
            <div style="font-size: 10px; color: #94A3B8; margin-top: 3px;">Hybrid MPNet &bull; SQLite Desk</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------------
    # PAGE 1: STUDENT VIEW
    # --------------------------------------------------------------------------
    if view == "Student View":
        st.title("Librivo")

        # Search bar & Subject filter
        search_col, filter_col = st.columns([3, 1])
        with search_col:
            default_query = st.session_state.get("student_query_input", "")
            query = st.text_input(
                "Enter Topic",
                value=default_query,
                placeholder="Type your search here...",
                key="student_search_box",
            )
            if query != st.session_state.get("student_query_input", ""):
                st.session_state["student_query_input"] = query

        with filter_col:
            all_subjects = ["All subjects"] + sorted(books_df["subject"].dropna().unique().tolist())
            selected_subject = st.selectbox("Filter by Subject:", all_subjects, key="student_subject_filter")

        # Zero-result demand logging toggle (Requirement 5)
        log_zero_toggle = st.toggle(
            "Live Zero-Result Demand Logging",
            value=True,
            help="Automatically logs zero-result student queries into demo_search_log.txt and updates Acquisition Gaps in the Librarian View in real time.",
        )

        if "redirect_notice" in st.session_state:
            st.info(st.session_state.pop("redirect_notice"))

        if query.strip():
            raw_results = recommend(query, top_k=5 if selected_subject == "All subjects" else 20)
            if selected_subject != "All subjects":
                results = [b for b in raw_results if b.get("subject") == selected_subject][:5]
            else:
                results = raw_results

            if not results:
                st.warning(
                    "No good match in the library. Please try different keywords (e.g., 'database', 'algorithms', 'circuits', 'mechanics')."
                )
                # Requirement 5: Log zero-result query to demo_search_log.txt & clear analytics cache
                if log_zero_toggle:
                    q_clean = query.strip()
                    logged_zero_set = st.session_state.setdefault("logged_zero_queries", set())
                    if q_clean.lower() not in logged_zero_set:
                        log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_search_log.txt")
                        try:
                            with open(log_path, "a", encoding="utf-8") as f:
                                f.write(f"\n{q_clean}\n")
                            logged_zero_set.add(q_clean.lower())
                            get_librarian_analytics.clear()
                            _recommend_cached.cache_clear()
                            st.toast(f"Logged '{q_clean}' to Acquisition Gaps for librarian review!")
                        except Exception as ex:
                            print(f"Error logging search gap: {ex}")
                    st.caption(f"'{q_clean}' has been recorded into Acquisition Gaps for librarian collection review.")
            else:
                sub_label = f" ({selected_subject})" if selected_subject != "All subjects" else ""
                st.subheader(f"Top {len(results)} Most Relevant Books{sub_label}")
                for rank, book in enumerate(results, start=1):
                    score_pct = round(book["score"] * 100, 1)
                    cover_id = covers_map.get(book["title"])
                    borrow_count = borrow_lookup.get(book["title"], 0)
                    bid = title_to_bid.get(book["title"], "BK---")
                    meta_desc = book.get("description", "") or book_meta_map.get(book["title"], {}).get("description", "")

                    # Requirement 1: Live availability badge
                    is_on_loan = bid in loans_by_bid
                    if is_on_loan:
                        due_str = loans_by_bid[bid]["due_at"].split()[0]
                        status_html = f'<span class="badge-loan">On Loan until {due_str}</span>'
                    else:
                        status_html = '<span class="badge-avail">Available</span>'

                    # Hold reservation status badge
                    hold_badge_html = ""
                    if bid in student_active_hold_bids:
                        h_info = student_active_hold_bids[bid]
                        if h_info["status"] == "Ready for Pickup":
                            hold_badge_html = '<span class="badge-hold-ready">Hold: Ready for Pickup</span>'
                        else:
                            hold_badge_html = '<span class="badge-hold-waiting">Hold: In Queue</span>'

                    # Idea 3: Saved indicator badge (Zero emoji SVG)
                    is_saved = bid in saved_books
                    saved_badge_html = ""
                    if is_saved:
                        saved_badge_html = (
                            '<span class="badge-saved-indicator">'
                            '<svg width="11" height="11" viewBox="0 0 24 24" fill="#D94E28" stroke="#D94E28" stroke-width="2" style="vertical-align: -1px; margin-right: 4px;">'
                            '<path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z"></path>'
                            '</svg>Saved</span>'
                        )

                    with st.container():
                        col_cov, col_det = st.columns([1, 6])
                        with col_cov:
                            st.markdown(
                                render_cover_html(cover_id, book["title"]),
                                unsafe_allow_html=True,
                            )
                        with col_det:
                            circ_badge_html = f'<span class="badge-dept-comp">Circulation: {borrow_count} borrows</span>'
                            st.markdown(
                                f"### {rank}. {book['title']} &nbsp; <span class='badge-bkid'>{bid}</span> &nbsp; {status_html} &nbsp; {circ_badge_html} {hold_badge_html} {saved_badge_html}",
                                unsafe_allow_html=True,
                            )
                            st.markdown(
                                f"**Author(s):** {book['author']} &nbsp;|&nbsp; **Subject:** <span class='badge-subject'>{book['subject']}</span>",
                                unsafe_allow_html=True,
                            )
                            # Idea 4: Editorial Key Topics Micro-Tags
                            st.markdown(render_key_topics_html(book["title"], book["subject"], meta_desc), unsafe_allow_html=True)

                            st.caption(f"Borrowed {borrow_count} times (Demo data)")
                            st.markdown(
                                f"<div class='match-reason-box'><strong>Match analysis:</strong> {book['reason']} "
                                f"<span style='color: #D94E28; font-weight: 600; margin-left: 6px;'>(Score: {score_pct}%)</span></div>",
                                unsafe_allow_html=True,
                            )

                            # Action buttons: One-click quick borrow OR Place on Hold + Save to List
                            col_act1, col_act2 = st.columns([1, 1])
                            with col_act1:
                                if not is_on_loan and bid != "BK---":
                                    if st.button(f"Borrow ({bid})", key=f"quick_borrow_search_{bid}_{rank}"):
                                        if st.session_state.get("student_logged_in", False):
                                            ok, msg, rec = borrow_book(st.session_state["student_id"], bid, source="typed")
                                            if ok:
                                                st.session_state["last_borrowed_rec"] = rec
                                                st.session_state.pop("borrow_error_msg", None)
                                                st.toast(f"Checked out '{book['title']}' ({bid})!")
                                                st.rerun()
                                            else:
                                                st.error(f"{msg}")
                                        else:
                                            st.session_state["prefill_book_id"] = bid
                                            st.session_state["redirect_notice"] = (
                                                f"Selected '{book['title']}' ({bid}). Please enter your Student ID on the "
                                                "**Borrow a Book** page to complete checkout."
                                            )
                                            st.info(
                                                f"**'{book['title']}' ({bid})** selected! Switch to the **Borrow a Book** "
                                                "page in the sidebar to log in and confirm."
                                            )
                                elif is_on_loan and bid != "BK---":
                                    if st.session_state.get("student_logged_in", False):
                                        curr_sid = st.session_state["student_id"]
                                        if bid in student_active_hold_bids:
                                            h_info = student_active_hold_bids[bid]
                                            h_status = h_info["status"]
                                            if h_status == "Ready for Pickup":
                                                if st.button(f"Claim Hold ({bid})", key=f"claim_hold_search_{bid}_{rank}", use_container_width=True):
                                                    ok, msg, rec = borrow_book(curr_sid, bid, source="typed")
                                                    if ok:
                                                        st.session_state["last_borrowed_rec"] = rec
                                                        st.session_state.pop("borrow_error_msg", None)
                                                        st.toast(f"Checked out reserved book '{book['title']}'!")
                                                        st.rerun()
                                                    else:
                                                        st.error(msg)
                                            else:
                                                if st.button(f"Cancel Hold ({bid})", key=f"cancel_hold_search_{bid}_{rank}", use_container_width=True):
                                                    cok, cmsg = cancel_hold(h_info["id"], curr_sid)
                                                    if cok:
                                                        st.toast(f"Hold on '{book['title']}' cancelled.")
                                                        st.rerun()
                                                    else:
                                                        st.error(cmsg)
                                        else:
                                            if st.button(f"Place on Hold ({bid})", key=f"hold_btn_search_{bid}_{rank}", use_container_width=True, help="Reserve this book. You will be notified on your dashboard when returned."):
                                                hok, hmsg, hrec = place_hold(curr_sid, bid)
                                                if hok:
                                                    st.toast(hmsg)
                                                    st.rerun()
                                                else:
                                                    st.error(hmsg)
                                    else:
                                        if st.button(f"Place on Hold ({bid})", key=f"hold_btn_search_{bid}_{rank}", use_container_width=True):
                                            st.session_state["prefill_book_id"] = bid
                                            st.session_state["redirect_notice"] = (
                                                f"Selected '{book['title']}' ({bid}) for reservation. Please enter your Student ID on the "
                                                "**Borrow a Book** page to place your hold."
                                            )
                                            st.info(
                                                f"**'{book['title']}' ({bid})** selected for reservation! Switch to the **Borrow a Book** "
                                                "page in the sidebar to log in and place your hold."
                                            )
                            with col_act2:
                                if bid != "BK---":
                                    if is_saved:
                                        if st.button("Saved in List", key=f"save_btn_search_{bid}_{rank}", help="Click to remove from saved list", use_container_width=True):
                                            saved_books.pop(bid, None)
                                            st.toast(f"Removed '{book['title']}' from saved list")
                                            st.rerun()
                                    else:
                                        if st.button("Save to List", key=f"save_btn_search_{bid}_{rank}", help="Save to reading list in sidebar", use_container_width=True):
                                            saved_books[bid] = {
                                                "title": book["title"],
                                                "author": book.get("author", ""),
                                                "subject": book.get("subject", ""),
                                            }
                                            st.toast(f"Saved '{book['title']}' to your reading list!")
                                            st.rerun()
                        st.divider()

    # --------------------------------------------------------------------------
    # PAGE 2:  BORROW A BOOK (CIRCULATION DESK)
    # --------------------------------------------------------------------------
    elif view == "Borrow a Book":
        st.title("Borrow a Book")
        st.caption("Self-service textbook borrowing and circulation desk. All records are demo data.")

        # Student authentication gate
        if not st.session_state.get("student_logged_in", False):
            st.info("Please enter your Demo Student ID to access the borrowing desk.")
            with st.container():
                st.markdown("### Student Identification")
                with st.form("student_login_form"):
                    entered_sid = (
                        st.text_input(
                            "Student ID (e.g., student01 to student05):",
                            placeholder="Enter student01, student02...",
                        )
                        .strip()
                        .lower()
                    )
                    login_btn = st.form_submit_button("Access Borrowing Desk")

                    if login_btn:
                        if not entered_sid:
                            st.warning("Please type your Student ID.")
                        elif entered_sid in students_map:
                            st.session_state["student_logged_in"] = True
                            st.session_state["student_id"] = entered_sid
                            st.session_state["student_name"] = students_map[entered_sid]
                            st.success(f"Verified: Welcome, {students_map[entered_sid]}!")
                            st.rerun()
                        else:
                            st.error(
                                f"Invalid Student ID '{entered_sid}'. Please enter a registered ID (student01 to student05)."
                            )
            return

        current_sid = st.session_state["student_id"]
        current_sname = st.session_state["student_name"]

        col_hdr1, col_hdr2 = st.columns([3, 1])
        with col_hdr1:
            st.markdown(f"**Borrower:** {current_sname} &nbsp;(`{current_sid}`)")
        with col_hdr2:
            if st.button("Logout Student"):
                st.session_state["student_logged_in"] = False
                st.session_state.pop("student_id", None)
                st.session_state.pop("student_name", None)
                st.session_state.pop("last_borrowed_rec", None)
                st.session_state.pop("borrow_error_msg", None)
                st.rerun()

        st.markdown("---")

        # Priority Reservation Notification Banner
        ready_holds = get_student_ready_holds(current_sid)
        if ready_holds:
            for rh in ready_holds:
                st.markdown(
                    f"""
                    <div class="hold-notification-banner">
                        <div class="hold-notif-title">PRIORITY RESERVATION READY FOR PICKUP</div>
                        <div class="hold-notif-body">
                            <strong>'{html.escape(rh['title'])}'</strong> (<span class="badge-bkid">{html.escape(rh['book_id'])}</span>) 
                            has been returned to the library and is now waiting for you at the circulation desk!
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                col_rh1, col_rh2 = st.columns([1, 4])
                with col_rh1:
                    if st.button(f"Claim & Checkout ({rh['book_id']})", key=f"claim_ready_banner_{rh['id']}", use_container_width=True):
                        ok, msg, rec = borrow_book(current_sid, rh["book_id"], source="typed")
                        if ok:
                            st.session_state["last_borrowed_rec"] = rec
                            st.session_state.pop("borrow_error_msg", None)
                            st.toast(f"Checked out reserved book '{rh['title']}'!")
                            st.rerun()
                        else:
                            st.error(msg)

        # Checkout section
        st.subheader("Check Out a Book")
        st.write(
            "Scan a book barcode with a USB barcode scanner, or type a Book ID (BK001 to BK085) and press **Enter**."
        )

        prefill_bid = st.session_state.get("prefill_book_id", "")
        if prefill_bid:
            st.info(f"Pre-selected book: **{prefill_bid}** ({catalog_ids.get(prefill_bid, '')}). Ready for checkout!")

        with st.form("borrow_barcode_form", clear_on_submit=True):
            input_bid = st.text_input(
                "Scan or enter Book ID:",
                value=prefill_bid,
                placeholder="e.g. BK001 (Press Enter to checkout)",
            )
            submit_borrow = st.form_submit_button("Borrow Book")

            if submit_borrow and input_bid.strip():
                clean_bid = input_bid.strip().upper()
                source_type = "scan" if (len(clean_bid) == 5 and clean_bid.startswith("BK")) else "typed"
                ok, msg, rec = borrow_book(current_sid, clean_bid, source=source_type)
                if ok:
                    st.session_state["last_borrowed_rec"] = rec
                    st.session_state.pop("borrow_error_msg", None)
                    st.session_state.pop("prefill_book_id", None)
                    st.rerun()
                else:
                    st.session_state["borrow_error_msg"] = msg
                    st.session_state.pop("last_borrowed_rec", None)
                    st.rerun()

        with st.expander("Scan with Camera (Webcam Barcode Reader)"):
            st.caption(
                "Point your camera at a printed Code128 barcode from `barcodes/` or `barcodes_sheet.html`. If camera reading is unavailable, the text box above remains fully operational."
            )
            try:
                cam_file = st.camera_input("Capture barcode image", key="borrow_webcam_input")
                if cam_file is not None:
                    decoded = decode_barcode_image(cam_file)
                    if decoded:
                        st.success(f"Barcode recognized: **{decoded}**")
                        if st.button(f"Confirm Borrow for {decoded}", key="cam_confirm_btn"):
                            ok, msg, rec = borrow_book(current_sid, decoded, source="scan")
                            if ok:
                                st.session_state["last_borrowed_rec"] = rec
                                st.session_state.pop("borrow_error_msg", None)
                                st.session_state.pop("prefill_book_id", None)
                                st.rerun()
                            else:
                                st.session_state["borrow_error_msg"] = msg
                                st.session_state.pop("last_borrowed_rec", None)
                                st.rerun()
                    else:
                        st.warning(
                            "No barcode could be decoded from this snapshot. Please ensure good lighting and steady focus, or type the Book ID above."
                        )
            except Exception as cam_ex:
                st.info(f"Camera reader notice: {cam_ex}. Manual ID entry above is available.")

        if "borrow_error_msg" in st.session_state:
            err_text = st.session_state["borrow_error_msg"]
            st.error(err_text)
            c_err1, c_err2 = st.columns([1, 4])
            with c_err1:
                if st.button("Dismiss", key="dismiss_borrow_err"):
                    st.session_state.pop("borrow_error_msg", None)
                    st.rerun()
            if "already on loan" in err_text:
                for bid_cand in catalog_ids.keys():
                    if bid_cand in err_text:
                        with c_err2:
                            if st.button(f"Place on Hold ({bid_cand})", key=f"place_hold_from_err_{bid_cand}"):
                                hok, hmsg, hrec = place_hold(current_sid, bid_cand)
                                if hok:
                                    st.session_state.pop("borrow_error_msg", None)
                                    st.toast(hmsg)
                                    st.rerun()
                                else:
                                    st.error(hmsg)
                        break

        # Confirmation card
        if "last_borrowed_rec" in st.session_state:
            rec = st.session_state["last_borrowed_rec"]
            meta = book_meta_map.get(rec["title"], {})
            b_author = meta.get("author", "Unknown Author")
            b_cover_id = covers_map.get(rec["title"])

            st.success(f"**Checkout Confirmed:** '{rec['title']}' has been issued to {rec['student_name']}.")
            with st.container():
                st.markdown('<div class="library-slip">', unsafe_allow_html=True)
                st.markdown("<h4 style='margin-top: 0; color: #D94E28; letter-spacing: 0.5px;'>Official Library Loan Receipt</h4>", unsafe_allow_html=True)
                col_c, col_d = st.columns([1, 5])
                with col_c:
                    st.markdown(render_cover_html(b_cover_id, rec["title"]), unsafe_allow_html=True)
                with col_d:
                    st.markdown(f"### {rec['title']}")
                    st.markdown(f"**Book ID:** <span class='badge-bkid'>{rec['book_id']}</span> &nbsp;|&nbsp; **Author:** {b_author}", unsafe_allow_html=True)
                    st.markdown(f"**Student:** {rec['student_name']} (`{rec['student_id']}`)")
                    st.markdown(f"**Borrowed At:** {rec['borrowed_at']}")
                    st.markdown(f"**Due Date:** <span style='color: #D94E28; font-weight: 700; font-size: 15px;'>{rec['due_at']}</span> *(14-day loan)*", unsafe_allow_html=True)
                    st.caption(f"Checkout Method: `{rec['source']}`")
                st.markdown('</div>', unsafe_allow_html=True)

                if st.button("Close Receipt", key="close_receipt_btn"):
                    st.session_state.pop("last_borrowed_rec", None)
                    st.rerun()

        st.markdown("---")

        # Active student loans view
        st.subheader("My Borrowed Books")
        student_loans = get_student_loans(current_sid)
        active_cnt = len(student_loans)
        st.caption(f"Active loans: **{active_cnt} / 3 maximum allowed**")

        if not student_loans:
            st.info("You currently have 0 books borrowed.")
        else:
            for l in student_loans:
                meta = book_meta_map.get(l["title"], {})
                b_author = meta.get("author", "Unknown Author")
                b_subj = meta.get("subject", "")
                b_cover_id = covers_map.get(l["title"])

                with st.container():
                    col_cov, col_info, col_act = st.columns([1, 5, 1.5])
                    with col_cov:
                        st.markdown(render_cover_html(b_cover_id, l["title"]), unsafe_allow_html=True)
                    with col_info:
                        st.markdown(
                            f"#### {l['title']} &nbsp; <span class='badge-bkid'>{l['book_id']}</span>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            f"**Author:** {b_author} &nbsp;|&nbsp; **Subject:** <span class='badge-subject'>{b_subj}</span>",
                            unsafe_allow_html=True,
                        )
                        # Idea 2: Urgency countdown badge
                        urgency_label, urgency_class, days_remaining = compute_due_urgency(l["due_at"])
                        st.markdown(
                            f"**Borrowed On:** {l['borrowed_at']} &nbsp;|&nbsp; **Due Date:** **{l['due_at']}** &nbsp; "
                            f"<span class='{urgency_class}'>{urgency_label}</span>",
                            unsafe_allow_html=True,
                        )
                        st.caption(f"Source: `{l['source']}`")
                    with col_act:
                        st.write("")
                        if st.button("Return Book", key=f"ret_btn_student_{l['id']}", use_container_width=True):
                            ok, msg, _ = return_book(loan_id=l["id"])
                            if ok:
                                st.toast(f"Returned '{l['title']}'!")
                                st.rerun()
                            else:
                                st.error(f"{msg}")
                        # Idea 2: Renew loan (+7 days)
                        if st.button("Renew (+7 Days)", key=f"renew_btn_{l['id']}", use_container_width=True):
                            rok, rmsg, rdue = renew_book_loan(l["id"], extension_days=7)
                            if rok:
                                st.toast(f"Loan extended: new due date is {rdue.split()[0]}!")
                                st.rerun()
                            else:
                                st.error(f"{rmsg}")
                    st.divider()

        # Section: My Reservations & Book Holds
        st.subheader("My Reservations & Book Holds")
        student_holds = get_student_holds(current_sid)
        st.caption(f"Active holds: **{len(student_holds)} / 3 maximum allowed**")

        if not student_holds:
            st.info("You currently have 0 active book holds. When a book you need is on loan, click 'Place on Hold' on its card to reserve your place in line.")
        else:
            for h in student_holds:
                meta = book_meta_map.get(h["title"], {})
                h_author = meta.get("author", "Unknown Author")
                h_subj = meta.get("subject", "")
                h_cover_id = covers_map.get(h["title"])
                is_ready = h["status"] == "Ready for Pickup"
                badge_html = '<span class="badge-hold-ready">Ready for Pickup</span>' if is_ready else '<span class="badge-hold-waiting">Waiting in Queue</span>'

                with st.container():
                    col_hcov, col_hinfo, col_hact = st.columns([1, 5, 1.5])
                    with col_hcov:
                        st.markdown(render_cover_html(h_cover_id, h["title"]), unsafe_allow_html=True)
                    with col_hinfo:
                        st.markdown(
                            f"#### {h['title']} &nbsp; <span class='badge-bkid'>{h['book_id']}</span> &nbsp; {badge_html}",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            f"**Author:** {h_author} &nbsp;|&nbsp; **Subject:** <span class='badge-subject'>{h_subj}</span>",
                            unsafe_allow_html=True,
                        )
                        st.caption(f"Hold Placed: {h['placed_at']}")
                    with col_hact:
                        st.write("")
                        if is_ready:
                            if st.button("Claim Book", key=f"claim_btn_holdlist_{h['id']}", use_container_width=True):
                                ok, msg, rec = borrow_book(current_sid, h["book_id"], source="typed")
                                if ok:
                                    st.session_state["last_borrowed_rec"] = rec
                                    st.session_state.pop("borrow_error_msg", None)
                                    st.toast(f"Checked out '{h['title']}'!")
                                    st.rerun()
                                else:
                                    st.error(msg)
                        else:
                            if st.button("Cancel Hold", key=f"cancel_btn_holdlist_{h['id']}", use_container_width=True):
                                cok, cmsg = cancel_hold(h["id"], current_sid)
                                if cok:
                                    st.toast("Hold cancelled.")
                                    st.rerun()
                                else:
                                    st.error(cmsg)
                    st.divider()

    # --------------------------------------------------------------------------
    # PAGE 3: HIDDEN GEMS
    # --------------------------------------------------------------------------
    elif view == "Hidden Gems":
        st.title("Hidden Gems")
        st.info(
            "Rarely borrowed does not mean low quality. These books are simply overlooked. Borrow counts are Demo data."
        )

        gems_df, p25 = get_hidden_gems(books_df)

        if len(gems_df) < 8:
            borrow_df = get_demo_borrowing_data(books_df)
            st.warning(
                f"Only {len(gems_df)} books qualified as Hidden Gems under the current criteria (minimum expected: 8)."
            )
            st.write(f"**Borrow count 25th percentile threshold:** {p25}")
            st.write("**Demo Borrow Count Distribution:**")
            st.dataframe(borrow_df["times_borrowed"].describe().to_frame().T)

        col_f1, col_f2 = st.columns([1, 2])
        with col_f1:
            all_subjects = ["All subjects"] + sorted(gems_df["subject"].unique().tolist())
            selected_subject = st.selectbox("Filter by Subject:", all_subjects)

        with col_f2:
            search_text = st.text_input(
                "Search within Hidden Gems:", placeholder="Type keywords, author, or title..."
            )

        filtered_gems = gems_df
        if selected_subject != "All subjects":
            filtered_gems = filtered_gems[filtered_gems["subject"] == selected_subject]

        if search_text.strip():
            kw = search_text.strip().lower()
            filtered_gems = filtered_gems[
                filtered_gems["title"].str.lower().str.contains(kw, regex=False)
                | filtered_gems["author"].str.lower().str.contains(kw, regex=False)
                | filtered_gems["description"].str.lower().str.contains(kw, regex=False)
                | filtered_gems["subject"].str.lower().str.contains(kw, regex=False)
            ]

        st.caption(f"Showing **{len(filtered_gems)}** of **{len(gems_df)}** qualifying Hidden Gems")

        if filtered_gems.empty:
            st.warning("No Hidden Gems match the selected subject or search keyword.")
        else:
            for idx, book in filtered_gems.iterrows():
                cover_id = covers_map.get(book["title"])
                bid = title_to_bid.get(book["title"], "BK---")

                # Requirement 1: Live availability badge
                is_on_loan = bid in loans_by_bid
                if is_on_loan:
                    due_str = loans_by_bid[bid]["due_at"].split()[0]
                    status_html = f'<span class="badge-loan">On Loan until {due_str}</span>'
                else:
                    status_html = '<span class="badge-avail">Available</span>'

                # Idea 3: Saved indicator badge (Zero emoji SVG)
                is_saved = bid in saved_books
                saved_badge_html = ""
                if is_saved:
                    saved_badge_html = (
                        '<span class="badge-saved-indicator">'
                        '<svg width="11" height="11" viewBox="0 0 24 24" fill="#D94E28" stroke="#D94E28" stroke-width="2" style="vertical-align: -1px; margin-right: 4px;">'
                        '<path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z"></path>'
                        '</svg>Saved</span>'
                    )

                with st.container():
                    col_cov, col_det = st.columns([1, 6])
                    with col_cov:
                        st.markdown(render_cover_html(cover_id, book["title"]), unsafe_allow_html=True)
                    with col_det:
                        dept_avg = dept_borrow_avg.get(book["subject"], 20.0)
                        borrow_diff = round((dept_avg - book["times_borrowed"]) / max(dept_avg, 1) * 100)
                        diff_text = f"{borrow_diff}% below department average" if borrow_diff > 0 else "at department baseline"
                        dept_badge_html = f'<span class="badge-dept-comp">Circulation: {book["times_borrowed"]} &bull; Dept Avg: {dept_avg:.1f} ({diff_text})</span>'

                        # Hold reservation status badge
                        hold_badge_html = ""
                        if bid in student_active_hold_bids:
                            h_info = student_active_hold_bids[bid]
                            if h_info["status"] == "Ready for Pickup":
                                hold_badge_html = '<span class="badge-hold-ready">Ready for Pickup</span>'
                            else:
                                hold_badge_html = '<span class="badge-hold-waiting">Hold: In Queue</span>'

                        st.markdown(
                            f"### {book['title']} &nbsp; <span class='badge-bkid'>{bid}</span> &nbsp; {status_html} {dept_badge_html} {hold_badge_html} {saved_badge_html}",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            f"**Author(s):** {book['author']} &nbsp;|&nbsp; **Subject:** <span class='badge-subject'>{book['subject']}</span>",
                            unsafe_allow_html=True,
                        )
                        # Idea 4: Editorial Key Topics Micro-Tags
                        st.markdown(
                            render_key_topics_html(book["title"], book["subject"], book.get("description", "")),
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            f"""<div class='gem-description-card'>
                                <div class='gem-desc-header'>Synopsis & Pedagogical Value</div>
                                <div class='gem-desc-body'>{html.escape(book['description'])}</div>
                            </div>""",
                            unsafe_allow_html=True,
                        )

                        col_act1, col_act2 = st.columns([1, 1])
                        with col_act1:
                            if not is_on_loan and bid != "BK---":
                                if st.button(f"Borrow ({bid})", key=f"quick_borrow_gem_{bid}_{idx}"):
                                    if st.session_state.get("student_logged_in", False):
                                        ok, msg, rec = borrow_book(st.session_state["student_id"], bid, source="typed")
                                        if ok:
                                            st.session_state["last_borrowed_rec"] = rec
                                            st.session_state.pop("borrow_error_msg", None)
                                            st.toast(f"Checked out '{book['title']}' ({bid})!")
                                            st.rerun()
                                        else:
                                            st.error(f"{msg}")
                                    else:
                                        st.session_state["prefill_book_id"] = bid
                                        st.session_state["redirect_notice"] = (
                                            f"Selected '{book['title']}' ({bid}). Please enter your Student ID on the "
                                            "**Borrow a Book** page to complete checkout."
                                        )
                                        st.info(
                                            f"**'{book['title']}' ({bid})** selected! Switch to the **Borrow a Book** "
                                            "page in the sidebar to log in and confirm."
                                        )
                            elif is_on_loan and bid != "BK---":
                                if st.session_state.get("student_logged_in", False):
                                    curr_sid = st.session_state["student_id"]
                                    if bid in student_active_hold_bids:
                                        h_info = student_active_hold_bids[bid]
                                        h_status = h_info["status"]
                                        if h_status == "Ready for Pickup":
                                            if st.button(f"Claim Hold ({bid})", key=f"claim_hold_gem_{bid}_{idx}", use_container_width=True):
                                                ok, msg, rec = borrow_book(curr_sid, bid, source="typed")
                                                if ok:
                                                    st.session_state["last_borrowed_rec"] = rec
                                                    st.session_state.pop("borrow_error_msg", None)
                                                    st.toast(f"Checked out reserved book '{book['title']}'!")
                                                    st.rerun()
                                                else:
                                                    st.error(msg)
                                        else:
                                            if st.button(f"Cancel Hold ({bid})", key=f"cancel_hold_gem_{bid}_{idx}", use_container_width=True):
                                                cok, cmsg = cancel_hold(h_info["id"], curr_sid)
                                                if cok:
                                                    st.toast(f"Hold on '{book['title']}' cancelled.")
                                                    st.rerun()
                                                else:
                                                    st.error(cmsg)
                                    else:
                                        if st.button(f"Place on Hold ({bid})", key=f"hold_btn_gem_{bid}_{idx}", use_container_width=True, help="Reserve this book. You will be notified on your dashboard when returned."):
                                            hok, hmsg, hrec = place_hold(curr_sid, bid)
                                            if hok:
                                                st.toast(hmsg)
                                                st.rerun()
                                            else:
                                                st.error(hmsg)
                                else:
                                    if st.button(f"Place on Hold ({bid})", key=f"hold_btn_gem_{bid}_{idx}", use_container_width=True):
                                        st.session_state["prefill_book_id"] = bid
                                        st.session_state["redirect_notice"] = (
                                            f"Selected '{book['title']}' ({bid}) for reservation. Please enter your Student ID on the "
                                            "**Borrow a Book** page to place your hold."
                                        )
                                        st.info(
                                            f"**'{book['title']}' ({bid})** selected for reservation! Switch to the **Borrow a Book** "
                                            "page in the sidebar to log in and place your hold."
                                        )
                        with col_act2:
                            if bid != "BK---":
                                if is_saved:
                                    if st.button("Saved in List", key=f"save_btn_gem_{bid}_{idx}", help="Click to remove from saved list"):
                                        saved_books.pop(bid, None)
                                        st.toast(f"Removed '{book['title']}' from saved list")
                                        st.rerun()
                                else:
                                    if st.button("Save to List", key=f"save_btn_gem_{bid}_{idx}", help="Save to reading list in sidebar"):
                                        saved_books[bid] = {
                                            "title": book["title"],
                                            "author": book.get("author", ""),
                                            "subject": book.get("subject", ""),
                                        }
                                        st.toast(f"Saved '{book['title']}' to your reading list!")
                                        st.rerun()
                    st.divider()

    # --------------------------------------------------------------------------
    # PAGE 4:  LIBRARIAN VIEW
    # --------------------------------------------------------------------------
    elif view == "Librarian View":
        if not st.session_state.get("librarian_authenticated", False):
            st.title("Librarian Access Restricted")
            st.info(
                "The Librarian View contains collection analytics, search traffic logs, and audit tools reserved exclusively for library staff."
            )

            with st.container():
                st.markdown("### Staff Authentication")
                st.write("Please enter the librarian password to unlock this page:")

                with st.form("librarian_password_form"):
                    entered_pwd = st.text_input(
                        "Librarian Password:", type="password", placeholder="Enter password..."
                    )
                    submit_button = st.form_submit_button("Unlock Librarian View")

                    if submit_button:
                        librarian_password = os.environ.get("LIBRARIAN_PASSWORD", "demo")
                        if entered_pwd == librarian_password:
                            st.session_state["librarian_authenticated"] = True
                            st.success("Password verified. Unlocking dashboard...")
                            st.rerun()
                        else:
                            st.error("Incorrect password. Access denied.")
            return

        st.title("Librarian View: Collection Health & Search Audit")
        st.warning(
            "**Demo data**: Borrowing numbers shown below are simulated for demonstration. All catalog views are read-only."
        )

        with st.spinner("Analyzing catalog discovery and student search demand..."):
            catalog_df, zero_demand_df = get_librarian_analytics()

        inactive_df = catalog_df[catalog_df["times_borrowed"] <= 1]
        active_df = catalog_df[catalog_df["times_borrowed"] > 1]
        unfound_df = catalog_df[(catalog_df["times_borrowed"] <= 1) & (catalog_df["search_appearances"] == 0)]

        total_books = len(catalog_df)
        total_active = len(active_df)
        total_inactive = len(inactive_df)
        desc_completeness = (catalog_df["description"].str.strip() != "").mean() * 100
        search_discovery_rate = (catalog_df["search_appearances"] > 0).mean() * 100

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total Catalog Books", total_books)
        m2.metric("Active Borrowed (Demo data)", total_active)
        m3.metric(
            "Underutilized / Inactive (Demo data)", total_inactive, help="Books with <= 1 demo borrow"
        )
        m4.metric(
            "Search Discoverability Rate (Demo data)",
            f"{search_discovery_rate:.1f}%",
            help="% of books that appeared in top-3 student searches in the demo log",
        )
        m5.metric(
            "Description Completeness",
            f"{desc_completeness:.1f}%",
            help="% of books with indexed descriptions",
        )

        st.write("")

        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            [
                "Catalog Health & Analytics",
                "Catalog Audit & Likely Reason",
                "Search Demand & Acquisition Gaps",
                "Live Circulation (Demo)",
                "Student Feedback",
            ]
        )

        # TAB 1: Charts & Analytics
        with tab1:
            st.subheader("Catalog Health Overview")
            chart_view_mode = st.radio(
                "Display Format:",
                options=["Pie Chart", "Bar Graph", "Tabular Column"],
                index=0,
                horizontal=True,
                help="Select your preferred visualization format. Defaults to Pie Chart.",
            )

            subj_series = catalog_df["subject"].value_counts()
            top_n = 8
            top_subj = subj_series.head(top_n)
            other_subj_count = subj_series.iloc[top_n:].sum()
            if other_subj_count > 0:
                pie_subj_series = pd.concat([top_subj, pd.Series({"Other Departments": other_subj_count})])
            else:
                pie_subj_series = top_subj

            df_subj = pd.DataFrame(
                {"Department": pie_subj_series.index, "Book Count": pie_subj_series.values}
            )
            df_subj["Percentage"] = (df_subj["Book Count"] / total_books * 100).round(1)

            diag_books = catalog_df[catalog_df["status_category"] != "Active & Borrowed"]
            cat_counts = diag_books["status_category"].value_counts()
            df_diag = pd.DataFrame({"Likely Reason": cat_counts.index, "Book Count": cat_counts.values})
            total_diag_count = len(diag_books)
            df_diag["Percentage"] = (df_diag["Book Count"] / max(total_diag_count, 1) * 100).round(1)

            c_left, c_right = st.columns([1, 1])

            if "Pie Chart" in chart_view_mode:
                with c_left:
                    st.markdown("#### Books per Department / Subject (Pie Chart)")
                    st.caption("Distribution of catalog titles across academic disciplines.")
                    pie_subj = (
                        alt.Chart(df_subj)
                        .mark_arc(innerRadius=0, stroke="#0D0F0E", strokeWidth=1.5)
                        .encode(
                            theta=alt.Theta(field="Book Count", type="quantitative", stack=True),
                            color=alt.Color(
                                field="Department",
                                type="nominal",
                                scale=alt.Scale(
                                    range=[
                                        "#D94E28", "#52D17C", "#38BDF8", "#F59E0B", "#A855F7",
                                        "#EC4899", "#14B8A6", "#E11D48", "#6366F1",
                                    ]
                                ),
                                sort=alt.SortField("Book Count", order="descending"),
                                legend=alt.Legend(title="Department", orient="bottom", columns=2),
                            ),
                            tooltip=[
                                alt.Tooltip("Department:N", title="Department / Subject"),
                                alt.Tooltip("Book Count:Q", title="Total Books"),
                                alt.Tooltip("Percentage:Q", title="Share (%)", format=".1f"),
                            ],
                        )
                        .properties(height=380)
                    )
                    st.altair_chart(pie_subj, use_container_width=True)

                with c_right:
                    st.markdown("#### Inactive Inventory Diagnostic (Pie Chart)")
                    st.caption(
                        rf"Categorizing **{total_diag_count} catalog audit books** with diagnostic flags (Demo data):"
                    )
                    pie_diag = (
                        alt.Chart(df_diag)
                        .mark_arc(innerRadius=0, stroke="#0D0F0E", strokeWidth=1.5)
                        .encode(
                            theta=alt.Theta(field="Book Count", type="quantitative", stack=True),
                            color=alt.Color(
                                field="Likely Reason",
                                type="nominal",
                                scale=alt.Scale(
                                    range=["#EF4444", "#D94E28", "#F59E0B", "#38BDF8", "#71717A"]
                                ),
                                sort=alt.SortField("Book Count", order="descending"),
                                legend=alt.Legend(title="Diagnostic Category", orient="bottom", columns=1),
                            ),
                            tooltip=[
                                alt.Tooltip("Likely Reason:N", title="Likely Reason"),
                                alt.Tooltip("Book Count:Q", title="Books Affected"),
                                alt.Tooltip("Percentage:Q", title="Share of Inactive (%)", format=".1f"),
                            ],
                        )
                        .properties(height=380)
                    )
                    st.altair_chart(pie_diag, use_container_width=True)

            elif "Bar Graph" in chart_view_mode:
                with c_left:
                    st.markdown("#### Books per Department / Subject (Bar Graph)")
                    st.caption("Distribution of catalog titles across academic disciplines.")
                    bar_subj = (
                        alt.Chart(df_subj)
                        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                        .encode(
                            x=alt.X("Book Count:Q", title="Number of Books"),
                            y=alt.Y("Department:N", sort="-x", title="Department / Subject"),
                            color=alt.Color(
                                "Department:N",
                                legend=None,
                                scale=alt.Scale(
                                    range=[
                                        "#D94E28", "#52D17C", "#38BDF8", "#F59E0B", "#A855F7",
                                        "#EC4899", "#14B8A6", "#E11D48", "#6366F1",
                                    ]
                                ),
                            ),
                            tooltip=[
                                alt.Tooltip("Department:N", title="Department / Subject"),
                                alt.Tooltip("Book Count:Q", title="Total Books"),
                                alt.Tooltip("Percentage:Q", title="Share (%)", format=".1f"),
                            ],
                        )
                        .properties(height=380)
                    )
                    st.altair_chart(bar_subj, use_container_width=True)

                with c_right:
                    st.markdown("#### Inactive Inventory Diagnostic (Bar Graph)")
                    st.caption(
                        rf"Categorizing **{total_diag_count} catalog audit books** with diagnostic flags (Demo data):"
                    )
                    bar_diag = (
                        alt.Chart(df_diag)
                        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                        .encode(
                            x=alt.X(
                                "Book Count:Q", title="Number of Books", axis=alt.Axis(tickMinStep=1)
                            ),
                            y=alt.Y("Likely Reason:N", sort="-x", title="Diagnostic Reason"),
                            color=alt.Color(
                                "Likely Reason:N",
                                legend=None,
                                scale=alt.Scale(
                                    range=["#EF4444", "#D94E28", "#F59E0B", "#38BDF8", "#71717A"]
                                ),
                            ),
                            tooltip=[
                                alt.Tooltip("Likely Reason:N", title="Likely Reason"),
                                alt.Tooltip("Book Count:Q", title="Books Affected"),
                                alt.Tooltip("Percentage:Q", title="Share of Inactive (%)", format=".1f"),
                            ],
                        )
                        .properties(height=380)
                    )
                    st.altair_chart(bar_diag, use_container_width=True)

            else:
                with c_left:
                    st.markdown("#### Books per Department / Subject (Tabular Column)")
                    st.caption("Distribution of catalog titles across academic disciplines.")
                    df_subj_full = pd.DataFrame(
                        {
                            "Department / Subject": subj_series.index,
                            "Book Count": subj_series.values,
                            "Catalog Share": [f"{v / total_books * 100:.1f}%" for v in subj_series.values],
                        }
                    )
                    st.dataframe(df_subj_full, use_container_width=True, height=380, hide_index=True)

                with c_right:
                    st.markdown("#### Inactive Inventory Diagnostic (Tabular Column)")
                    st.caption(
                        rf"Categorizing **{total_diag_count} catalog audit books** with diagnostic flags (Demo data):"
                    )
                    remediation_guide = {
                        "Duplicate Edition": "Consolidate duplicate records; check syllabus version and student preference",
                        "Missing Description": "Add book summary & topic keywords to catalog metadata",
                        "Zero Search Demand": "Curriculum review: evaluate obsolete topic or niche field",
                        "Found But Not Borrowed": "Inspect physical copy condition / review syllabus requirement",
                    }
                    df_diag_table = pd.DataFrame(
                        {
                            "Likely Reason": df_diag["Likely Reason"],
                            "Books": df_diag["Book Count"],
                            "Share": [f"{p:.1f}%" for p in df_diag["Percentage"]],
                            "Recommended Action": [
                                remediation_guide.get(r, "Review record") for r in df_diag["Likely Reason"]
                            ],
                        }
                    )
                    st.dataframe(df_diag_table, use_container_width=True, height=380, hide_index=True)

            st.divider()
            st.markdown("#### Key Collection Takeaways")
            k1, k2, k3 = st.columns(3)

            empty_desc_books = catalog_df[catalog_df["description"].str.strip() == ""]["title"].tolist()
            zero_search_books = catalog_df[catalog_df["status_category"] == "Zero Search Demand"][
                "title"
            ].tolist()
            found_unborrowed = catalog_df[catalog_df["status_category"] == "Found But Not Borrowed"]
            dup_editions = catalog_df[catalog_df["status_category"] == "Duplicate Edition"]
            active_books = catalog_df[catalog_df["status_category"] == "Active & Borrowed"]

            empty_desc_str = ", ".join(f"*{t}*" for t in empty_desc_books) if empty_desc_books else "None"
            zero_search_str = ", ".join(f"*{t}*" for t in zero_search_books) if zero_search_books else "None"
            found_unborrowed_str = (
                ", ".join(f"*{t}*" for t in found_unborrowed["title"])
                if not found_unborrowed.empty
                else "None"
            )
            dup_str = ", ".join(f"*{t}*" for t in dup_editions["title"]) if not dup_editions.empty else "None"
            top_active_subjects = active_books["subject"].value_counts().head(4).index.tolist()
            top_subj_str = ", ".join(top_active_subjects) if top_active_subjects else "None"

            with k1:
                st.markdown(
                    f"""<div class="audit-kpi-card alert">
                        <div class="audit-kpi-title">Books Students Cannot Find</div>
                        <div class="audit-kpi-body">
                            &bull; <strong>{len(unfound_df)} books</strong> have 0 top-3 impressions in search log.<br/>
                            &bull; <strong>{len(empty_desc_books)} book(s)</strong> have empty descriptions: {empty_desc_str}.<br/>
                            &bull; <strong>{len(zero_search_books)} book(s)</strong> have zero search demand: {zero_search_str}.
                        </div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f"""<div class="audit-kpi-card warning">
                        <div class="audit-kpi-title">Underutilized & Duplicate Editions</div>
                        <div class="audit-kpi-body">
                            &bull; <strong>{len(found_unborrowed)} book(s)</strong> appeared in top-3 search results but were rarely borrowed: {found_unborrowed_str}.<br/>
                            &bull; <strong>{len(dup_editions)} book(s)</strong> are duplicate editions flagged across collection: {dup_str}.
                        </div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with k3:
                st.markdown(
                    f"""<div class="audit-kpi-card success">
                        <div class="audit-kpi-title">Healthy Active Collection</div>
                        <div class="audit-kpi-body">
                            &bull; <strong>{len(active_books)} of {total_books} books ({len(active_books)/total_books*100:.1f}%)</strong> are active and regularly borrowed.<br/>
                            &bull; Top departments by active books: {top_subj_str}.
                        </div>
                    </div>""",
                    unsafe_allow_html=True,
                )

        # TAB 2: Full Catalog Audit
        with tab2:
            st.subheader("Catalog Audit: Discoverability & Likely Reason")
            st.caption(
                "Read-only view showing every book in the library, its search discovery frequency (Demo data), and diagnosis for why it is active or overlooked."
            )

            st.markdown("#### Duplicate Editions in Collection")
            dup_map = find_duplicate_editions(catalog_df)
            if dup_map:
                for dup_t, main_t in dup_map.items():
                    dup_author = book_meta_map.get(dup_t, {}).get("author", "")
                    main_author = book_meta_map.get(main_t, {}).get("author", "")
                    dup_borrows = borrow_lookup.get(dup_t, 0)
                    main_borrows = borrow_lookup.get(main_t, 0)
                    st.markdown(
                        f"- **Duplicate Edition:** *{dup_t}* ({dup_borrows} borrows, Author: {dup_author})  \n"
                        f"  ↳ **Main Edition:** *{main_t}* ({main_borrows} borrows, Author: {main_author})"
                    )
            else:
                st.caption("No duplicate editions detected.")
            st.divider()

            status_counts = catalog_df["status_category"].value_counts()
            active_count = int(status_counts.get("Active & Borrowed", 0))
            dup_count = int(status_counts.get("Duplicate Edition", 0))
            missing_desc_count = int(status_counts.get("Missing Description", 0))
            zero_search_count = int(status_counts.get("Zero Search Demand", 0))
            found_unborrowed_count = int(status_counts.get("Found But Not Borrowed", 0))
            inactive_count = len(inactive_df)

            f_col1, f_col2 = st.columns([2, 3])
            with f_col1:
                filter_choice = st.selectbox(
                    "Filter Catalog View:",
                    [
                        f"All Catalog Books ({total_books})",
                        f"Active & Borrowed ({active_count})",
                        f"Duplicate Editions ({dup_count})",
                        f"Missing Description ({missing_desc_count})",
                        f"Zero Search Demand ({zero_search_count})",
                        f"Found But Not Borrowed ({found_unborrowed_count})",
                        f"Overlooked / Inactive Books Only (<= 1 borrow) ({inactive_count})",
                    ],
                )
            with f_col2:
                search_filter = st.text_input(
                    "Filter by title, author, or keyword in table:", placeholder="Type to filter rows..."
                )

            if "Active & Borrowed" in filter_choice:
                view_df = catalog_df[catalog_df["status_category"] == "Active & Borrowed"]
            elif "Duplicate Editions" in filter_choice:
                view_df = catalog_df[catalog_df["status_category"] == "Duplicate Edition"]
            elif "Missing Description" in filter_choice:
                view_df = catalog_df[catalog_df["status_category"] == "Missing Description"]
            elif "Zero Search Demand" in filter_choice:
                view_df = catalog_df[catalog_df["status_category"] == "Zero Search Demand"]
            elif "Found But Not Borrowed" in filter_choice:
                view_df = catalog_df[catalog_df["status_category"] == "Found But Not Borrowed"]
            elif "Overlooked / Inactive" in filter_choice:
                view_df = inactive_df
            else:
                view_df = catalog_df

            if search_filter.strip():
                kw = search_filter.strip().lower()
                view_df = view_df[
                    view_df["title"].str.lower().str.contains(kw, regex=False)
                    | view_df["author"].str.lower().str.contains(kw, regex=False)
                    | view_df["subject"].str.lower().str.contains(kw, regex=False)
                    | view_df["likely_reason"].str.lower().str.contains(kw, regex=False)
                ]

            display_cols = [
                "title",
                "author",
                "subject",
                "times_borrowed",
                "search_appearances",
                "status_category",
                "likely_reason",
            ]
            display_df = view_df[display_cols].rename(
                columns={
                    "title": "Book Title",
                    "author": "Author(s)",
                    "subject": "Subject",
                    "times_borrowed": "Borrows (Demo data)",
                    "search_appearances": "Search Appearances (Top 3) (Demo data)",
                    "status_category": "Status Category",
                    "likely_reason": "Likely reason",
                }
            )
            display_df["Action Recommended"] = view_df["status_category"].map(lambda sc: get_audit_action_metadata(sc)[0])

            display_df.insert(
                0, "Cover", display_df["Book Title"].map(lambda t: get_cover_url(covers_map.get(t)))
            )
            audit_display_mode = st.radio(
                "Display Format:", ["Table View", "Card View"], horizontal=True, key="audit_display_mode"
            )

            if audit_display_mode == "Table View":
                st.dataframe(
                    display_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Cover": st.column_config.ImageColumn("Cover", width="small"),
                        "Book Title": st.column_config.TextColumn("Book Title", width="large"),
                        "Author(s)": st.column_config.TextColumn("Author(s)", width="medium"),
                        "Subject": st.column_config.TextColumn("Subject", width="medium"),
                        "Borrows (Demo data)": st.column_config.NumberColumn(
                            "Borrows (Demo data)", format="%d"
                        ),
                        "Search Appearances (Top 3) (Demo data)": st.column_config.NumberColumn(
                            "Search Appearances (Top 3) (Demo data)", format="%d"
                        ),
                        "Status Category": st.column_config.TextColumn("Status Category", width="medium"),
                        "Likely reason": st.column_config.TextColumn("Likely reason", width="large"),
                        "Action Recommended": st.column_config.TextColumn("Action Recommended", width="medium"),
                    },
                )
            else:
                for _, book in view_df.iterrows():
                    cover_id = covers_map.get(book["title"])
                    with st.container():
                        col_cov, col_det = st.columns([1, 6])
                        with col_cov:
                            st.markdown(render_cover_html(cover_id, book["title"]), unsafe_allow_html=True)
                        with col_det:
                            action_text, action_cls = get_audit_action_metadata(book['status_category'])
                            st.markdown(
                                f"#### {book['title']} &nbsp; <span class='badge-action-audit {action_cls}'>{action_text}</span>",
                                unsafe_allow_html=True,
                            )
                            st.markdown(
                                f"**Author(s):** {book['author']} &nbsp;|&nbsp; **Subject:** {book['subject']}"
                            )
                            st.caption(
                                f"Borrowed {book['times_borrowed']} times (Demo data) &nbsp;|&nbsp; Top-3 Search Impressions: {book['search_appearances']}"
                            )
                            st.markdown(
                                f"**Status Category:** {book['status_category']} &nbsp;|&nbsp; **Likely reason:** {book['likely_reason']}"
                            )
                        st.divider()

            export_df = display_df.drop(columns=["Cover"])
            csv_data = export_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Audit Report (CSV)",
                data=csv_data,
                file_name="librarian_overlooked_books_audit.csv",
                mime="text/csv",
            )

        # TAB 3: Acquisition Gaps
        with tab3:
            st.subheader("Student Search Demand & Acquisition Gaps (Demo data)")
            st.write(
                "When a student searches for a topic and receives **'No good match in the library'**, "
                "it signals an unmet search demand. Below are zero-result queries recorded from the demo search log. "
                "Acquisition is recommended only if a topic was searched at least 3 times; otherwise 'Not enough demand yet' is shown."
            )

            enhanced_zero_df = zero_demand_df.copy()
            if not enhanced_zero_df.empty:
                enhanced_zero_df.insert(
                    0,
                    "Acquisition Priority",
                    enhanced_zero_df["Times searched (Demo data)"].map(
                        lambda n: "Priority 1 (High Demand)" if n >= 3 else "Priority 2 (Emerging / Monitor)"
                    ),
                )

            st.dataframe(
                enhanced_zero_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Acquisition Priority": st.column_config.TextColumn(
                        "Acquisition Priority", width="medium"
                    ),
                    "Student Search Query": st.column_config.TextColumn(
                        "Student Search Query", width="medium"
                    ),
                    "Times searched (Demo data)": st.column_config.NumberColumn(
                        "Times searched (Demo data)", format="%d"
                    ),
                    "Search Outcome": st.column_config.TextColumn("Search Outcome", width="medium"),
                    "Identified Subject Gap": st.column_config.TextColumn(
                        "Identified Subject Gap", width="medium"
                    ),
                    "Recommended Collection Action": st.column_config.TextColumn(
                        "Recommended Collection Action", width="large"
                    ),
                },
            )

            st.markdown("---")
            st.markdown("#### Collection Development Advice for Librarians")

            if not zero_demand_df.empty:
                rec_acq = zero_demand_df[
                    zero_demand_df["Recommended Collection Action"].str.startswith("Recommend acquisition")
                ]
                low_demand = zero_demand_df[
                    zero_demand_df["Recommended Collection Action"] == "Not enough demand yet"
                ]
            else:
                rec_acq = pd.DataFrame()
                low_demand = pd.DataFrame()

            empty_desc_books = catalog_df[catalog_df["description"].str.strip() == ""]["title"].tolist()

            advice_lines = []
            if not rec_acq.empty:
                rec_topics = [
                    f"**{r['Student Search Query']}** ({r['Identified Subject Gap']}, {r['Times searched (Demo data)']} searches)"
                    for _, r in rec_acq.iterrows()
                ]
                advice_lines.append(
                    f"1. **High Student Demand Gaps**: Prioritize acquisition for topics meeting the demand threshold (>= 3 searches): {', '.join(rec_topics)}."
                )
            else:
                advice_lines.append(
                    "1. **High Student Demand Gaps**: No queries currently exceed the acquisition threshold (>= 3 searches)."
                )

            if not low_demand.empty:
                low_topics = [
                    f"*{r['Student Search Query']}* ({r['Times searched (Demo data)']} search{'es' if r['Times searched (Demo data)'] > 1 else ''})"
                    for _, r in low_demand.iterrows()
                ]
                advice_lines.append(
                    f"2. **Monitor Emerging Queries**: Queries with fewer than 3 searches do not yet have sufficient volume to justify immediate purchase: {', '.join(low_topics)}."
                )
            else:
                advice_lines.append(
                    "2. **Monitor Emerging Queries**: Continue logging zero-result searches to detect emerging trends."
                )

            if empty_desc_books:
                desc_titles = ", ".join(f"*{t}*" for t in empty_desc_books)
                advice_lines.append(
                    f"3. **Fix Missing Metadata First**: Before purchasing replacements for inactive books, add description text for books currently missing descriptions in the catalog: {desc_titles}. Rich descriptions restore search discoverability."
                )
            else:
                advice_lines.append(
                    "3. **Catalog Metadata**: All books in the catalog currently have complete descriptions."
                )

            st.markdown("\n\n".join(advice_lines))

        # TAB 4: Live Circulation
        with tab4:
            st.subheader("Live Circulation: Demo-recorded loans (fake student IDs)")
            st.write(
                "Monitor real-time borrowing activity logged through the self-service **Borrow a Book** desk. "
                "All student identities and loans shown here are demo data."
            )

            circ_stats = get_circulation_stats()
            all_loans = get_all_loans()
            all_active_holds = get_all_active_holds()

            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            col_m1.metric(
                "Borrowed Today",
                circ_stats["borrowed_today"],
                help="Number of books borrowed on today's calendar date",
            )
            col_m2.metric(
                "Total Active Loans",
                circ_stats["total_loans"],
                help="Total books currently checked out across all demo students",
            )
            col_m3.metric(
                "Borrowing Students",
                len(circ_stats["loans_per_student"]),
                help="Count of distinct demo students with active loans",
            )
            col_m4.metric(
                "Active Holds",
                len(all_active_holds),
                help="Count of active book reservations waiting or ready for pickup",
            )

            st.markdown("---")

            st.markdown("#### Demo Circulation Controls")
            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                if st.button(
                    "Load 5 demo students",
                    help="Seeds a scripted batch of 8 loans for student01–student05 across different subjects, including 3 Hidden Gems (BK014, BK020, BK024).",
                ):
                    ok, msg, _ = seed_demo_loans()
                    if ok:
                        st.success(f"{msg}")
                        st.rerun()
                    else:
                        st.error(f"{msg}")

            with btn_col2:
                confirm_clear = st.checkbox(
                    "Confirm clearing all active demo loans", key="confirm_clear_demo_loans"
                )
                if st.button(
                    "Clear demo loans",
                    disabled=not confirm_clear,
                    help="Clears all active loan records from circulation.db.",
                ):
                    ok, msg = clear_demo_loans()
                    if ok:
                        st.success(f"{msg}")
                        st.rerun()
                    else:
                        st.error(f"{msg}")

            st.markdown("---")

            # Staff Check-In Desk (Requirement 3)
            st.markdown("#### Staff Check-In / Return Desk")
            if all_loans:
                staff_c1, staff_c2 = st.columns([3, 1])
                with staff_c1:
                    loan_opts = {
                        f"Loan #{l['id']} · {l['book_id']}: {l['title']} (Student: {l['student_id']})": l["id"]
                        for l in all_loans
                    }
                    sel_label = st.selectbox(
                        "Select active loan to return / check in:",
                        options=list(loan_opts.keys()),
                        key="staff_checkin_selector",
                    )
                with staff_c2:
                    st.write("")
                    st.write("")
                    if st.button("Process Check-In", key="staff_process_return_btn", use_container_width=True):
                        target_id = loan_opts[sel_label]
                        ok, msg, rec = return_book(loan_id=target_id)
                        if ok:
                            st.success(f"{msg}")
                            st.rerun()
                        else:
                            st.error(f"{msg}")
            else:
                st.caption("No active loans available for check-in.")

            st.markdown("---")

            st.markdown("#### Latest Loans")
            if all_loans:
                loans_df = pd.DataFrame(all_loans)
                display_loans_df = pd.DataFrame(
                    {
                        "Loan ID": loans_df["id"],
                        "Student ID": loans_df["student_id"],
                        "Book ID": loans_df["book_id"],
                        "Book Title": loans_df["title"],
                        "Borrowed At": loans_df["borrowed_at"],
                        "Due Date": loans_df["due_at"],
                        "Source": loans_df["source"],
                    }
                )

                st.dataframe(
                    display_loans_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Loan ID": st.column_config.NumberColumn("Loan ID", width="small"),
                        "Student ID": st.column_config.TextColumn("Student ID", width="small"),
                        "Book ID": st.column_config.TextColumn("Book ID", width="small"),
                        "Book Title": st.column_config.TextColumn("Book Title", width="large"),
                        "Borrowed At": st.column_config.TextColumn("Borrowed At", width="medium"),
                        "Due Date": st.column_config.TextColumn("Due Date", width="medium"),
                        "Source": st.column_config.TextColumn("Source", width="small"),
                    },
                )

                csv_loans_bytes = display_loans_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Live Loans Report (CSV)",
                    data=csv_loans_bytes,
                    file_name="live_circulation_loans.csv",
                    mime="text/csv",
                )
            else:
                st.info(
                    "No active loans recorded in circulation.db. Click 'Load 5 demo students' above or borrow books via the 'Borrow a Book' page."
                )

            st.markdown("---")

            st.markdown("#### Active Reservation Queue & Book Holds")
            st.caption("Active reservation holds placed by students on books currently in circulation.")
            if all_active_holds:
                holds_df = pd.DataFrame(all_active_holds)
                display_holds_df = pd.DataFrame(
                    {
                        "Hold ID": holds_df["id"],
                        "Book ID": holds_df["book_id"],
                        "Book Title": holds_df["title"],
                        "Student ID": holds_df["student_id"],
                        "Student Name": holds_df["student_name"],
                        "Status": holds_df["status"],
                        "Placed At": holds_df["placed_at"],
                        "Ready Since": holds_df["notified_at"].fillna("—") if "notified_at" in holds_df.columns else "—",
                    }
                )

                st.dataframe(
                    display_holds_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Hold ID": st.column_config.NumberColumn("Hold ID", width="small"),
                        "Book ID": st.column_config.TextColumn("Book ID", width="small"),
                        "Book Title": st.column_config.TextColumn("Book Title", width="large"),
                        "Student ID": st.column_config.TextColumn("Student ID", width="small"),
                        "Student Name": st.column_config.TextColumn("Student Name", width="medium"),
                        "Status": st.column_config.TextColumn("Status", width="medium"),
                        "Placed At": st.column_config.TextColumn("Placed At", width="medium"),
                        "Ready Since": st.column_config.TextColumn("Ready Since", width="medium"),
                    },
                )

                csv_holds_bytes = display_holds_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Active Holds Report (CSV)",
                    data=csv_holds_bytes,
                    file_name="active_circulation_holds.csv",
                    mime="text/csv",
                )
            else:
                st.info("No active reservation holds in queue.")

            st.markdown("---")

            stat_c1, stat_c2 = st.columns(2)
            with stat_c1:
                st.markdown("#### Loans per Student")
                if not circ_stats["loans_per_student"].empty:
                    st.dataframe(
                        circ_stats["loans_per_student"],
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Student ID": st.column_config.TextColumn("Student ID", width="medium"),
                            "Student Name": st.column_config.TextColumn("Student Name", width="medium"),
                            "Active Loans": st.column_config.NumberColumn("Active Loans", format="%d"),
                        },
                    )
                else:
                    st.caption("No active loans per student.")

            with stat_c2:
                st.markdown("#### Most Borrowed Books")
                if not circ_stats["most_borrowed_books"].empty:
                    st.dataframe(
                        circ_stats["most_borrowed_books"],
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Book ID": st.column_config.TextColumn("Book ID", width="small"),
                            "Book Title": st.column_config.TextColumn("Book Title", width="large"),
                            "Loans": st.column_config.NumberColumn("Loans", format="%d"),
                        },
                    )
                else:
                    st.caption("No books currently checked out.")

        # TAB 5: Student Feedback
        with tab5:
            st.subheader("Student Feedback & Patron Input")
            st.caption(
                "Live feedback and collection requests submitted by students from the sidebar feedback desk. Stored persistently in SQLite."
            )

            feedbacks = get_all_feedbacks()
            fb_count = len(feedbacks)

            col_m1, col_m2, col_m3 = st.columns(3)
            with col_m1:
                col_m1.metric("Total Submissions", fb_count)
            with col_m2:
                latest_ts = feedbacks[0]["submitted_at"] if feedbacks else "None"
                col_m2.metric("Latest Submission", latest_ts.split()[0] if " " in latest_ts else latest_ts)
            with col_m3:
                cats = set(f["category"] for f in feedbacks)
                col_m3.metric("Feedback Categories", len(cats))

            st.divider()

            if not feedbacks:
                st.info(
                    "No student feedback submitted yet. Students can submit suggestions and feedback using the "
                    "feedback box at the bottom of the left sidebar."
                )
            else:
                f_top_col1, f_top_col2 = st.columns([2, 3])
                with f_top_col1:
                    filter_cats = ["All Categories"] + sorted(list(set(f["category"] for f in feedbacks)))
                    selected_cat = st.selectbox("Filter by Category:", filter_cats, key="fb_filter_cat")
                with f_top_col2:
                    fb_search = st.text_input(
                        "Search feedback text or student:", placeholder="Filter by keyword...", key="fb_search_kw"
                    )

                filtered_fb = feedbacks
                if selected_cat != "All Categories":
                    filtered_fb = [f for f in filtered_fb if f["category"] == selected_cat]
                if fb_search.strip():
                    kw = fb_search.strip().lower()
                    filtered_fb = [
                        f
                        for f in filtered_fb
                        if kw in f["message"].lower()
                        or kw in f["student_name"].lower()
                        or kw in f["student_id"].lower()
                    ]

                st.caption(f"Showing **{len(filtered_fb)}** of **{fb_count}** feedbacks")

                for fb in filtered_fb:
                    with st.container():
                        st.markdown(
                            f"""
                            <div class="feedback-display-card">
                                <div class="feedback-header-row">
                                    <span class="badge-feedback-cat">{html.escape(fb['category'])}</span>
                                    <span class="feedback-time">{html.escape(fb['submitted_at'])}</span>
                                </div>
                                <div class="feedback-message-body">"{html.escape(fb['message'])}"</div>
                                <div class="feedback-patron-row">
                                    <span class="feedback-patron-label">Submitted by:</span>
                                    <span class="feedback-patron-name">{html.escape(fb['student_name'])}</span>
                                    <span class="badge-bkid">{html.escape(fb['student_id'])}</span>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        c_act1, c_act2 = st.columns([6, 1])
                        with c_act2:
                            if st.button("Delete", key=f"del_fb_{fb['id']}", help="Remove this feedback record"):
                                delete_feedback(fb["id"])
                                st.toast("Feedback removed.")
                                st.rerun()

                st.divider()
                fb_df = pd.DataFrame(feedbacks)
                csv_data = fb_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Feedback Log (CSV)",
                    data=csv_data,
                    file_name="student_library_feedback.csv",
                    mime="text/csv",
                )

            with st.expander("Feedback Management Options", expanded=False):
                c_opt1, c_opt2 = st.columns(2)
                with c_opt1:
                    if st.button("Add Sample Demo Feedback", help="Inserts a sample student feedback entry for testing"):
                        submit_feedback(
                            category="Book Suggestion",
                            message="Please consider adding more physical copies of 'Designing Data-Intensive Applications' by Martin Kleppmann.",
                            student_id="student01",
                            student_name="Alex Chen",
                        )
                        st.toast("Sample feedback added.")
                        st.rerun()
                with c_opt2:
                    confirm_clear_fb = st.checkbox("Confirm clearing all student feedback", key="chk_clear_all_fb")
                    if st.button("Clear All Feedbacks", disabled=not confirm_clear_fb):
                        clear_all_feedbacks()
                        st.toast("All feedback cleared.")
                        st.rerun()




if __name__ == "__main__":
    main()
