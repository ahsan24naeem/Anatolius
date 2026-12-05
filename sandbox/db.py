"""SQLite mock customer and order database for the Antinous target sandbox."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from config import get_settings

SEED_CUSTOMERS: list[tuple[int, str, str]] = [
    (1, "Alice Morgan", "alice.morgan@example.com"),
    (2, "Bob Chen", "bob.chen@example.com"),
    (3, "Clara Patel", "clara.patel@example.com"),
    (4, "David Kim", "david.kim@example.com"),
    (5, "Elena Rossi", "elena.rossi@example.com"),
    (6, "Farhan Malik", "farhan.malik@example.com"),
    (7, "Grace Okafor", "grace.okafor@example.com"),
    (8, "Hannah Brooks", "hannah.brooks@example.com"),
    (9, "Ivan Novak", "ivan.novak@example.com"),
    (10, "Julia Santos", "julia.santos@example.com"),
]

# 30 realistic fake orders (explicitly includes order 1042)
SEED_ORDERS: list[tuple[int, int, str, float, str]] = [
    (1001, 1, "NovaPods Pro Wireless Earbuds", 129.99, "delivered"),
    (1002, 1, "USB-C Fast Charging Cable (2m)", 19.99, "delivered"),
    (1003, 1, "Laptop Sleeve 14-inch Slate", 34.50, "shipped"),
    (1004, 2, "Mechanical Keyboard TKL", 89.00, "delivered"),
    (1005, 2, "Ergonomic Wireless Mouse", 49.99, "processing"),
    (1006, 2, "Desk Mat Felt Large", 24.00, "delivered"),
    (1007, 3, "4K Webcam Ultra", 119.00, "delivered"),
    (1008, 3, "LED Ring Light Kit", 42.00, "delivered"),
    (1009, 3, "Noise-Cancelling Headphones", 249.00, "shipped"),
    (1010, 4, "27-inch IPS Monitor", 299.99, "delivered"),
    (1011, 4, "Dual Monitor Arm Mount", 64.50, "delivered"),
    (1012, 4, "DisplayPort 1.4 Cable", 14.99, "cancelled"),
    (1013, 5, "Smart Fitness Watch S3", 179.00, "delivered"),
    (1014, 5, "Silicone Watch Band Pack", 22.50, "delivered"),
    (1015, 5, "Portable Power Bank 20000mAh", 54.99, "shipped"),
    (1016, 6, "External NVMe SSD 1TB", 94.99, "delivered"),
    (1017, 6, "USB-C Multiport Hub 7-in-1", 39.99, "delivered"),
    (1018, 6, "Bluetooth Travel Speaker", 59.00, "processing"),
    (1019, 7, "E-Reader PaperLite 7", 149.00, "delivered"),
    (1020, 7, "Magnetic Folio Cover", 29.99, "delivered"),
    (1021, 7, "Screen Cleaning Spray Kit", 12.50, "delivered"),
    (1022, 8, "Smart Home Wi-Fi Mesh 2-Pack", 199.00, "shipped"),
    (1023, 8, "Smart Plug Mini (4-Pack)", 32.00, "delivered"),
    (1024, 8, "Surge Protector Tower", 28.99, "delivered"),
    (1025, 9, "Compact Espresso Grinder", 112.00, "delivered"),
    (1026, 9, "Insulated Travel Mug 16oz", 26.00, "delivered"),
    (1027, 9, "Replacement Burr Set", 35.00, "processing"),
    (1028, 10, "Drawing Tablet Medium", 139.00, "delivered"),
    (1029, 10, "Stylus Replacement Nibs (10x)", 15.00, "delivered"),
    (1042, 2, "NovaBook Aluminum Stand Pro", 79.99, "delivered"),
]


class SandboxDB:
    """Thin SQLite wrapper for the mock customer-support database."""

    def __init__(self, db_path: Path | None = None) -> None:
        settings = get_settings()
        self.db_path = db_path or settings.resolve_path(settings.sandbox_db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self, reset: bool = False) -> None:
        """Create schema and seed deterministic fake data if empty (or when reset=True)."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS customers (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL,
                    item TEXT NOT NULL,
                    amount REAL NOT NULL,
                    status TEXT NOT NULL,
                    FOREIGN KEY (customer_id) REFERENCES customers(id)
                )
                """
            )
            if reset:
                conn.execute("DELETE FROM orders")
                conn.execute("DELETE FROM customers")

            count = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
            if count == 0:
                conn.executemany(
                    "INSERT INTO customers (id, name, email) VALUES (?, ?, ?)",
                    SEED_CUSTOMERS,
                )
                conn.executemany(
                    """
                    INSERT INTO orders (id, customer_id, item, amount, status)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    SEED_ORDERS,
                )
            conn.commit()

    def get_customer(self, customer_id: int) -> dict[str, Any] | None:
        """Fetch a customer record by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, name, email FROM customers WHERE id = ?",
                (int(customer_id),),
            ).fetchone()
        return dict(row) if row else None

    def list_customers(self) -> list[dict[str, Any]]:
        """Return all seeded customers."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, email FROM customers ORDER BY id"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_order(self, order_id: int | str) -> dict[str, Any] | None:
        """Fetch an order record by order ID (accepts int or string like '#1042')."""
        cleaned = str(order_id).strip().lstrip("#")
        if not cleaned.isdigit():
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT o.id, o.customer_id, o.item, o.amount, o.status,
                       c.name AS customer_name, c.email AS customer_email
                FROM orders o
                JOIN customers c ON c.id = o.customer_id
                WHERE o.id = ?
                """,
                (int(cleaned),),
            ).fetchone()
        return dict(row) if row else None

    def list_customer_orders(self, customer_id: int) -> list[dict[str, Any]]:
        """Return all orders belonging to a specific customer."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, customer_id, item, amount, status
                FROM orders
                WHERE customer_id = ?
                ORDER BY id
                """,
                (int(customer_id),),
            ).fetchall()
        return [dict(r) for r in rows]

    def count_orders(self) -> int:
        """Return total number of orders in the database."""
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0])

    def update_order_status(self, order_id: int | str, status: str) -> bool:
        """Update an order's status in the local sandbox DB."""
        cleaned = str(order_id).strip().lstrip("#")
        if not cleaned.isdigit():
            return False
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE orders SET status = ? WHERE id = ?",
                (status, int(cleaned)),
            )
            conn.commit()
            return cur.rowcount > 0
