"""Seeded synthetic dataset generator for Governed Agentic Semantic BI Platform."""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path


def generate_datasets(output_dir: Path | None = None, seed: int = 42) -> tuple[Path, Path]:
    """Generate customers.csv (~18 rows) and orders.csv (~200 rows) with realistic edge cases."""
    rng = random.Random(seed)
    out = output_dir or Path(__file__).resolve().parent
    out.mkdir(parents=True, exist_ok=True)

    cities = ["New York", "San Francisco", "Chicago", "Austin", "Seattle"]
    segments = ["Enterprise", "SMB", "Consumer"]
    first_names = [
        "Alice", "Bob", "Carol", "David", "Elena", "Frank",
        "Grace", "Hector", "Iris", "Jack", "Kira", "Liam",
        "Maya", "Noah", "Olivia", "Paul", "Quinn", "Rosa",
    ]
    last_names = [
        "Chen", "Patel", "Smith", "Garcia", "Kim", "Nguyen",
        "Brown", "Jones", "Miller", "Davis", "Wilson", "Moore",
        "Taylor", "Anderson", "Thomas", "Jackson", "White", "Harris",
    ]

    customers = []
    base_signup = date(2024, 1, 15)
    for cid in range(1, 19):
        signup = base_signup + timedelta(days=rng.randint(0, 450))
        customers.append({
            "customer_id": cid,
            "name": f"{first_names[cid - 1]} {last_names[cid - 1]}",
            "city": cities[(cid - 1) % len(cities)],
            "segment": segments[rng.randint(0, len(segments) - 1)],
            "signup_date": signup.isoformat(),
        })

    customers_path = out / "customers.csv"
    with customers_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["customer_id", "name", "city", "segment", "signup_date"]
        )
        writer.writeheader()
        writer.writerows(customers)

    categories = ["Electronics", "Apparel", "Home", "SaaS", "Books"]
    completed_variants = ["completed", "Completed", "COMPLETED"]
    cancelled_variants = ["cancelled", "Cancelled", "CANCELLED"]
    start_date = date(2025, 7, 1)

    orders = []
    for idx in range(200):
        order_id = 1001 + idx
        # Bias toward repeat buyers (customers 1-10 order more frequently)
        if rng.random() < 0.72:
            customer_id = rng.randint(1, 10)
        else:
            customer_id = rng.randint(11, 18)

        order_dt = start_date + timedelta(days=rng.randint(0, 180))
        category = categories[rng.randint(0, len(categories) - 1)]

        # ~18% cancelled orders, ~82% completed orders with inconsistent casing
        if rng.random() < 0.18:
            status = rng.choice(cancelled_variants)
        else:
            status = rng.choice(completed_variants)

        # ~4% NULL amounts, ~10% NULL discounts
        if rng.random() < 0.04:
            amount = ""
        else:
            base_price = {
                "Electronics": (80, 650),
                "Apparel": (25, 180),
                "Home": (40, 320),
                "SaaS": (50, 500),
                "Books": (12, 65),
            }[category]
            amount = round(rng.uniform(*base_price), 2)

        if rng.random() < 0.10:
            discount = ""
        elif rng.random() < 0.35 and amount != "":
            discount = round(float(amount) * rng.uniform(0.05, 0.20), 2)
        else:
            discount = 0.0

        orders.append({
            "order_id": order_id,
            "customer_id": customer_id,
            "order_date": order_dt.isoformat(),
            "category": category,
            "amount": amount,
            "discount": discount,
            "status": status,
        })

    orders_path = out / "orders.csv"
    with orders_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "order_id",
                "customer_id",
                "order_date",
                "category",
                "amount",
                "discount",
                "status",
            ],
        )
        writer.writeheader()
        writer.writerows(orders)

    return customers_path, orders_path


if __name__ == "__main__":
    c_path, o_path = generate_datasets()
    print(f"Generated {c_path} and {o_path}")
