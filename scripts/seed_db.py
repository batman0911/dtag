"""Generate dummy sales data and import it into Postgres.

Usage:
    uv run python scripts/seed_db.py [--customers 200] [--orders 3000] [--seed 42] [--schema data_agent]

Connection comes from DATABASE_URL (default below). Everything lives in its own Postgres schema
(created if it does not exist), so it is safe on a shared database: only tables inside that schema
are dropped and recreated (see data/schema.sql); other schemas such as public are never touched.
"""

import argparse
import os
import random
import re
from datetime import date, timedelta
from pathlib import Path

import psycopg
from psycopg import sql

DEFAULT_URL = "postgresql://root:daiCaLinh@localhost:5432/sales"
DEFAULT_SCHEMA = "data_agent"
FORBIDDEN_SCHEMAS = {"public", "information_schema"}
SCHEMA_FILE = Path(__file__).resolve().parent.parent / "data" / "schema.sql"

FIRST = ["Alex", "Sam", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Jamie", "Avery", "Quinn",
         "Linh", "Minh", "Anh", "Hana", "Yuki", "Lena", "Omar", "Priya", "Mateo", "Sofia"]
LAST = ["Nguyen", "Smith", "Garcia", "Tanaka", "Kim", "Muller", "Rossi", "Patel", "Silva", "Brown",
        "Tran", "Lee", "Khan", "Jones", "Costa", "Novak", "Sato", "Park", "Ivanov", "Lopez"]
COUNTRY_REGION = {"USA": "Americas", "Brazil": "Americas", "Germany": "EMEA", "UK": "EMEA", "France": "EMEA",
                  "Vietnam": "APAC", "Japan": "APAC", "India": "APAC"}
COUNTRIES = ["USA", "Vietnam", "Germany", "Japan", "Brazil", "India", "UK", "France"]
COUNTRY_WEIGHTS = [30, 15, 12, 10, 8, 10, 8, 7]

# (user_id, name, role, region)
USERS = [
    (1, "Alice Admin", "admin", None),
    (2, "Rep Americas 1", "rep", "Americas"),
    (3, "Rep Americas 2", "rep", "Americas"),
    (4, "Rep EMEA 1", "rep", "EMEA"),
    (5, "Rep APAC 1", "rep", "APAC"),
    (6, "Rep APAC 2", "rep", "APAC"),
]
SEGMENTS = ["consumer", "corporate", "small_business"]
SEGMENT_WEIGHTS = [60, 15, 25]

# category -> [(product name, price, cost)]
CATALOG = {
    "Electronics": [("Wireless Mouse", 25, 12), ("Mechanical Keyboard", 90, 50), ("USB-C Hub", 45, 22),
                    ("Noise-Cancelling Headphones", 220, 130), ("27in Monitor", 310, 200)],
    "Home": [("Desk Lamp", 35, 15), ("Ergonomic Chair", 260, 150), ("Standing Desk", 480, 300),
             ("Coffee Maker", 80, 40)],
    "Office": [("Notebook Pack", 12, 5), ("Gel Pen Set", 9, 3), ("Whiteboard", 55, 28), ("Desk Organizer", 22, 9)],
    "Fitness": [("Yoga Mat", 28, 11), ("Dumbbell Set", 120, 70), ("Water Bottle", 18, 6), ("Resistance Bands", 20, 7)],
}
STATUSES = ["completed", "shipped", "cancelled", "returned"]
STATUS_WEIGHTS = [78, 10, 7, 5]
CHANNELS = ["web", "mobile", "store"]
CHANNEL_WEIGHTS = [50, 30, 20]


def gen_customers(rng: random.Random, n: int, today: date):
    rows = []
    for i in range(1, n + 1):
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        email = f"user{i}@example.com"
        created = today - timedelta(days=rng.randint(30, 900))
        country = rng.choices(COUNTRIES, COUNTRY_WEIGHTS)[0]
        region = COUNTRY_REGION[country]
        rep = rng.choice([u[0] for u in USERS if u[2] == "rep" and u[3] == region])
        rows.append((i, name, email, country, region,
                     rng.choices(SEGMENTS, SEGMENT_WEIGHTS)[0], created, rep))
    return rows


def gen_products():
    rows, pid = [], 1
    for category, items in CATALOG.items():
        for name, price, cost in items:
            rows.append((pid, name, category, price, cost))
            pid += 1
    return rows


def gen_orders(rng: random.Random, n: int, customers, products, today: date):
    orders, items = [], []
    item_id = 1
    start = today - timedelta(days=730)
    for order_id in range(1, n + 1):
        cust = rng.choice(customers)
        # orders only after the customer signed up; skewed toward recent dates (growth)
        lo = max(start, cust[6])
        span = (today - lo).days
        if span <= 0:
            continue
        order_date = lo + timedelta(days=int(span * (rng.random() ** 0.7)))
        orders.append((order_id, cust[0], order_date, rng.choices(STATUSES, STATUS_WEIGHTS)[0],
                       rng.choices(CHANNELS, CHANNEL_WEIGHTS)[0]))
        for prod in rng.sample(products, rng.randint(1, 4)):
            price = round(prod[3] * rng.uniform(0.95, 1.05), 2)
            discount = rng.choice([0, 0, 0, 0.05, 0.10, 0.20])
            items.append((item_id, order_id, prod[0], rng.randint(1, 5), price, discount))
            item_id += 1
    return orders, items


def copy_rows(cur, table, columns, rows):
    with cur.copy(f"COPY {table} ({', '.join(columns)}) FROM STDIN") as cp:
        for row in rows:
            cp.write_row(row)
    # keep SERIAL sequences in sync with explicit ids
    pk = columns[0]
    cur.execute(f"SELECT setval(pg_get_serial_sequence('{table}', '{pk}'), (SELECT MAX({pk}) FROM {table}))")


def check_schema_name(name: str) -> str:
    if not re.fullmatch(r"[a-z_][a-z0-9_]{0,40}", name) or name in FORBIDDEN_SCHEMAS or name.startswith("pg_"):
        raise SystemExit(f"Refusing schema name {name!r}: use a dedicated lowercase name (not public/pg_*).")
    return name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--customers", type=int, default=200)
    ap.add_argument("--orders", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--schema", default=os.environ.get("DB_SCHEMA", DEFAULT_SCHEMA),
                    help="Postgres schema to create/use (default: $DB_SCHEMA or data_agent)")
    args = ap.parse_args()

    schema = check_schema_name(args.schema)
    rng = random.Random(args.seed)
    today = date.today()
    customers = gen_customers(rng, args.customers, today)
    products = gen_products()
    orders, items = gen_orders(rng, args.orders, customers, products, today)

    url = os.environ.get("DATABASE_URL", DEFAULT_URL)
    with psycopg.connect(url) as conn, conn.cursor() as cur:
        cur.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
        # search_path = only our schema, so the unqualified DDL in schema.sql can't touch anything else
        cur.execute(sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema)))
        cur.execute(SCHEMA_FILE.read_text())
        copy_rows(cur, "users", ["user_id", "name", "role", "region"], USERS)
        copy_rows(cur, "customers",
                  ["customer_id", "name", "email", "country", "region", "segment", "created_at", "sales_rep_id"],
                  customers)
        copy_rows(cur, "products", ["product_id", "name", "category", "unit_price", "unit_cost"], products)
        copy_rows(cur, "orders", ["order_id", "customer_id", "order_date", "status", "channel"], orders)
        copy_rows(cur, "order_items",
                  ["order_item_id", "order_id", "product_id", "quantity", "unit_price", "discount"], items)
    print(f"Seeded {len(USERS)} users, {len(customers)} customers, {len(products)} products, "
          f"{len(orders)} orders, {len(items)} order items -> {url.rsplit('@', 1)[-1]} (schema {schema})")


if __name__ == "__main__":
    main()
