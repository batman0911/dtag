-- Sales schema for the data-agent demo, including access-control data.
-- Re-runnable: drops and recreates these tables in the *current schema* only.
-- seed_db.py creates the schema if needed and sets search_path to it before running this file,
-- so nothing outside that schema (e.g. other members' tables in public) is touched.

DROP TABLE IF EXISTS order_items CASCADE;
DROP TABLE IF EXISTS orders CASCADE;
DROP TABLE IF EXISTS products CASCADE;
DROP TABLE IF EXISTS customers CASCADE;
DROP TABLE IF EXISTS users CASCADE;

CREATE TABLE users (
    user_id  SERIAL PRIMARY KEY,
    name     TEXT NOT NULL,
    role     TEXT NOT NULL CHECK (role IN ('admin', 'rep')),
    region   TEXT          -- NULL for admin
);

CREATE TABLE customers (
    customer_id   SERIAL PRIMARY KEY,
    name          TEXT NOT NULL,
    email         TEXT NOT NULL UNIQUE,
    country       TEXT NOT NULL,
    region        TEXT NOT NULL,
    segment       TEXT NOT NULL CHECK (segment IN ('consumer', 'corporate', 'small_business')),
    created_at    DATE NOT NULL,
    sales_rep_id  INTEGER NOT NULL REFERENCES users (user_id)
);

CREATE TABLE products (
    product_id  SERIAL PRIMARY KEY,
    name        TEXT           NOT NULL,
    category    TEXT           NOT NULL,
    unit_price  NUMERIC(10, 2) NOT NULL CHECK (unit_price >= 0),
    unit_cost   NUMERIC(10, 2) NOT NULL CHECK (unit_cost >= 0)
);

CREATE TABLE orders (
    order_id     SERIAL PRIMARY KEY,
    customer_id  INTEGER NOT NULL REFERENCES customers (customer_id),
    order_date   DATE    NOT NULL,
    status       TEXT    NOT NULL CHECK (status IN ('completed', 'shipped', 'cancelled', 'returned')),
    channel      TEXT    NOT NULL CHECK (channel IN ('web', 'mobile', 'store'))
);

CREATE TABLE order_items (
    order_item_id SERIAL PRIMARY KEY,
    order_id      INTEGER        NOT NULL REFERENCES orders (order_id),
    product_id    INTEGER        NOT NULL REFERENCES products (product_id),
    quantity      INTEGER        NOT NULL CHECK (quantity > 0),
    unit_price    NUMERIC(10, 2) NOT NULL CHECK (unit_price >= 0),
    discount      NUMERIC(4, 2)  NOT NULL DEFAULT 0 CHECK (discount >= 0 AND discount < 1)
);

CREATE INDEX idx_customers_rep   ON customers (sales_rep_id);
CREATE INDEX idx_orders_customer ON orders (customer_id);
CREATE INDEX idx_orders_date     ON orders (order_date);
CREATE INDEX idx_items_order     ON order_items (order_id);
CREATE INDEX idx_items_product   ON order_items (product_id);

COMMENT ON TABLE  users IS 'Application users: admins and sales reps.';
COMMENT ON COLUMN users.role IS 'admin sees all data; rep sees only own customers.';
COMMENT ON TABLE  customers IS 'People or companies who buy products. Each is owned by one sales rep.';
COMMENT ON COLUMN customers.segment IS 'consumer, corporate or small_business.';
COMMENT ON COLUMN customers.region IS 'Americas, EMEA or APAC (derived from country).';
COMMENT ON COLUMN customers.sales_rep_id IS 'The rep who owns this customer account.';
COMMENT ON TABLE  products IS 'Catalog of products for sale.';
COMMENT ON COLUMN products.unit_price IS 'Current list price.';
COMMENT ON COLUMN products.unit_cost IS 'Cost of goods per unit; margin = unit_price - unit_cost.';
COMMENT ON TABLE  orders IS 'One row per customer order.';
COMMENT ON COLUMN orders.status IS 'completed, shipped, cancelled or returned.';
COMMENT ON COLUMN orders.channel IS 'Sales channel: web, mobile or store.';
COMMENT ON TABLE  order_items IS 'Line items of an order.';
COMMENT ON COLUMN order_items.unit_price IS 'Price actually charged per unit at order time.';
COMMENT ON COLUMN order_items.discount IS 'Fractional discount, e.g. 0.10 = 10% off.';

-- ---------------------------------------------------------------------------
-- Read-only application role + row-level security (defense in depth).
-- The app sets, per transaction:  app.user_id  and  app.role
-- Table owner (seed/admin scripts) bypasses RLS; the app role does not.
-- Role names are cluster-wide on a shared server, so use a project-specific name.
-- ---------------------------------------------------------------------------
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'data_agent_app') THEN
        CREATE ROLE data_agent_app LOGIN PASSWORD 'data_agent_app';
    END IF;
    EXECUTE format('GRANT USAGE ON SCHEMA %I TO data_agent_app', current_schema());
END $$;

GRANT SELECT ON users, customers, products, orders, order_items TO data_agent_app;

ALTER TABLE users       ENABLE ROW LEVEL SECURITY;
ALTER TABLE customers   ENABLE ROW LEVEL SECURITY;
ALTER TABLE orders      ENABLE ROW LEVEL SECURITY;
ALTER TABLE order_items ENABLE ROW LEVEL SECURITY;

CREATE POLICY users_admin_only ON users FOR SELECT TO data_agent_app
    USING (current_setting('app.role', true) = 'admin');

CREATE POLICY customers_scope ON customers FOR SELECT TO data_agent_app
    USING (current_setting('app.role', true) = 'admin'
           OR sales_rep_id = NULLIF(current_setting('app.user_id', true), '')::int);

CREATE POLICY orders_scope ON orders FOR SELECT TO data_agent_app
    USING (current_setting('app.role', true) = 'admin'
           OR customer_id IN (SELECT customer_id FROM customers
                              WHERE sales_rep_id = NULLIF(current_setting('app.user_id', true), '')::int));

CREATE POLICY order_items_scope ON order_items FOR SELECT TO data_agent_app
    USING (current_setting('app.role', true) = 'admin'
           OR order_id IN (SELECT o.order_id FROM orders o
                           JOIN customers c ON c.customer_id = o.customer_id
                           WHERE c.sales_rep_id = NULLIF(current_setting('app.user_id', true), '')::int));
