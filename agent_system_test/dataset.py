from pathlib import Path
from datetime import datetime, timedelta, timezone
import json
import os
import random
import time
import uuid

from dotenv import load_dotenv
from loguru import logger
from neo4j import GraphDatabase
import numpy as np
from tqdm import tqdm
import typer

from agent_system_test.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

"""
adaptado de https://github.com/neo4j-product-examples/graphrag-kyc-agent/blob/main/generate_kyc_dataset.py
"""

app = typer.Typer()

LABELS = (
    "Customer", "Account", "Company", "Address",
    "Device", "IP_Address", "Payment_Method", "Transaction",
)


# ---------------------------- Neo4j helpers ---------------------------- #

def get_session(driver, database):
    return driver.session(database=database)


def create_constraints(sess):
    logger.info(f"Creating uniqueness constraints for {len(LABELS)} labels...")
    for label in LABELS:
        sess.execute_write(
            lambda tx, L=label: tx.run(
                f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{L}) REQUIRE n.id IS UNIQUE"
            )
        )


# ------------------------- stage 1: base entities ---------------------- #

def build_base_entities(n_customers, p_pep, p_watchlist):
    customers = [f"CUST_{i:05d}" for i in range(1, n_customers + 1)]
    n_companies = int(n_customers * 0.2)
    companies = [f"COMP_{i:05d}" for i in range(1, n_companies + 1)]

    customer_rows = [
        {
            "id": cust,
            "pep": random.random() < p_pep,
            "wl":  random.random() < p_watchlist,
            "name": cust,
        }
        for cust in tqdm(customers, desc="Building Customer payloads")
    ]
    company_rows = [
        {
            "id": comp,
            "ind": random.choice(["Finance", "Tech", "Manufacturing", "Retail"]),
            "name": comp,
        }
        for comp in tqdm(companies, desc="Building Company payloads")
    ]
    return customers, companies, customer_rows, company_rows


def push_base_entities(sess, customer_rows, company_rows, batch_size):
    logger.info("Loading Customers & Companies into Neo4j...")
    t0 = time.perf_counter()

    sess.run(
        """
        UNWIND $rows AS row
        CALL (row) {
          MERGE (c:Customer {id: row.id})
          SET c.is_pep       = row.pep,
              c.on_watchlist = row.wl,
              c.name         = row.name
        } IN TRANSACTIONS OF $batch_size ROWS
        """,
        rows=customer_rows, batch_size=batch_size,
    )
    sess.run(
        """
        UNWIND $rows AS row
        CALL (row) {
          MERGE (c:Company {id: row.id})
          SET c.industry = row.ind,
              c.name     = row.name
        } IN TRANSACTIONS OF $batch_size ROWS
        """,
        rows=company_rows, batch_size=batch_size,
    )
    logger.info(f"⌛ Base entities loaded in {time.perf_counter() - t0:.2f}s")


# --------------------------- stage 2: footprint ------------------------ #

def build_footprint(
    customers,
    companies,
    *,
    mean_accounts_per_customer,
    mean_devices_per_customer,
    mean_addresses_per_customer,
    mean_payment_methods_per_customer,
    mean_transactions_per_account,
):
    counters = dict(acct=0, addr=0, dev=0, ip=0, pm=0, txn=0)

    account_rows, employed_rows, address_rows = [], [], []
    device_rows, ip_rows, payment_rows, transaction_rows = [], [], [], []

    for cust in tqdm(customers, desc="Building Accounts"):
        for _ in range(np.random.poisson(mean_accounts_per_customer)):
            counters["acct"] += 1
            aid = f"ACCT_{counters['acct']:05d}"
            account_rows.append({"cust": cust, "acct": aid, "name": aid})

    for cust in tqdm(customers, desc="Building Employment links"):
        if random.random() < 0.8:
            employed_rows.append({"cust": cust, "co": random.choice(companies)})

    for cust in tqdm(customers, desc="Building Addresses"):
        for _ in range(max(1, np.random.poisson(mean_addresses_per_customer))):
            counters["addr"] += 1
            aid = f"ADDR_{counters['addr']:05d}"
            city = random.choice(["London", "Manchester", "Birmingham", "Leeds"])
            address_rows.append({"cust": cust, "addr": aid, "city": city, "name": aid})

    for cust in tqdm(customers, desc="Building Devices & IPs"):
        for _ in range(np.random.poisson(mean_devices_per_customer)):
            counters["dev"] += 1
            did = f"DEV_{counters['dev']:05d}"
            osys = random.choice(["Android", "iOS", "Windows", "MacOS"])
            device_rows.append({"cust": cust, "dev": did, "os": osys, "name": did})

            counters["ip"] += 1
            iid = f"IP_{counters['ip']:05d}"
            ip_rows.append({"dev": did, "ip": iid, "name": iid})

    for cust in tqdm(customers, desc="Building Payment Methods"):
        for _ in range(np.random.poisson(mean_payment_methods_per_customer)):
            counters["pm"] += 1
            pid = f"PM_{counters['pm']:05d}"
            ptype = random.choice(["Credit_Card", "Debit_Card", "EWallet"])
            cnum = (
                "".join(random.choice("0123456789") for _ in range(16))
                if ptype in ("Credit_Card", "Debit_Card")
                else uuid.uuid4().hex[:16]
            )
            payment_rows.append({
                "cust": cust, "pid": pid, "ptype": ptype, "cnum": cnum, "name": pid,
            })

    all_accts = [r["acct"] for r in account_rows]
    for src in tqdm(all_accts, desc="Building Transactions"):
        for _ in range(np.random.poisson(mean_transactions_per_account)):
            counters["txn"] += 1
            tid = f"TXN_{counters['txn']:06d}"
            amt = round(float(np.random.lognormal(mean=3, sigma=1)), 2)
            ts = (datetime(2025, 1, 1) + timedelta(days=random.randint(0, 120))).isoformat()
            dst = random.choice(all_accts)
            transaction_rows.append({
                "src": src, "tid": tid, "amt": amt, "ts": ts, "dst": dst, "name": tid,
            })

    return {
        "accounts":     account_rows,
        "employed":     employed_rows,
        "addresses":    address_rows,
        "devices":      device_rows,
        "ips":          ip_rows,
        "payments":     payment_rows,
        "transactions": transaction_rows,
        "counters":     counters,
    }


def push_footprint(sess, fp, batch_size):
    logger.info("Loading footprint into Neo4j...")
    t0 = time.perf_counter()

    sess.run(
        """
        UNWIND $rows AS row
        CALL (row) {
          MERGE (a:Account {id: row.acct})
          SET a.name = row.name
          WITH a, row
          MATCH (c:Customer {id: row.cust})
          MERGE (c)-[:OWNS]->(a)
        } IN TRANSACTIONS OF $batch_size ROWS
        """,
        rows=fp["accounts"], batch_size=batch_size,
    )
    sess.run(
        """
        UNWIND $rows AS row
        CALL (row) {
          MATCH (c:Customer {id: row.cust})
          MATCH (co:Company  {id: row.co})
          MERGE (c)-[:EMPLOYED_BY]->(co)
        } IN TRANSACTIONS OF $batch_size ROWS
        """,
        rows=fp["employed"], batch_size=batch_size,
    )
    sess.run(
        """
        UNWIND $rows AS row
        CALL (row) {
          MERGE (a:Address {id: row.addr})
          SET a.city = row.city,
              a.name = row.name
          WITH a, row
          MATCH (c:Customer {id: row.cust})
          MERGE (c)-[:LIVES_AT]->(a)
        } IN TRANSACTIONS OF $batch_size ROWS
        """,
        rows=fp["addresses"], batch_size=batch_size,
    )
    sess.run(
        """
        UNWIND $rows AS row
        CALL (row) {
          MERGE (d:Device {id: row.dev})
          SET d.os = row.os,
              d.name = row.name
          WITH d, row
          MATCH (c:Customer {id: row.cust})
          MERGE (c)-[:USES_DEVICE]->(d)
        } IN TRANSACTIONS OF $batch_size ROWS
        """,
        rows=fp["devices"], batch_size=batch_size,
    )
    sess.run(
        """
        UNWIND $rows AS row
        CALL (row) {
          MERGE (i:IP_Address {id: row.ip})
          SET i.name = row.name
          WITH i, row
          MATCH (d:Device {id: row.dev})
          MERGE (d)-[:ASSOCIATED_WITH]->(i)
        } IN TRANSACTIONS OF $batch_size ROWS
        """,
        rows=fp["ips"], batch_size=batch_size,
    )
    sess.run(
        """
        UNWIND $rows AS row
        CALL (row) {
          MERGE (p:Payment_Method {id: row.pid})
          SET p.pm_type     = row.ptype,
              p.card_number = row.cnum,
              p.name        = row.name
          WITH p, row
          MATCH (c:Customer {id: row.cust})
          MERGE (c)-[:HAS_METHOD]->(p)
        } IN TRANSACTIONS OF $batch_size ROWS
        """,
        rows=fp["payments"], batch_size=batch_size,
    )
    sess.run(
        """
        UNWIND $rows AS row
        CALL (row) {
          MERGE (t:Transaction {id: row.tid})
          SET t.amount    = row.amt,
              t.timestamp = row.ts,
              t.name      = row.name
          WITH t, row
          MATCH (a1:Account {id: row.src})
          MATCH (a2:Account {id: row.dst})
          MERGE (a1)-[:FROM]->(t)-[:TO]->(a2)
        } IN TRANSACTIONS OF $batch_size ROWS
        """,
        rows=fp["transactions"], batch_size=batch_size,
    )
    logger.info(f"⌛ Footprint loaded in {time.perf_counter() - t0:.2f}s")


# --------------------------- stage 3: anomalies ------------------------ #

def build_anomalies(customers, companies, counters, p_anomalies):
    n_anomalies = int(p_anomalies * len(customers))
    anoms = random.sample(customers, n_anomalies)
    chunk = n_anomalies // 5

    super_rows, ring_acct_rows, ring_txn_rows = [], [], []
    bridge_rows, isolate_rows = [], []

    # super-hubs: 50 new accounts per customer
    for cust in tqdm(anoms[0:chunk], desc="Building Super-hubs"):
        for _ in range(50):
            counters["acct"] += 1
            aid = f"ACCT_{counters['acct']:05d}"
            super_rows.append({"cust": cust, "acct": aid, "name": aid})

    # circular rings: 3-customer cycles
    for i in range(chunk, 2 * chunk, 3):
        trio = anoms[i:i + 3]
        if len(trio) == 3:
            accts = []
            for c in trio:
                counters["acct"] += 1
                aid = f"ACCT_{counters['acct']:05d}"
                ring_acct_rows.append({"cust": c, "acct": aid})
                accts.append(aid)
            for j in range(3):
                counters["txn"] += 1
                ring_txn_rows.append({
                    "src":    accts[j],
                    "dst":    accts[(j + 1) % 3],
                    "tid":    f"TXN_{counters['txn']:06d}",
                    "amount": 1000,
                    "ts":     datetime(2025, 2, 1).isoformat(),
                })

    # bridges: employed by two companies
    for cust in tqdm(anoms[2 * chunk:3 * chunk], desc="Building Bridges"):
        c1, c2 = random.sample(companies, 2)
        bridge_rows.append({"cust": cust, "co": c1})
        bridge_rows.append({"cust": cust, "co": c2})

    # isolates: 5 device → IP pairs, no link to customers
    for cust in tqdm(anoms[3 * chunk:4 * chunk], desc="Building Isolates"):
        for _ in range(5):
            counters["dev"] += 1
            counters["ip"]  += 1
            isolate_rows.append({
                "dev": f"DEV_{counters['dev']:05d}",
                "ip":  f"IP_{counters['ip']:05d}",
            })

    # dense cluster: shared address + payment method
    shared_addr = f"ADDR_{counters['addr'] + 1:05d}"
    shared_pm   = f"PM_{counters['pm'] + 1:05d}"
    dense_customers = anoms[4 * chunk:]
    dense_addr_rows = [{"cust": c, "addr": shared_addr} for c in dense_customers]
    dense_pm_rows   = [{"cust": c, "pm":   shared_pm}   for c in dense_customers]

    return {
        "customers":   anoms,
        "super":       super_rows,
        "ring_accts":  ring_acct_rows,
        "ring_txns":   ring_txn_rows,
        "bridges":     bridge_rows,
        "isolates":    isolate_rows,
        "shared_addr": shared_addr,
        "shared_pm":   shared_pm,
        "dense_addr":  dense_addr_rows,
        "dense_pm":    dense_pm_rows,
    }


def push_anomalies(sess, a, batch_size):
    logger.info("Loading anomaly: super-hubs...")
    t0 = time.perf_counter()
    sess.run(
        """
        UNWIND $rows AS row
        CALL (row) {
          MERGE (acct:Account {id: row.acct})
          SET acct.name = row.name
          WITH acct, row
          MATCH (c:Customer {id: row.cust})
          MERGE (c)-[:OWNS]->(acct)
        } IN TRANSACTIONS OF $batch_size ROWS
        """,
        rows=a["super"], batch_size=batch_size,
    )
    logger.info(f"⌛ Super-hubs done in {time.perf_counter() - t0:.2f}s")

    # ring accounts (silent — small)
    sess.run(
        """
        UNWIND $rows AS row
        CALL (row) {
          MERGE (acct:Account {id: row.acct})
          WITH acct, row
          MATCH (c:Customer {id: row.cust})
          MERGE (c)-[:OWNS]->(acct)
        } IN TRANSACTIONS OF $batch_size ROWS
        """,
        rows=a["ring_accts"], batch_size=batch_size,
    )

    logger.info("Loading anomaly: circular rings...")
    t0 = time.perf_counter()
    sess.run(
        """
        UNWIND $rows AS row
        CALL (row) {
          MERGE (t:Transaction {id: row.tid})
          SET t.amount = row.amount, t.timestamp = row.ts
          WITH t, row
          MATCH (a1:Account {id: row.src}), (a2:Account {id: row.dst})
          MERGE (a1)-[:FROM]->(t)-[:TO]->(a2)
        } IN TRANSACTIONS OF $batch_size ROWS
        """,
        rows=a["ring_txns"], batch_size=batch_size,
    )
    logger.info(f"⌛ Rings done in {time.perf_counter() - t0:.2f}s")

    logger.info("Loading anomaly: bridges...")
    t0 = time.perf_counter()
    sess.run(
        """
        UNWIND $rows AS row
        CALL (row) {
          MATCH (c:Customer {id: row.cust}), (co:Company {id: row.co})
          MERGE (c)-[:EMPLOYED_BY]->(co)
        } IN TRANSACTIONS OF $batch_size ROWS
        """,
        rows=a["bridges"], batch_size=batch_size,
    )
    logger.info(f"⌛ Bridges done in {time.perf_counter() - t0:.2f}s")

    logger.info("Loading anomaly: isolates...")
    t0 = time.perf_counter()
    sess.run(
        """
        UNWIND $rows AS row
        CALL (row) {
          MERGE (d:Device {id: row.dev})
          SET d.os = 'Unknown'
          MERGE (i:IP_Address {id: row.ip})
          MERGE (d)-[:ASSOCIATED_WITH]->(i)
        } IN TRANSACTIONS OF $batch_size ROWS
        """,
        rows=a["isolates"], batch_size=batch_size,
    )
    logger.info(f"⌛ Isolates done in {time.perf_counter() - t0:.2f}s")

    logger.info("Loading anomaly: dense cluster...")
    t0 = time.perf_counter()
    sess.run(
        "MERGE (addr:Address {id:$addr}) SET addr.city='London', addr.name=$addr",
        addr=a["shared_addr"],
    )
    sess.run(
        "MERGE (pm:Payment_Method {id:$pm}) SET pm.pm_type='Credit_Card', pm.name=$pm",
        pm=a["shared_pm"],
    )
    sess.run(
        """
        UNWIND $rows AS row
        CALL (row) {
          MATCH (c:Customer {id: row.cust}), (addr:Address {id: row.addr})
          MERGE (c)-[:LIVES_AT]->(addr)
        } IN TRANSACTIONS OF $batch_size ROWS
        """,
        rows=a["dense_addr"], batch_size=batch_size,
    )
    sess.run(
        """
        UNWIND $rows AS row
        CALL (row) {
          MATCH (c:Customer {id: row.cust}), (pm:Payment_Method {id: row.pm})
          MERGE (c)-[:HAS_METHOD]->(pm)
          SET c.on_watchlist = true
        } IN TRANSACTIONS OF $batch_size ROWS
        """,
        rows=a["dense_pm"], batch_size=batch_size,
    )
    logger.info(f"⌛ Dense cluster done in {time.perf_counter() - t0:.2f}s")


# -------------------------------- entrypoint --------------------------- #

@app.command()
def main(
    # ---- REPLACE DEFAULT PATHS AS APPROPRIATE ----
    env_file: Path = RAW_DATA_DIR / ".env",
    output_path: Path = PROCESSED_DATA_DIR / "kyc_dataset_summary.json",
    # ----------------------------------------------
    seed: int = 42,
    n_customers: int = 8_000,
    batch_size: int = 50,
    mean_accounts_per_customer: float = 1.5,
    mean_devices_per_customer: float = 2.0,
    mean_addresses_per_customer: float = 1.2,
    mean_payment_methods_per_customer: float = 1.0,
    mean_transactions_per_account: float = 10.0,
    p_pep: float = 0.01,
    p_watchlist: float = 0.02,
    p_anomalies: float = 0.05,
):
    # ---- REPLACE THIS WITH YOUR OWN CODE ----
    load_dotenv(env_file)
    random.seed(seed)
    np.random.seed(seed)

    neo4j_uri      = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user     = os.getenv("NEO4J_USERNAME", "neo4j")
    neo4j_password = os.getenv("NEO4J_PASSWORD", "password")
    neo4j_database = os.getenv("NEO4J_DATABASE", "neo4j")

    logger.info(f"Using URI={neo4j_uri} (database={neo4j_database})")

    driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
    try:
        with get_session(driver, neo4j_database) as sess:
            create_constraints(sess)

        customers, companies, customer_rows, company_rows = build_base_entities(
            n_customers=n_customers, p_pep=p_pep, p_watchlist=p_watchlist,
        )

        with get_session(driver, neo4j_database) as sess:
            push_base_entities(sess, customer_rows, company_rows, batch_size)

        footprint = build_footprint(
            customers, companies,
            mean_accounts_per_customer=mean_accounts_per_customer,
            mean_devices_per_customer=mean_devices_per_customer,
            mean_addresses_per_customer=mean_addresses_per_customer,
            mean_payment_methods_per_customer=mean_payment_methods_per_customer,
            mean_transactions_per_account=mean_transactions_per_account,
        )
        counters = footprint["counters"]

        with get_session(driver, neo4j_database) as sess:
            push_footprint(sess, footprint, batch_size)

        anomalies = build_anomalies(customers, companies, counters, p_anomalies)

        with get_session(driver, neo4j_database) as sess:
            push_anomalies(sess, anomalies, batch_size)
    finally:
        driver.close()

    # write manifest to the processed directory
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "seed":                  seed,
        "n_customers":           len(customers),
        "n_companies":           len(companies),
        "n_accounts":            counters["acct"],
        "n_addresses":           counters["addr"],
        "n_devices":             counters["dev"],
        "n_ips":                 counters["ip"],
        "n_payment_methods":     counters["pm"],
        "n_transactions":        counters["txn"],
        "n_anomaly_customers":   len(anomalies["customers"]),
        "neo4j_uri":             neo4j_uri,
        "neo4j_database":        neo4j_database,
        "generated_at":          datetime.now(timezone.utc).isoformat(),
    }
    output_path.write_text(json.dumps(summary, indent=2))
    logger.success(f"KYC dataset generated. Summary written to {output_path}")


if __name__ == "__main__":
    app()