import duckdb
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import torch

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# -----------------------------
# DATA GENERATION
# -----------------------------

np.random.seed(42)

start_date = datetime(2025, 1, 1)
days = 180

regions = ["North", "South", "East", "West"]
products = ["Laptop", "Phone", "Tablet"]
channels = ["Google", "Meta", "Email", "Affiliate"]

sales_data = []
customer_counter = 1

for i in range(days):
    current_date = start_date + timedelta(days=i)

    for region in regions:
        for product in products:

            transactions = np.random.randint(5, 15)

            for _ in range(transactions):

                quantity = np.random.randint(1, 5)

                base_price = {
                    "Laptop": 1000,
                    "Phone": 600,
                    "Tablet": 400
                }[product]

                revenue = quantity * base_price * np.random.uniform(0.9, 1.1)
                cost = revenue * np.random.uniform(0.6, 0.8)

                sales_data.append([
                    f"T{random.randint(100000,999999)}",
                    current_date,
                    region,
                    product,
                    quantity,
                    revenue,
                    cost,
                    customer_counter
                ])

                customer_counter += 1

sales_df = pd.DataFrame(
    sales_data,
    columns=[
        "transaction_id",
        "date",
        "region",
        "product",
        "quantity",
        "revenue",
        "cost",
        "customer_id"
    ]
)

# -----------------------------
# MARKETING DATA
# -----------------------------

marketing_data = []

for i in range(days):
    current_date = start_date + timedelta(days=i)

    for region in regions:
        for channel in channels:

            spend = np.random.randint(2000, 10000)
            leads = int(spend / np.random.uniform(50, 150))

            marketing_data.append([
                current_date,
                region,
                channel,
                spend,
                leads
            ])

marketing_df = pd.DataFrame(
    marketing_data,
    columns=[
        "date",
        "region",
        "channel",
        "spend",
        "leads_generated"
    ]
)

# -----------------------------
# CUSTOMER DATA
# -----------------------------

customers_data = []

for cid in range(1, customer_counter):

    signup_offset = np.random.randint(0, days)
    signup_date = start_date + timedelta(days=signup_offset)

    region = random.choice(regions)
    channel = random.choice(channels)

    ltv = np.random.randint(500, 5000)

    customers_data.append([
        cid,
        signup_date,
        region,
        channel,
        ltv
    ])

customers_df = pd.DataFrame(
    customers_data,
    columns=[
        "customer_id",
        "signup_date",
        "region",
        "acquisition_channel",
        "lifetime_value"
    ]
)

# -----------------------------
# DATABASE
# -----------------------------

con = duckdb.connect()

con.register("sales_df", sales_df)
con.register("marketing_df", marketing_df)
con.register("customers_df", customers_df)

con.execute("CREATE TABLE sales_transactions AS SELECT * FROM sales_df")
con.execute("CREATE TABLE marketing_spend AS SELECT * FROM marketing_df")
con.execute("CREATE TABLE customers AS SELECT * FROM customers_df")

# -----------------------------
# SEMANTIC MODEL
# -----------------------------

SEMANTIC_MODEL = {

    "metrics": {
        "revenue": {
            "table": "sales_transactions",
            "column": "revenue"
        },
        "cost": {
            "table": "sales_transactions",
            "column": "cost"
        },
        "profit": {
            "derived": "revenue - cost"
        },
        "spend": {
            "table": "marketing_spend",
            "column": "spend"
        },
        "cac": {
            "derived": "spend / leads_generated"
        },
        "ltv": {
            "table": "customers",
            "column": "lifetime_value"
        }
    },

    "dimensions": {
        "region": "region",
        "product": "product",
        "channel": "channel",
        "date": "date"
    }

}

# -----------------------------
# INTENT PARSER
# -----------------------------

def parse_intent(user_query):

    query = user_query.lower()

    intent = {
        "metric": "revenue",
        "dimension": "region",
        "time_filter": "none",
        "comparison": False
    }

    for metric in SEMANTIC_MODEL["metrics"]:
        if metric in query:
            intent["metric"] = metric

    for dim in SEMANTIC_MODEL["dimensions"]:
        if dim in query:
            intent["dimension"] = dim

    if "last month" in query:
        intent["time_filter"] = "last month"

    elif "this month" in query:
        intent["time_filter"] = "this month"

    elif "last 30 days" in query:
        intent["time_filter"] = "last 30 days"

    elif "this year" in query:
        intent["time_filter"] = "this year"

    if "compare" in query or "vs" in query:
        intent["comparison"] = True

    return intent

# -----------------------------
# SQL GENERATION
# -----------------------------

def generate_sql(intent):

    metric = intent["metric"]
    dimension = intent["dimension"]

    if metric not in SEMANTIC_MODEL["metrics"]:
        raise ValueError("Unsupported metric")

    if dimension not in SEMANTIC_MODEL["dimensions"]:
        raise ValueError("Unsupported dimension")

    if metric == "profit":

        return f"""
        SELECT {dimension},
               SUM(revenue - cost) AS value
        FROM sales_transactions
        GROUP BY {dimension}
        """

    if metric == "cac":

        return """
        SELECT region,
               SUM(spend) / SUM(leads_generated) AS value
        FROM marketing_spend
        GROUP BY region
        """

    if metric == "ltv":

        return """
        SELECT region,
               AVG(lifetime_value) AS value
        FROM customers
        GROUP BY region
        """

    table = SEMANTIC_MODEL["metrics"][metric]["table"]
    column = SEMANTIC_MODEL["metrics"][metric]["column"]

    return f"""
    SELECT {dimension},
           SUM({column}) AS value
    FROM {table}
    GROUP BY {dimension}
    """

# -----------------------------
# TIME FILTERS
# -----------------------------

def apply_time_filter(sql, time_filter):

    today = datetime(2025, 6, 30)

    if time_filter == "last 30 days":

        start = today - timedelta(days=30)

        condition = f"date >= '{start.date()}'"

    elif time_filter == "this month":

        start = today.replace(day=1)

        condition = f"date >= '{start.date()}'"

    elif time_filter == "last month":

        first_this_month = today.replace(day=1)

        last_month_end = first_this_month - timedelta(days=1)

        last_month_start = last_month_end.replace(day=1)

        condition = f"date BETWEEN '{last_month_start.date()}' AND '{last_month_end.date()}'"

    elif time_filter == "this year":

        start = today.replace(month=1, day=1)

        condition = f"date >= '{start.date()}'"

    else:

        return sql

    sql = sql.replace("GROUP BY", f"WHERE {condition} GROUP BY")

    return sql

# -----------------------------
# ANALYTICS AGENT
# -----------------------------

def analytics_agent(user_query):

    intent = parse_intent(user_query)

    if intent["comparison"]:

        today = datetime(2025, 6, 30)

        this_month_start = today.replace(day=1)
        this_month_end = today

        first_this_month = today.replace(day=1)

        last_month_end = first_this_month - timedelta(days=1)

        last_month_start = last_month_end.replace(day=1)

        base_sql = generate_sql(intent)

        sql_this = base_sql.replace(
            "GROUP BY",
            f"WHERE date BETWEEN '{this_month_start.date()}' AND '{this_month_end.date()}' GROUP BY"
        )

        sql_last = base_sql.replace(
            "GROUP BY",
            f"WHERE date BETWEEN '{last_month_start.date()}' AND '{last_month_end.date()}' GROUP BY"
        )

        df_this = con.execute(sql_this).fetchdf()
        df_last = con.execute(sql_last).fetchdf()

        total_this = df_this["value"].sum()
        total_last = df_last["value"].sum()

        growth_pct = ((total_this - total_last) / total_last) * 100 if total_last else 0

        trend = "Upward 📈" if growth_pct > 0 else "Downward 📉"

        insights = f"""
Profit shows a {round(growth_pct,2)}% month-over-month change.
Trend direction: {trend}
"""

        comparison_df = pd.DataFrame({

            "Period": ["Last Month", "This Month"],

            "Value": [total_last, total_this]

        })

        return {

            "mode": "comparison",

            "data": comparison_df,

            "insights": insights,

            "growth_pct": growth_pct

        }

    sql = generate_sql(intent)

    if intent["time_filter"] != "none":

        sql = apply_time_filter(sql, intent["time_filter"])

    df = con.execute(sql).fetchdf()

    max_dim = df.loc[df["value"].idxmax(), intent["dimension"]]

    avg_value = float(df["value"].mean())

    spread = float(df["value"].max() - df["value"].min())

    insights = f"""
{max_dim} leads in {intent['metric']} performance.
Spread across regions: {round(spread,2)}
Average value: {round(avg_value,2)}
"""

    return {

        "mode": "single",

        "data": df,

        "insights": insights,

        "sql": sql

    }

# -----------------------------
# OPTIONAL LLM FOR TEXT
# -----------------------------

model_name = "google/flan-t5-large"

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)

def llm_generate(prompt):

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(device)

    outputs = model.generate(

        **inputs,

        max_new_tokens=200,

        temperature=0.7,

        do_sample=True,

        top_p=0.9

    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)