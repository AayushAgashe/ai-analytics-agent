import streamlit as st
import plotly.express as px
from analytics_engine import analytics_agent

st.set_page_config(page_title="AI Analytics Agent", layout="wide")

st.title("AI Self-Service Analytics Agent")

st.markdown("""
Ask questions about the business data using natural language.

Examples:
- Show revenue by region
- Show profit by product
- Compare profit by region
- Show revenue by region last month
""")

query = st.text_input("Enter your analytics question")

if st.button("Run Analysis"):

    if query.strip() == "":
        st.warning("Please enter a question.")
    else:

        result = analytics_agent(query)

        st.subheader("Insights")

        st.write(result["insights"])

        df = result["data"]

        if result["mode"] == "comparison":

            fig = px.bar(
                df,
                x="Period",
                y="Value",
                title="Month-over-Month Comparison"
            )

        else:

            x_col = df.columns[0]

            fig = px.bar(
                df,
                x=x_col,
                y="value",
                title="Analytics Result"
            )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Data")

        st.dataframe(df)

        if "sql" in result:
            with st.expander("Generated SQL"):
                st.code(result["sql"], language="sql")