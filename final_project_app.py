"""CISB 63 Final Project — Hanna
Streamlit + local Ollama demonstration.

Run: python -m streamlit run final_project_app.py
Requires Ollama running locally and:
ollama pull gemma3:1b
"""

import pandas as pd
import json
import streamlit as st
from ollama import Client


# =====================================
# 1. PAGE CONFIGURATION
# =====================================

MODEL = "gemma3:1b"
client = Client(host="http://localhost:11434", timeout=120)

st.set_page_config(
    page_title="CISB 63 Final Project — Hanna",
    page_icon="🤖"
)

st.title("CISB 63 Final Project — Hanna")
st.caption(
    "Ollama + Gemma 3 + Python + Streamlit — no paid API required"
)


# =====================================
# 2. LOAD DATA
# =====================================

@st.cache_data
def load_data():
    return pd.read_pickle("sales_df.pkl")


sales_df = load_data()

required_columns = [
    "Country", "StockCode", "Description", "Revenue"
]

if not all(col in sales_df.columns for col in required_columns):
    st.error("Missing required columns in sales_df.pkl")
    st.stop()


# =====================================
# 3. PYTHON TOOLS
# =====================================

def top_products(data, n=5):

    n = max(1, min(int(n), 20))

    result = (
        data.groupby(
            ["StockCode", "Description"],
            as_index=False
        )["Revenue"]
        .sum()
        .rename(columns={
            "Revenue": "Total_Sales(£)"
        })
        .nlargest(n, "Total_Sales(£)")
        .reset_index(drop=True)
    )

    return result


def sales_by_country(data, country):

    country = str(country).strip()

    selected = data.loc[
        data["Country"].str.strip().str.casefold()
        == country.casefold()
    ]

    if selected.empty:
        return {
            "found": False,
            "country": country,
            "total_sales": None,
            "rows": 0
        }

    return {
        "found": True,
        "country": country,
        "total_sales": round(
            selected["Revenue"].sum(), 2
        ),
        "rows": len(selected)
    }


# =====================================
# 4. OLLAMA EXPLANATION
# =====================================

def explain_result(result, analysis_name):

    if isinstance(result, pd.DataFrame):
        result_data = result.to_dict(orient="records")
        number_of_products = len(result_data)
    else:
        result_data = result
        number_of_products = 1

    prompt = f"""
You are a retail sales data analyst.

Analyze ONLY the actual data provided below.

Analysis: {analysis_name}

Number of records: {number_of_products}

Actual results:
{json.dumps(result_data, indent=2, ensure_ascii=False)}

IMPORTANT RULES:
1. Explain only the products shown in the data.
2. Do not add, remove, or invent products.
3. The number of products discussed must equal
   the number of records provided.
4. Do not invent sales figures.
5. Total_Sales(£) represents British Pounds,
   NOT US Dollars.
6. Explain the highest revenue product.
7. Provide one short business insight.
8. Use simple English.
"""

    response = client.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.message.content


# =====================================
# 5. INITIALIZE CHAT HISTORY
# =====================================

if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role": "system",
            "content": (
                "You are a concise AI business assistant. "
                "Answer accurately and briefly."
            )
        }
    ]


# =====================================
# 6. SIDEBAR
# =====================================

with st.sidebar:

    st.write("**Local model:**", MODEL)

    st.info(
        "Ollama must be installed and running "
        "on this computer."
    )

    if st.button("Clear conversation"):

        st.session_state.messages = [
            st.session_state.messages[0]
        ]

        st.rerun()


# =====================================
# 7. TWO TABS
# =====================================

chat_tab, sales_tab = st.tabs(
    ["💬 AI Chat", "📊 Business Data Assistant"]
)


# =====================================
# TAB 1 — AI CHAT
# =====================================

with chat_tab:

    st.header("AI Business Chat")

    st.write(
        "Ask general questions and communicate "
        "with your local AI assistant."
    )

    # Display conversation history

    for msg in st.session_state.messages[1:]:

        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # User input

    question = st.chat_input(
        "Ask an AI/business question"
    )

    if question:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            try:

                with st.spinner("Running the local model..."):

                    result = client.chat(
                        model=MODEL,
                        messages=st.session_state.messages,
                        options={
                            "temperature": 0.2,
                            "num_predict": 180
                        }
                    )

                    answer = result.message.content

                st.write(answer)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer
                    }
                )

            except Exception as exc:

                st.error(
                    f"Ollama unavailable: {exc}. "
                    "Check that Ollama is running "
                    "and the model is installed."
                )

                st.session_state.messages.pop()


# =====================================
# TAB 2 — RETAIL SALES AI ASSISTANT
# =====================================

with sales_tab:

    st.title("📊 Retail Sales AI Assistant")

    st.write(
        "Explore retail sales data using Python, Pandas "
        "and a local Ollama AI assistant."
    )

    # -------------------------------------
    # SALES OVERVIEW
    # -------------------------------------

    st.header("1. Sales Overview")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Total Revenue",
            f"£{sales_df['Revenue'].sum():,.2f}"
        )

    with col2:

        st.metric(
            "Total Records",
            f"{len(sales_df):,}"
        )

    # -------------------------------------
    # DATA PREVIEW
    # -------------------------------------

    with st.expander("Preview Sales Data", expanded=True):

        st.dataframe(
            sales_df.head(5),
            use_container_width=True
        )

    # -------------------------------------
    # SELECT ANALYSIS
    # -------------------------------------

    st.header("2. Select Analysis")

    col1, col2 = st.columns(2)

    if "result" not in st.session_state:
        st.session_state.result = None

    if "analysis_name" not in st.session_state:
        st.session_state.analysis_name = None

    if "ai_explanation" not in st.session_state:
        st.session_state.ai_explanation = None

    # TOP PRODUCTS

    with col1:

        st.subheader("🏆 Top Products")

        n = st.slider(
            "Number of products",
            min_value=1,
            max_value=20,
            value=5
        )

        if st.button(
            "Analyze Top Products",
            use_container_width=True
        ):

            result = top_products(sales_df, n)

            st.session_state.result = result
            st.session_state.analysis_name = "Top Products"
            st.session_state.ai_explanation = None

    # SALES BY COUNTRY

    with col2:

        st.subheader("🌍 Sales by Country")

        countries = sorted(
            sales_df["Country"].dropna().unique()
        )

        country = st.selectbox(
            "Select a country",
            countries
        )

        if st.button(
            "Analyze Country Sales",
            use_container_width=True
        ):

            result = sales_by_country(
                sales_df,
                country
            )

            st.session_state.result = result
            st.session_state.analysis_name = "Sales by Country"
            st.session_state.ai_explanation = None

    # =================================
    #  DISPLAY RESULTS
    # =================================

    if st.session_state.result is not None:

        st.divider()

        st.header("3. Analysis Results")

        result = st.session_state.result

        if st.session_state.analysis_name == "Top Products":

            st.subheader("Top Products by Revenue")

            st.dataframe(
                result.style.format({
                    "Total_Sales(£)": "£{:,.2f}"
                }),
                use_container_width=True
            )

            st.bar_chart(
                result.set_index("Description")[
                    "Total_Sales(£)"
                ]
            )

        elif st.session_state.analysis_name == "Sales by Country":

            if result["found"]:

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Total Revenue",
                        f"£{result['total_sales']:,.2f}"
                    )

                with col2:

                    st.metric(
                        "Number of Records",
                        f"{result['rows']:,}"
                    )

                st.write(
                    f"Sales information for **{result['country']}**"
                )

            else:

                st.warning(
                    f"No sales data found for {result['country']}."
                )

        # =================================
        # OLLAMA EXPLANATION
        # =================================

        st.divider()

        st.header("4. AI Business Insights")

        if st.button(
            "🤖 Explain Results with AI",
            use_container_width=True
        ):

            with st.spinner("Ollama is analyzing the results..."):

                try:

                    explanation = explain_result(
                        result,
                        st.session_state.analysis_name
                    )

                    st.session_state.ai_explanation = explanation

                except Exception as e:

                    st.error(f"Ollama Error: {e}")

        if st.session_state.ai_explanation:

            st.markdown(
                st.session_state.ai_explanation
            )


