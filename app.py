import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from groq import Groq

# Page setup
st.set_page_config(
    page_title="Talking Rabbitt",
    page_icon="🐰",
    layout="wide"
)

# Initialize Groq client
client = Groq(api_key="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")

# Header
st.markdown("""
# 🐰 Talking Rabbitt  
### Conversational AI for Business Data
Upload your dataset and ask questions about your business performance.
""")

st.image("https://images.unsplash.com/photo-1551288049-bebda4e38f71", use_container_width=True)

st.divider()

# Upload dataset
uploaded_file = st.file_uploader("📂 Upload your CSV dataset", type=["csv"])

if uploaded_file:

    df = pd.read_csv(uploaded_file, encoding="latin1")

    st.divider()

    # Layout
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📄 Dataset Preview")
        st.dataframe(df.head(), use_container_width=True)

    with col2:
        st.subheader("📊 Dataset Overview")

        st.metric("Rows", df.shape[0])
        st.metric("Columns", df.shape[1])

        numeric_cols = df.select_dtypes(include="number").columns
        st.metric("Numeric Fields", len(numeric_cols))

    st.divider()

    # Automatic Insights
    st.subheader("🔎 Automatic Business Insights")

    if len(numeric_cols) > 0:

        col = numeric_cols[0]

        total = df[col].sum()
        avg = df[col].mean()
        max_val = df[col].max()

        st.write(f"**Total {col}:** {total:,.2f}")
        st.write(f"**Average {col}:** {avg:,.2f}")
        st.write(f"**Highest {col}:** {max_val:,.2f}")

    # Top Performer
    if "Region" in df.columns and len(numeric_cols) > 0:

        top_region = df.groupby("Region")[numeric_cols[0]].sum().idxmax()

        st.success(f"🏆 Top Performing Region: **{top_region}**")

    st.divider()

    # Chat interface
    st.subheader("💬 Talk to Your Data")

    question = st.chat_input("Ask your business data a question")

    if question:

        prompt = f"""
        You are a business analyst.

        Dataset columns:
        {list(df.columns)}

        User question:
        {question}

        Provide a short business insight.
        Do not provide code.
        """

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a helpful business data analyst."},
                {"role": "user", "content": prompt}
            ]
        )

        answer = response.choices[0].message.content

        with st.chat_message("assistant"):
            st.write(answer)

        st.divider()

        # Visualization
        if len(numeric_cols) > 0:

            col = numeric_cols[0]

            st.subheader("📈 Data Visualization")

            fig, ax = plt.subplots(figsize=(8,4))

            df[col].plot(ax=ax)

            ax.set_title(f"{col} Trend")
            ax.set_xlabel("Index")
            ax.set_ylabel(col)

            st.pyplot(fig)