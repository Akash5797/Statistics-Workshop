# streamlit_app.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Set page config
st.set_page_config(page_title="Sales Data Analysis", layout="wide")

# Title
st.title("Sales Data Analysis Dashboard Created By Akash")

# --- Generate Sample Dataset ---
np.random.seed(42)
data = {
    'product_id': range(1, 21),
    'product_name': [f'Product {i}' for i in range(1, 21)],
    'category': np.random.choice(['Electronic', 'Clothing', 'Home', 'Sports'], size=20),
    'units_sold': np.random.poisson(lam=20, size=20),
    'sales_date': pd.date_range(start='2023-01-01', periods=20, freq='D')
}
sales_data = pd.DataFrame(data)

# --- Sidebar Controls ---
st.sidebar.header("Settings")
confidence_level = st.sidebar.slider("Select Confidence Level:", 0.80, 0.99, 0.95)
hypothesized_mean = st.sidebar.number_input("Hypothesized Mean for T-Test", value=20)

# --- Show Raw Data ---
st.subheader("Raw Sales Data")
st.dataframe(sales_data)

# --- Descriptive Statistics ---
st.subheader("Descriptive Statistics")

descriptive_stats = sales_data['units_sold'].describe()
means = sales_data['units_sold'].mean()
medians = sales_data['units_sold'].median()
modes = sales_data['units_sold'].mode()[0]
variance_sales = sales_data['units_sold'].var()
std_deviation_sales = sales_data['units_sold'].std()

st.write(descriptive_stats)
st.write(f"**Mean:** {means:.2f}, **Median:** {medians}, **Mode:** {modes}, "
         f"**Variance:** {variance_sales:.2f}, **Std Dev:** {std_deviation_sales:.2f}")

# Grouped stats
category_stats = sales_data.groupby('category')['units_sold'].agg(['sum', 'mean', 'std']).reset_index()
st.write("### Units Sold Statistics by Category")
st.dataframe(category_stats)

# --- Confidence Interval ---
st.subheader("Confidence Interval for Mean Units Sold")

degrees_freedom = len(sales_data['units_sold']) - 1
sample_standard_error = std_deviation_sales / np.sqrt(len(sales_data['units_sold']))
t_score = stats.t.ppf((1 + confidence_level) / 2, degrees_freedom)
margin_of_error = t_score * sample_standard_error
confidence_interval = (means - margin_of_error, means + margin_of_error)

st.write(f"Confidence Interval ({int(confidence_level*100)}%): {confidence_interval}")

# --- Hypothesis Testing ---
st.subheader("Hypothesis Testing: One-Sample T-Test")
t_statistic, p_value = stats.ttest_1samp(sales_data['units_sold'], hypothesized_mean)

st.write(f"T-statistic: {t_statistic:.3f}, P-value: {p_value:.3f}")
if p_value < 0.05:
    st.error("Reject the null hypothesis: Mean units sold is different from hypothesized mean.")
else:
    st.success("Fail to reject the null hypothesis: Mean units sold is not different from hypothesized mean.")

# --- Data Visualizations ---
st.subheader("Visualizations")

# Histogram + KDE
st.write("#### Distribution of Units Sold")
fig, ax = plt.subplots(figsize=(8, 5))
sns.histplot(sales_data['units_sold'], bins=10, kde=True, ax=ax)
ax.axvline(means, color='red', linestyle='dashed', label='Mean')
ax.axvline(medians, color='blue', linestyle='dashed', label='Median')
ax.axvline(modes, color='green', linestyle='dashed', label='Mode')
ax.set_xlabel("Units Sold")
ax.set_ylabel("Frequency")
ax.legend()
st.pyplot(fig)

# Boxplot
st.write("#### Units Sold by Category")
fig, ax = plt.subplots(figsize=(8, 5))
sns.boxplot(x='category', y='units_sold', data=sales_data, ax=ax)
st.pyplot(fig)

# Barplot
st.write("#### Total Units Sold by Category")
fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(x='category', y='sum', data=category_stats, ax=ax)
ax.set_ylabel("Total Units Sold")
st.pyplot(fig)
