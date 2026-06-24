
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import kagglehub
import os
from sklearn.feature_extraction.text import CountVectorizer

st.set_page_config(page_title="EDA", page_icon="📊", layout="wide")
st.title("📊 Exploratory Data Analysis")
st.markdown("---")

# ── Load dataset ───────────────────────────────────────────
@st.cache_data
def load_data():
    path = kagglehub.dataset_download("andrewmvd/cyberbullying-classification")
    csv_file = os.path.join(path, 'cyberbullying_tweets.csv')
    return pd.read_csv(csv_file)

df = load_data()

# ── Sidebar filter ─────────────────────────────────────────
st.sidebar.header("⚙️ Filter")
all_categories = df['cyberbullying_type'].unique().tolist()
selected_categories = st.sidebar.multiselect(
    "Pilih kategori:",
    options=all_categories,
    default=all_categories
)

df_filtered = df[df['cyberbullying_type'].isin(selected_categories)]
st.sidebar.markdown(f"**Total tweet:** {len(df_filtered):,}")

# ══════════════════════════════════════════════════════════
# SECTION 1 — Distribusi Label
# ══════════════════════════════════════════════════════════

st.subheader("1️⃣ Distribusi Label Cyberbullying")

col1, col2 = st.columns(2)
label_counts = df_filtered['cyberbullying_type'].value_counts().reset_index()
label_counts.columns = ['Kategori', 'Jumlah']
label_counts['Persentase (%)'] = (label_counts['Jumlah'] / label_counts['Jumlah'].sum() * 100).round(2)

colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6', '#1ABC9C']

with col1:
    chart_type = st.radio("Tipe chart:", ["Bar Chart", "Pie Chart"], horizontal=True)

    if chart_type == "Bar Chart":
        fig = px.bar(
            label_counts,
            x='Kategori', y='Jumlah',
            text='Jumlah',
            color='Kategori',
            color_discrete_sequence=colors,
            title="Jumlah Tweet per Kategori",
        )
        fig.update_traces(textposition='outside')
        fig.update_layout(
            showlegend=False,
            xaxis_title="Kategori",
            yaxis_title="Jumlah Tweet",
            plot_bgcolor='white',
            height=420,
        )
    else:
        fig = px.pie(
            label_counts,
            names='Kategori',
            values='Jumlah',
            color_discrete_sequence=colors,
            title="Proporsi Kategori (%)",
        )
        fig.update_traces(textinfo='percent+label')
        fig.update_layout(height=420)

    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("#### 📋 Ringkasan")
    st.dataframe(label_counts, use_container_width=True)

    st.markdown("#### 📌 Info Dataset")
    m1, m2 = st.columns(2)
    m1.metric("Total Tweet", f"{len(df_filtered):,}")
    m2.metric("Jumlah Kategori", len(label_counts))

st.markdown("---")

# ══════════════════════════════════════════════════════════
# SECTION 2 — WordCloud per Kategori
# ══════════════════════════════════════════════════════════

st.subheader("2️⃣ WordCloud per Kategori")

selected_cat_wc = st.selectbox(
    "Pilih kategori untuk WordCloud:",
    options=selected_categories
)

subset_text = ' '.join(
    df_filtered[df_filtered['cyberbullying_type'] == selected_cat_wc]['tweet_text'].astype(str)
)

if subset_text.strip():
    wc = WordCloud(
        width=800, height=400,
        background_color='white',
        max_words=100,
        colormap='Set2'
    ).generate(subset_text)

    fig_wc, ax_wc = plt.subplots(figsize=(10, 4))
    ax_wc.imshow(wc, interpolation='bilinear')
    ax_wc.axis('off')
    ax_wc.set_title(f'WordCloud: {selected_cat_wc}', fontsize=14, fontweight='bold')
    st.pyplot(fig_wc)
    plt.close()
else:
    st.warning("Tidak ada teks untuk kategori ini.")

st.markdown("---")

# ══════════════════════════════════════════════════════════
# SECTION 3 — Top Kata per Kategori
# ══════════════════════════════════════════════════════════

st.subheader("3️⃣ Top Kata per Kategori")

col_left, col_right = st.columns([1, 2])

with col_left:
    selected_cat_top = st.selectbox(
        "Pilih kategori:",
        options=selected_categories,
        key="top_kata"
    )
    top_n = st.slider("Jumlah kata:", min_value=5, max_value=30, value=15)

with col_right:
    texts = df_filtered[
        df_filtered['cyberbullying_type'] == selected_cat_top
    ]['tweet_text'].astype(str)
    cv = CountVectorizer(stop_words='english', max_features=top_n)

    try:
        cv_matrix = cv.fit_transform(texts)
        word_freq = pd.DataFrame({
            'Kata': cv.get_feature_names_out(),
            'Frekuensi': cv_matrix.toarray().sum(axis=0)
        }).sort_values('Frekuensi', ascending=True)

        fig_top = px.bar(
            word_freq,
            x='Frekuensi', y='Kata',
            orientation='h',
            text='Frekuensi',
            color='Frekuensi',
            color_continuous_scale='Teal',
            title=f'Top {top_n} Kata — {selected_cat_top}',
        )
        fig_top.update_traces(textposition='outside')
        fig_top.update_layout(
            plot_bgcolor='white',
            coloraxis_showscale=False,
            height=max(350, top_n * 28),
            yaxis_title="",
            xaxis_title="Frekuensi",
        )
        st.plotly_chart(fig_top, use_container_width=True)

    except Exception as e:
        st.warning(f"Tidak dapat menampilkan top kata: {e}")
