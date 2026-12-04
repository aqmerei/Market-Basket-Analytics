import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

st.set_page_config(
    page_title="Market Basket Analytics",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# DESIGN
# ==========================================

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stMetric"] {
    background: #F4F8F6;
    border: 1px solid #DCE8E1;
    border-radius: 15px;
    padding: 18px;
}

[data-testid="stMetricValue"] {
    color: #047857;
}

[data-testid="stSidebar"] {
    background: #EFF6F2;
}

h1, h2, h3 {
    color: #163D32;
}

.hero {
    background: linear-gradient(
        120deg, #064E3B, #059669
    );
    color: white;
    padding: 32px;
    border-radius: 20px;
    margin-bottom: 24px;
}

.hero h1 {
    color: white;
    margin: 0;
    font-size: 34px;
}

.hero p {
    color: #D1FAE5;
    margin-top: 10px;
}

.info-card {
    background: #F0FDF4;
    border-left: 4px solid #059669;
    border-radius: 10px;
    padding: 18px;
    margin: 12px 0;
}
</style>
""", unsafe_allow_html=True)

GREEN = "#059669"
COLORS = ["#059669", "#F59E0B", "#6366F1"]

# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_data():
    return pd.read_parquet(
        DATA_DIR / "online_retail_clean.parquet"
    )

@st.cache_data
def load_transactions():
    return pd.read_parquet(
        DATA_DIR / "transactions.parquet"
    )

@st.cache_data
def load_csv(filename):
    return pd.read_csv(RESULTS_DIR / filename)

df = load_data()
transactions = load_transactions()

cleaning = load_csv("cleaning_report.csv")
frequency = load_csv("product_frequency.csv")
benchmark = load_csv("benchmark_summary.csv")
validation = load_csv("validation_report.csv")

products = pd.read_csv(
    RESULTS_DIR / "product_dictionary.csv",
    dtype={"StockCode": str}
)

product_map = dict(zip(
    products["StockCode"],
    products["Description"]
))

ALGORITHMS = {
    "Apriori": "apriori",
    "FP-Growth": "fp_growth",
    "Spark FP-Growth": "spark"
}

@st.cache_data
def load_rules(algorithm):
    prefix = ALGORITHMS[algorithm]
    return pd.read_csv(
        RESULTS_DIR / f"{prefix}_rules.csv"
    )

def format_number(value):
    return f"{value:,.0f}".replace(",", " ")

def parse_items(value):
    return set(map(str, json.loads(value)))

def show_chart(fig):
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=15, r=15, t=45, b=15),
        font=dict(size=13),
        legend_title_text=""
    )
    st.plotly_chart(fig, use_container_width=True)

sales = df["Quantity"] * df["UnitPrice"]

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🛒 Market Basket")
st.sidebar.caption("BIG DATA ANALYTICS")

page = st.sidebar.radio(
    "Навигация",
    [
        "Главная",
        "Качество данных",
        "Анализ корзин",
        "Ассоциативные правила",
        "Рекомендации товаров",
        "Сравнение алгоритмов",
        "Spark Monitoring"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Источник данных")
st.sidebar.write("UCI Online Retail")
st.sidebar.caption(
    "Реальные транзакции интернет-магазина"
)

st.sidebar.metric(
    "Исходные записи",
    "541 909"
)

st.sidebar.metric(
    "Покупательские корзины",
    format_number(len(transactions))
)

st.sidebar.divider()
st.sidebar.caption(
    "Управление большими данными"
)
st.sidebar.caption(
    "Apriori · FP-Growth · Apache Spark"
)

# ==========================================
# PAGE 1: OVERVIEW
# ==========================================

if page == "Главная":

    st.markdown("""
    <div class="hero">
        <h1>Market Basket Analytics</h1>
        <p>
        Интеллектуальный анализ покупательских
        корзин и ассоциативных закономерностей
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Очищенные записи",
        format_number(len(df))
    )

    c2.metric(
        "Транзакции",
        format_number(df["InvoiceNo"].nunique())
    )

    c3.metric(
        "Уникальные товары",
        format_number(df["StockCode"].nunique())
    )

    c4.metric(
        "Продажи без возвратов",
        f"£{sales.sum()/1_000_000:.2f} млн"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Страны",
        df["Country"].nunique()
    )

    c2.metric(
        "Известные клиенты",
        format_number(df["CustomerID"].nunique())
    )

    c3.metric(
        "Частые наборы",
        395
    )

    c4.metric(
        "Ассоциативные правила",
        169
    )

    st.subheader("Динамика продаж")

    monthly = (
        df.assign(
            Revenue=sales,
            Month=pd.to_datetime(
                df["InvoiceDate"]
            ).dt.to_period("M").astype(str)
        )
        .groupby("Month", as_index=False)
        ["Revenue"].sum()
    )

    fig = px.area(
        monthly,
        x="Month",
        y="Revenue",
        markers=True,
        color_discrete_sequence=[GREEN],
        labels={
            "Month": "Месяц",
            "Revenue": "Продажи, GBP"
        }
    )

    show_chart(fig)

    st.caption(
        "Декабрь 2011 года представлен "
        "неполным периодом — до 9 декабря."
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Продажи по странам")

        country_sales = (
            df.assign(Revenue=sales)
            .groupby("Country", as_index=False)
            ["Revenue"].sum()
            .nlargest(10, "Revenue")
        )

        fig = px.bar(
            country_sales.sort_values("Revenue"),
            x="Revenue",
            y="Country",
            orientation="h",
            color_discrete_sequence=[GREEN],
            labels={
                "Revenue": "Продажи, GBP",
                "Country": "Страна"
            }
        )

        show_chart(fig)

    with right:

        st.subheader("Популярные товары")

        top = frequency.nlargest(
            10, "transaction_count"
        )

        fig = px.bar(
            top.sort_values("transaction_count"),
            x="transaction_count",
            y="Description",
            orientation="h",
            color_discrete_sequence=["#F59E0B"],
            labels={
                "transaction_count": "Корзины",
                "Description": "Товар"
            }
        )

        show_chart(fig)

    st.info(
        "Цель системы — обнаружение товаров, "
        "которые покупатели часто приобретают "
        "вместе, для поддержки бизнес-решений."
    )

# ==========================================
# PAGE 2: DATA QUALITY
# ==========================================

elif page == "Качество данных":

    st.title("Качество данных и ETL")

    initial = int(cleaning.iloc[0]["before"])
    final = len(df)
    removed = initial - final

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Исходные записи", format_number(initial))
    c2.metric("Очищенные записи", format_number(final))
    c3.metric("Удалено", format_number(removed))
    c4.metric("Сохранено", f"{final/initial:.2%}")

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            names=["Сохранено", "Удалено"],
            values=[final, removed],
            hole=0.65,
            title="Результат очистки",
            color_discrete_sequence=[
                GREEN, "#F59E0B"
            ]
        )

        show_chart(fig)

    with right:

        fig = px.bar(
            cleaning,
            x="removed",
            y="operation",
            orientation="h",
            title="Удалённые записи по этапам",
            color_discrete_sequence=[GREEN]
        )

        show_chart(fig)

    st.subheader("Отчёт ETL")

    st.dataframe(
        cleaning,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Пропущенные значения")

    missing = df.isna().sum().reset_index()
    missing.columns = ["Столбец", "Пропуски"]

    st.dataframe(
        missing,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Записи без CustomerID сохранены, "
        "поскольку для анализа корзин достаточно "
        "идентификатора транзакции InvoiceNo."
    )

    st.subheader("Предпросмотр очищенных данных")

    st.dataframe(
        df.head(100),
        use_container_width=True
    )

# ==========================================
# PAGE 3: BASKET ANALYSIS
# ==========================================

elif page == "Анализ корзин":

    st.title("Анализ покупательских корзин")

    sizes = transactions["items"].apply(len)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Всего корзин", format_number(len(sizes)))
    c2.metric("Средний размер", f"{sizes.mean():.2f}")
    c3.metric("Медианный размер", f"{sizes.median():.0f}")
    c4.metric("Максимальный размер", int(sizes.max()))

    st.subheader("Распределение размеров корзин")

    limit = st.slider(
        "Максимальный размер на графике",
        20, 300, 100
    )

    fig = px.histogram(
        sizes[sizes <= limit],
        nbins=40,
        color_discrete_sequence=[GREEN],
        labels={"value": "Товаров в корзине"}
    )

    fig.update_layout(
        yaxis_title="Количество корзин",
        showlegend=False
    )

    show_chart(fig)

    st.caption(
        f"На графике отображено "
        f"{(sizes <= limit).sum()} "
        f"из {len(sizes)} корзин."
    )

    st.subheader("Частота покупки товаров")

    top_n = st.slider(
        "Количество товаров",
        5, 30, 15
    )

    top = frequency.nlargest(
        top_n, "transaction_count"
    )

    fig = px.bar(
        top.sort_values("transaction_count"),
        x="transaction_count",
        y="Description",
        orientation="h",
        color="support",
        color_continuous_scale="Greens",
        height=top_n * 28 + 100
    )

    show_chart(fig)

    st.subheader("Просмотр отдельной корзины")

    invoice = st.selectbox(
        "Номер транзакции",
        transactions["InvoiceNo"].tolist()
    )

    selected = transactions.loc[
        transactions["InvoiceNo"] == invoice,
        "items"
    ].iloc[0]

    basket_view = pd.DataFrame({
        "Код товара": selected,
        "Название": [
            product_map.get(str(x), str(x))
            for x in selected
        ]
    })

    st.dataframe(
        basket_view,
        hide_index=True,
        use_container_width=True
    )

# ==========================================
# PAGE 4: ASSOCIATION RULES
# ==========================================

elif page == "Ассоциативные правила":

    st.title("Ассоциативные правила")

    algorithm = st.selectbox(
        "Алгоритм",
        list(ALGORITHMS.keys())
    )

    rules = load_rules(algorithm)

    st.caption(
        "Правила рассчитаны при Support ≥ 2%, "
        "Confidence ≥ 30% и длине набора до 3 товаров."
    )

    c1, c2, c3 = st.columns(3)

    min_support = c1.slider(
        "Минимальный Support (%)",
        2.0, 10.0, 2.0, 0.1
    )

    min_confidence = c2.slider(
        "Минимальный Confidence (%)",
        30, 100, 30
    )

    min_lift = c3.slider(
        "Минимальный Lift",
        1.0, 20.0, 1.0, 0.1
    )

    search = st.text_input(
        "Поиск товара",
        placeholder="Например: TEACUP"
    )

    filtered = rules[
        (rules["support"] >= min_support / 100)
        & (rules["confidence"] >= min_confidence / 100)
        & (rules["lift"] >= min_lift)
    ].copy()

    if search:
        filtered = filtered[
            filtered["antecedent_names"].str.contains(
                search, case=False, regex=False, na=False
            )
            | filtered["consequent_names"].str.contains(
                search, case=False, regex=False, na=False
            )
        ]

    filtered = filtered.sort_values(
        "lift", ascending=False
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Найдено правил", len(filtered))

    c2.metric(
        "Средний Confidence",
        f"{filtered['confidence'].mean():.1%}"
        if not filtered.empty else "—"
    )

    c3.metric(
        "Максимальный Lift",
        f"{filtered['lift'].max():.2f}"
        if not filtered.empty else "—"
    )

    if filtered.empty:

        st.warning(
            "Нет правил с такими параметрами. "
            "Уменьшите значения фильтров."
        )

    else:

        fig = px.scatter(
            filtered,
            x="support",
            y="confidence",
            size="lift",
            color="lift",
            hover_data=[
                "antecedent_names",
                "consequent_names"
            ],
            color_continuous_scale="Viridis",
            title="Support — Confidence — Lift"
        )

        fig.update_xaxes(tickformat=".1%")
        fig.update_yaxes(tickformat=".0%")

        show_chart(fig)

        st.subheader("Наиболее сильные закономерности")

        display = filtered[[
            "antecedent_names",
            "consequent_names",
            "support",
            "confidence",
            "lift",
            "transaction_count"
        ]].copy()

        display["support"] *= 100
        display["confidence"] *= 100

        display.columns = [
            "Если покупают",
            "То также покупают",
            "Support (%)",
            "Confidence (%)",
            "Lift",
            "Корзины"
        ]

        st.dataframe(
            display.round(2),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Скачать отфильтрованные правила",
            filtered.to_csv(index=False).encode("utf-8-sig"),
            "association_rules.csv",
            "text/csv"
        )

    st.subheader("Что означают показатели?")

    c1, c2, c3 = st.columns(3)

    c1.markdown("""
    **Support**

    Доля всех корзин, содержащих
    товары из правила.
    """)

    c2.markdown("""
    **Confidence**

    Доля корзин с товаром A,
    в которых также присутствует B.
    """)

    c3.markdown("""
    **Lift**

    Сила связи между товарами.
    Значение больше 1 указывает
    на положительную ассоциацию.
    """)

# ==========================================
# PAGE 5: RECOMMENDATIONS
# ==========================================

elif page == "Рекомендации товаров":

    st.title("Интеллектуальные рекомендации")

    st.write(
        "Выберите товары покупателя. "
        "Система предложит сопутствующие товары "
        "на основе ассоциативных правил."
    )

    rules = load_rules("Apriori")

    available_codes = sorted({
        code
        for value in rules["antecedents"]
        for code in parse_items(value)
    })

    selected = st.multiselect(
        "Товары в корзине покупателя",
        available_codes,
        format_func=lambda code: (
            f"{product_map.get(code, code)} ({code})"
        )
    )

    confidence = st.slider(
        "Минимальная достоверность правила (%)",
        30, 100, 50
    )

    if st.button(
        "Сформировать рекомендации",
        type="primary",
        use_container_width=True
    ):

        if not selected:

            st.warning("Выберите хотя бы один товар.")

        else:

            basket = set(selected)
            recommendations = {}

            for _, rule in rules.iterrows():

                antecedents = parse_items(
                    rule["antecedents"]
                )

                consequents = parse_items(
                    rule["consequents"]
                )

                if (
                    antecedents.issubset(basket)
                    and rule["confidence"] >= confidence / 100
                    and rule["lift"] > 1
                ):

                    for code in consequents - basket:

                        item = {
                            "code": code,
                            "name": product_map.get(code, code),
                            "confidence": rule["confidence"],
                            "support": rule["support"],
                            "lift": rule["lift"],
                            "reason": rule["antecedent_names"],
                            "consequent": rule["consequent_names"]
                        }

                        if (
                            code not in recommendations
                            or item["confidence"] >
                            recommendations[code]["confidence"]
                        ):

                            recommendations[code] = item

            result = sorted(
                recommendations.values(),
                key=lambda x: (
                    x["confidence"], x["lift"]
                ),
                reverse=True
            )

            if not result:

                st.warning(
                    "Подходящие рекомендации не найдены. "
                    "Попробуйте другие товары или "
                    "уменьшите Confidence."
                )

            else:

                st.success(
                    f"Найдено рекомендаций: {len(result)}"
                )

                for i, item in enumerate(result[:10], 1):

                    with st.container(border=True):

                        st.markdown(
                            f"### {i}. {item['name']}"
                        )

                        c1, c2, c3 = st.columns(3)

                        c1.metric(
                            "Confidence правила",
                            f"{item['confidence']:.1%}"
                        )

                        c2.metric(
                            "Lift правила",
                            f"{item['lift']:.2f}"
                        )

                        c3.metric(
                            "Support правила",
                            f"{item['support']:.2%}"
                        )

                        st.progress(
                            float(item["confidence"])
                        )

                        st.caption(
                            f"Исходное правило: "
                            f"{item['reason']} → "
                            f"{item['consequent']}"
                        )

                        st.write(
                            "Бизнес-рекомендация: "
                            "предложить сопутствующий товар "
                            "или протестировать товарный комплект."
                        )

                st.caption(
                    "Метрики относятся к исходным правилам, "
                    "а не к индивидуальному прогнозу покупки."
                )

# ==========================================
# PAGE 6: ALGORITHM COMPARISON
# ==========================================

elif page == "Сравнение алгоритмов":

    st.title("Сравнение производительности")

    c1, c2, c3 = st.columns(3)

    c1.metric("Эксперименты", 24)
    c2.metric("Пороги Support", 4)
    c3.metric("Повторов", 3)

    benchmark = benchmark.copy()

    benchmark["Support (%)"] = (
        benchmark["min_support"] * 100
    )

    benchmark = benchmark.sort_values(
        "Support (%)"
    )

    log_scale = st.toggle(
        "Логарифмическая шкала времени",
        value=True
    )

    fig = px.line(
        benchmark,
        x="Support (%)",
        y="median_time_sec",
        color="algorithm",
        markers=True,
        log_y=log_scale,
        title="Время выполнения алгоритмов",
        color_discrete_sequence=COLORS,
        labels={
            "median_time_sec": "Медианное время, сек.",
            "algorithm": "Алгоритм"
        }
    )

    show_chart(fig)

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            benchmark,
            x="Support (%)",
            y="rules",
            color="algorithm",
            barmode="group",
            title="Количество ассоциативных правил",
            color_discrete_sequence=COLORS
        )

        show_chart(fig)

    with right:

        fig = px.bar(
            benchmark,
            x="Support (%)",
            y="itemsets",
            color="algorithm",
            barmode="group",
            title="Количество частых наборов",
            color_discrete_sequence=COLORS
        )

        show_chart(fig)

    st.subheader("Результаты 24 экспериментов")

    st.dataframe(
        benchmark.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Сравнение трёх реализаций")

    metrics = pd.concat([
        load_csv("apriori_metrics.csv"),
        load_csv("fp_growth_metrics.csv"),
        load_csv("spark_metrics.csv")
    ], ignore_index=True)

    fig = px.bar(
        metrics,
        x="algorithm",
        y="total_time_sec",
        color="algorithm",
        text_auto=".3f",
        color_discrete_sequence=COLORS,
        title="Время вычислений при Support 2%"
    )

    show_chart(fig)

    st.caption(
        "Отдельные первоначальные запуски. "
        "Время запуска Spark не включено. "
        "Spark генерирует правила с одним "
        "товаром в правой части."
    )

    st.success(
        "В проведённых экспериментах Apriori "
        "показал наименьшее время выполнения "
        "при всех исследованных значениях Support."
    )

    st.subheader("Проверка корректности")

    st.dataframe(
        validation,
        hide_index=True,
        use_container_width=True
    )

# ==========================================
# PAGE 7: SPARK MONITORING
# ==========================================

elif page == "Spark Monitoring":

    st.title("Apache Spark Monitoring")

    st.caption(
        "Сохранённые результаты эксперимента "
        "от 4 декабря 2026 года. "
        "Не мониторинг в реальном времени."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Completed Jobs", 16)
    c2.metric("Completed Stages", 20)
    c3.metric("Completed Tasks", 83)
    c4.metric("Failed Tasks", 0)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Cores", 8)
    c2.metric("RDD Blocks", 17)
    c3.metric("Storage Memory", "9 MiB")
    c4.metric("SQL Queries", 9)

    st.subheader("Передача и обработка данных")

    resources = pd.DataFrame({
        "Показатель": [
            "Input",
            "Shuffle Read",
            "Shuffle Write"
        ],
        "MiB": [51.9, 14.5, 14.5]
    })

    fig = px.bar(
        resources,
        x="Показатель",
        y="MiB",
        color="Показатель",
        text_auto=True,
        color_discrete_sequence=COLORS
    )

    show_chart(fig)

    st.subheader("Использование памяти для кэша")

    st.progress(9 / 1024)

    st.caption(
        "9 MiB из 1 GiB Storage Memory. "
        "Это не полное потребление RAM."
    )

    st.subheader("Результаты Spark FP-Growth")

    spark_metrics = load_csv("spark_metrics.csv")

    st.dataframe(
        spark_metrics,
        use_container_width=True,
        hide_index=True
    )

    environment = pd.DataFrame({
        "Компонент": [
            "Apache Spark",
            "Java",
            "Scala",
            "Режим",
            "Приложение"
        ],
        "Значение": [
            "4.0.1",
            "21.0.13",
            "2.13.16",
            "local[*]",
            "MarketBasketAnalytics"
        ]
    })

    st.subheader("Программная среда")

    st.dataframe(
        environment,
        hide_index=True,
        use_container_width=True
    )

    st.success(
        "Все 83 вычислительные задачи "
        "завершены успешно."
    )

st.divider()

st.caption(
    "Market Basket Analytics | "
    "UCI Online Retail | "
    "Pandas · MLxtend · PySpark · Streamlit"
)
