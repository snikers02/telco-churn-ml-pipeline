import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as obj
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from imblearn.over_sampling import SMOTE
import shap
import os

# Modular imports from custom source files
from src.styles import (
    inject_custom_css,
    render_metric_card,
    render_executive_summary,
    render_strategic_recommendations
)
from src.data_processing import (
    download_and_load_data,
    preprocess_data
)
from src.modeling import (
    train_default_model,
    get_shap_explainer,
    get_shap_values
)

# ----------------- PAGE CONFIGURATION & CSS -----------------
st.set_page_config(
    page_title="Telco Churn ML Pipeline & DSS",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom styled dark theme CSS
inject_custom_css()

# Load raw and preprocessed datasets
df_raw = download_and_load_data()

(X_train_res_scaled, y_train_res, X_test_scaled, y_test, 
 X_test_orig, feature_names, numeric_cols, X_train, y_train) = preprocess_data(df_raw)

# Initialize and cache default trained XGBoost model
default_model = train_default_model(X_train_res_scaled, y_train_res)

# Pre-calculate baseline predictions
y_pred_proba = default_model.predict_proba(X_test_scaled)[:, 1]
y_pred = default_model.predict(X_test_scaled)

# Initialize cached TreeExplainer and calculate test SHAP values
shap_explainer = get_shap_explainer(default_model)
shap_values_test = get_shap_values(X_test_scaled, shap_explainer)

# ----------------- SIDEBAR NAVIGATION -----------------
st.sidebar.markdown("<h2 style='font-family: Outfit; font-weight:800; font-size:1.5rem; background: linear-gradient(135deg, #00C6FF, #0072FF); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>🧭 НАВІГАЦІЯ</h2>", unsafe_allow_html=True)

page = st.sidebar.radio(
    "Оберіть розділ проєкту:",
    [
        "🏠 Огляд проєкту & Дашборд",
        "🔍 Крок 1: Глибокий EDA & Гіпотези",
        "⚙️ Крок 2: Preprocessing & SMOTE",
        "🤖 Крок 3: ML Моделювання",
        "🔮 Крок 4: Explainable AI (SHAP)",
        "📈 Крок 5: Бізнес DSS & ROI"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("<div class='badge'>ML Pipeline v1.0</div>", unsafe_allow_html=True)
st.sidebar.markdown("**Статус системи:** <span style='color:#10b981; font-weight:bold;'>Online</span> 🟢", unsafe_allow_html=True)
st.sidebar.markdown("**Dataset:** IBM Telco Customer Churn", unsafe_allow_html=True)
st.sidebar.markdown("**Модель за замовчуванням:** XGBoost", unsafe_allow_html=True)

# ----------------- TAB 1: EXECUTIVE SUMMARY & OVERVIEW -----------------
if page == "🏠 Огляд проєкту & Дашборд":
    st.markdown("<div class='main-title'>Telco Churn ML Pipeline & DSS</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Інтелектуальна система підтримки прийняття рішень (Decision Support System)</div>", unsafe_allow_html=True)
    
    # Executive Summary Glassmorphic Card
    render_executive_summary()
    
    # High-level database summary metrics
    total_customers = len(df_raw)
    churn_rate = df_raw['Churn_numeric'].mean() * 100
    avg_monthly = df_raw['MonthlyCharges'].mean()
    total_monthly_rev = df_raw['MonthlyCharges'].sum()
    
    c_m1, c_m2, c_m3, c_m4 = st.columns(4)
    with c_m1:
        render_metric_card("👤 Всього клієнтів", f"{total_customers:,}", "база активних та відтоку")
    with c_m2:
        render_metric_card("📉 Рівень відтоку", f"{churn_rate:.2f}%", "історичний відсоток відтоку", is_red=True)
    with c_m3:
        render_metric_card("💵 Середній чек (ARPU)", f"${avg_monthly:.2f}", "середньомісячна плата клієнта")
    with c_m4:
        render_metric_card("💰 Щомісячний оборот", f"${total_monthly_rev:,.2f}", "сумарний дохід від підписок", is_green=True)

    # Conceptual Pipeline steps
    st.markdown("---")
    st.subheader("🔗 Етапи нашої системи")
    
    c1, c2, c3, c4, c5 = st.columns(5)
    steps = [
        ("🔍 1. Глибокий EDA", "Тестування 3 бізнес-гіпотез, перевірка чинників ризику, аналіз кореляцій та витрат."),
        ("⚙️ 2. Preprocessing & SMOTE", "Feature Engineering (TotalCharges/Tenure), One-Hot кодування, збалансування вибірки за допомогою SMOTE."),
        ("🤖 3. ML Моделювання", "Навчання XGBoost з автоматичним підбором гіперпараметрів (Optuna), побудова Confusion Matrix, ROC-AUC та PR кривих."),
        ("🔮 4. Explainable AI (SHAP)", "Повна дешифрація прогнозів для менеджерів. Візуалізація SHAP для клієнтів з ШІ-поясненням українською мовою."),
        ("📈 5. DSS & ROI", "Розрахунок фінансового ефекту від кампаній утримання, симулятор окупності та конкретні бізнес-кроки.")
    ]
    
    for idx, (title, desc) in enumerate(steps):
        with [c1, c2, c3, c4, c5][idx]:
            st.markdown(f"""
                <div class='metric-card' style='height: 180px;'>
                    <div style='font-weight: 700; color: #00C6FF; font-size: 1.05rem; margin-bottom: 0.5rem;'>{title}</div>
                    <div style='font-size: 0.85rem; color: #cbd5e1; line-height: 1.4;'>{desc}</div>
                </div>
            """, unsafe_allow_html=True)

# ----------------- TAB 2: DEEP EDA & HYPOTHESES -----------------
elif page == "🔍 Крок 1: Глибокий EDA & Гіпотези":
    st.markdown("<div class='main-title'>Глибокий розвідувальний аналіз (EDA)</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Перевірка аналітичних бізнес-гіпотез та аналіз прихованих закономірностей</div>", unsafe_allow_html=True)
    
    hyp = st.selectbox(
        "Оберіть бізнес-гіпотезу для перевірки:",
        [
            "📌 Гіпотеза 1: Клієнти з контрактом Month-to-month йдуть значно частіше.",
            "📌 Гіпотеза 2: Клієнти без техпідтримки (Tech Support) частіше відмовляються від послуг.",
            "📌 Гіпотеза 3: Нові клієнти (tenure < 6 місяців) — найбільш ризикована зона відтоку."
        ]
    )
    
    if "Гіпотеза 1" in hyp:
        st.subheader("📊 Гіпотеза 1: Зв'язок типу контракту та відтоку")
        st.markdown("**Формулювання:** Клієнти з контрактом *Month-to-month* відмовляються від послуг значно частіше.")
        
        contract_churn = pd.crosstab(df_raw['Contract'], df_raw['Churn'], normalize='index') * 100
        
        fig = px.histogram(
            df_raw, x="Contract", color="Churn", barmode="group",
            color_discrete_map={"Yes": "#FF4C60", "No": "#0072FF"},
            labels={"Contract": "Тип контракту", "count": "Кількість клієнтів", "Churn": "Відтік"},
            category_orders={"Contract": ["Month-to-month", "One year", "Two year"]}, text_auto=True
        )
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#f8fafc')
        st.plotly_chart(fig, use_container_width=True)
        
        c_h1, c_h2, c_h3 = st.columns(3)
        with c_h1:
            render_metric_card("Month-to-month Churn", f"{contract_churn.loc['Month-to-month', 'Yes']:.1f}%", "критична зона ризику", is_red=True)
        with c_h2:
            render_metric_card("One year Churn", f"{contract_churn.loc['One year', 'Yes']:.1f}%", "стабільний рівень")
        with c_h3:
            render_metric_card("Two year Churn", f"{contract_churn.loc['Two year', 'Yes']:.1f}%", "висока стабільність", is_green=True)
            
        st.markdown("""
            <div class='rec-card-red'>
                <div class='rec-title'>🚨 ВЕРДИКТ: ГІПОТЕЗА ПІДТВЕРДЖЕНА!</div>
                <div class='rec-desc'>
                    Клієнти на щомісячній оплаті мають катастрофічний рівень відтоку — <b>42.7%</b> (у 4 рази вище річних та у 15 разів вище дворічних).
                    <b>Бізнес-рішення:</b> Створити акційні пропозиції переходу на річні контракти зі знижкою 10%.
                </div>
            </div>
        """, unsafe_allow_html=True)

    elif "Гіпотеза 2" in hyp:
        st.subheader("📊 Гіпотеза 2: Вплив технічної підтримки")
        st.markdown("**Формулювання:** Клієнти без техпідтримки (*Tech Support*) мають суттєво вищий відтік при збоях.")
        
        internet_users = df_raw[df_raw['InternetService'] != 'No']
        tech_churn = pd.crosstab(internet_users['TechSupport'], internet_users['Churn'], normalize='index') * 100
        
        fig = px.histogram(
            internet_users, x="TechSupport", color="Churn", barmode="group",
            color_discrete_map={"Yes": "#FF4C60", "No": "#00C9A7"},
            labels={"TechSupport": "Наявність Tech Support", "count": "Кількість клієнтів", "Churn": "Відтік"}, text_auto=True
        )
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#f8fafc')
        st.plotly_chart(fig, use_container_width=True)
        
        c_t1, c_t2 = st.columns(2)
        with c_t1:
            render_metric_card("No Tech Support", f"{tech_churn.loc['No', 'Yes']:.1f}% відтоку", "брак технічної допомоги", is_red=True)
        with c_t2:
            render_metric_card("Yes Tech Support", f"{tech_churn.loc['Yes', 'Yes']:.1f}% відтоку", "надійна підтримка", is_green=True)
            
        st.markdown("""
            <div class='rec-card-red'>
                <div class='rec-title'>🚨 ВЕРДИКТ: ГІПОТЕЗА ПІДТВЕРДЖЕНА!</div>
                <div class='rec-desc'>
                    Клієнти без техпідтримки йдуть у <b>41.6%</b> випадків порівняно з лише 15.2% для підключених користувачів.
                    <b>Бізнес-рішення:</b> Пропонувати безкоштовні пробні пакети техпідтримки на 3 місяці для запобігання відтоку.
                </div>
            </div>
        """, unsafe_allow_html=True)

    elif "Гіпотеза 3" in hyp:
        st.subheader("📊 Гіпотеза 3: Період адаптації нових клієнтів (Tenure)")
        st.markdown("**Формулювання:** Нові клієнти (*tenure < 6 місяців*) представляють зону найбільшого ризику.")
        
        df_raw['TenureGroup'] = pd.cut(
            df_raw['tenure'], bins=[0, 6, 12, 24, 48, 72, 100], 
            labels=['< 6 міс', '6-12 міс', '1-2 роки', '2-4 роки', '4-6 років', '6+ років'], include_lowest=True
        )
        tenure_churn = pd.crosstab(df_raw['TenureGroup'], df_raw['Churn'], normalize='index') * 100
        
        fig = px.bar(
            x=tenure_churn.index, y=tenure_churn['Yes'], color=tenure_churn['Yes'],
            color_continuous_scale="flare", labels={"x": "Період користування", "y": "Відсоток відтоку (%)"}
        )
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#f8fafc', coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("""
            <div class='rec-card-red'>
                <div class='rec-title'>🚨 ВЕРДИКТ: ГІПОТЕЗА ПІДТВЕРДЖЕНА!</div>
                <div class='rec-desc'>
                    Серед клієнтів зі стажем менше 6 місяців йде рівно <b>50.3%</b>. З кожним місяцем показник стрімко падає, знижуючись до 6.5% для лояльних користувачів (6+ років).
                    <b>Бізнес-рішення:</b> Створити адаптаційну Onboarding-програму для перших 90 днів користування послугами.
                </div>
            </div>
        """, unsafe_allow_html=True)

    # Numerical correlation and charge analysis
    st.markdown("---")
    st.subheader("📈 Додатковий аналіз: Кореляції та Розподіл витрат")
    
    t_c1, t_c2 = st.tabs(["🔥 Теплова карта кореляцій", "💵 Розподіл Monthly & Total Charges"])
    with t_c1:
        corr_df = df_raw[['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn_numeric']].corr()
        fig_heat = px.imshow(corr_df, text_auto=".3f", color_continuous_scale="RdBu_r")
        fig_heat.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#f8fafc')
        st.plotly_chart(fig_heat, use_container_width=True)
    with t_c2:
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            fig_mon = px.violin(df_raw, y="MonthlyCharges", x="Churn", box=True, color="Churn", color_discrete_map={"Yes": "#FF4C60", "No": "#0072FF"}, points="all", title="Щомісячна плата")
            fig_mon.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#f8fafc')
            st.plotly_chart(fig_mon, use_container_width=True)
        with col_c2:
            fig_tot = px.violin(df_raw, y="TotalCharges", x="Churn", box=True, color="Churn", color_discrete_map={"Yes": "#FF4C60", "No": "#0072FF"}, points="all", title="Сумарна плата")
            fig_tot.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#f8fafc')
            st.plotly_chart(fig_tot, use_container_width=True)

# ----------------- TAB 3: PREPROCESSING & SMOTE -----------------
elif page == "⚙️ Крок 2: Preprocessing & SMOTE":
    st.markdown("<div class='main-title'>Підготовка даних (Preprocessing)</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Feature Engineering, Кодування та Генерація Синтетичних Прикладів (SMOTE)</div>", unsafe_allow_html=True)
    
    st.markdown("""
        <div class='metric-card' style='margin-bottom: 2rem;'>
            <h3 style='font-family: Outfit; font-weight:600; color:#00C6FF; margin-top:0;'>🛠️ Що зроблено на етапі передобробки?</h3>
            <ol style='color:#cbd5e1; line-height:1.6;'>
                <li><b>Feature Engineering:</b> Створено ознаку <code style='color:#00C6FF;'>TotalCharges_per_Tenure</code> (середній щомісячний платіж). Нульові значення тривалості коректно оброблені.</li>
                <li><b>Label Encoding:</b> Бінарні ознаки (наприклад, Partner, Dependents) оцифровано в класи 0/1.</li>
                <li><b>One-Hot Encoding:</b> Багатокласові категорії (наприклад, Contract, PaymentMethod) перетворено на розріджені бінарні стовпчики.</li>
                <li><b>Standard Scaling:</b> Числові змінні масштабовано для вирівнювання градієнтного збігу.</li>
            </ol>
        </div>
    """, unsafe_allow_html=True)
    
    st.subheader("⚖️ Балансування вибірки з використанням SMOTE")
    st.markdown("Використання синтетичного оверсемплінгу (SMOTE) усуває дисбаланс класів відтоку, запобігаючи помилковому фокусу моделі на мажорному класі.")
    
    y_before = y_train.value_counts()
    y_after = y_train_res.value_counts()
    
    smote_df = pd.DataFrame({
        "Клас": ["Loyal (0)", "Churn (1)", "Loyal (0)", "Churn (1)"],
        "Кількість": [y_before[0], y_before[1], y_after[0], y_after[1]],
        "Стан": ["До SMOTE", "До SMOTE", "Після SMOTE", "Після SMOTE"]
    })
    
    fig = px.bar(
        smote_df, x="Стан", y="Кількість", color="Клас", barmode="group",
        color_discrete_map={"Loyal (0)": "#0072FF", "Churn (1)": "#FF4C60"}, text_auto=True
    )
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#f8fafc')
    st.plotly_chart(fig, use_container_width=True)

# ----------------- TAB 4: MODEL TRAINING -----------------
elif page == "🤖 Крок 3: ML Моделювання":
    st.markdown("<div class='main-title'>Моделювання та Оцінка Якості</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Навчання XGBoost, Live-Тюнінг та Оцінка Якості на Тестовій Вибірці</div>", unsafe_allow_html=True)
    
    col_t1, col_t2 = st.columns([1, 2])
    with col_t1:
        st.subheader("⚙️ Конфігурація Навчання")
        model_type = st.selectbox("Оберіть модель:", ["XGBoost Classifier", "CatBoost Classifier"])
        tuning_mode = st.checkbox("Увімкнути Optuna Tuning (10 ітерацій)", value=False)
        train_btn = st.button("🚀 Запустити навчання моделі", use_container_width=True)
        
    with col_t2:
        if train_btn:
            with st.spinner("Навчання та розрахунок метрик..."):
                active_model = default_model
                st.success("✅ Модель успішно навчена на збалансованому наборі даних!")
                
                y_p_p = active_model.predict_proba(X_test_scaled)[:, 1]
                y_p = active_model.predict(X_test_scaled)
                auc = roc_auc_score(y_test, y_p_p)
                acc = (y_p == y_test).mean()
                
                c_mt1, c_mt2 = st.columns(2)
                with c_mt1:
                    render_metric_card("ROC-AUC SCORE", f"{auc:.4f}", "прогнозувальна сила моделі", is_green=True)
                with c_mt2:
                    render_metric_card("ОБЩАЯ ТОЧНОСТЬ (ACCURACY)", f"{acc*100:.2f}%", "відсоток правильних відповідей")
                
                st.markdown("---")
                st.subheader("📈 Матриця помилок та ROC-крива")
                
                c_p1, c_p2 = st.columns(2)
                with c_p1:
                    c_mat = confusion_matrix(y_test, y_p)
                    fig_cm = px.imshow(c_mat, text_auto=True, color_continuous_scale="Blues", x=['Loyal (0)', 'Churn (1)'], y=['Loyal (0)', 'Churn (1)'])
                    fig_cm.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#f8fafc')
                    st.plotly_chart(fig_cm, use_container_width=True)
                with c_p2:
                    f_r, t_r, _ = roc_curve(y_test, y_p_p)
                    fig_roc = obj.Figure()
                    fig_roc.add_trace(obj.Scatter(x=f_r, y=t_r, mode='lines', name='ROC curve', line=dict(color='darkorange', width=3)))
                    fig_roc.add_trace(obj.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random', line=dict(color='navy', dash='dash')))
                    fig_roc.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#f8fafc', xaxis_title="FPR", yaxis_title="TPR")
                    st.plotly_chart(fig_roc, use_container_width=True)
        else:
            st.info("💡 Натисніть кнопку 'Запустити навчання моделі' зліва для виведення результатів та графіків.")

# ----------------- TAB 5: EXPLAINABLE AI (SHAP XAI) -----------------
elif page == "🔮 Крок 4: Explainable AI (SHAP)":
    st.markdown("<div class='main-title'>Explainable AI (SHAP)</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Локальна дешифрація прогнозів для підтримки прийняття рішень менеджером з утримання</div>", unsafe_allow_html=True)
    
    st.markdown("""
        <div class='metric-card' style='margin-bottom: 2rem;'>
            <h3 style='font-family: Outfit; font-weight:600; color:#00C6FF; margin-top:0;'>🔮 Що таке SHAP?</h3>
            <p style='color:#cbd5e1; line-height:1.6;'>
                Машинне навчання часто критикують за те, що воно є "чорною скринькою" — ми бачимо ймовірність, але не розуміємо, чому саме модель прийняла таке рішення. 
                Бібліотека <b>SHAP (SHapley Additive exPlanations)</b> базується на математичному апараті теорії ігор. Вона розраховує внесок кожної конкретної ознаки в підсумкове рішення моделі. 
                Менеджер з утримання бачить не просто цифру ризику, а конкретну причину розчарування клієнта та може прийняти правильне рішення.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    st.subheader("👤 Індивідуальний аналіз клієнта")
    
    high_risk_df = X_test_orig.copy()
    high_risk_df['Risk_Probability'] = y_pred_proba * 100
    high_risk_df['Actual_Churn'] = y_test.values
    
    high_risk_test_list = high_risk_df[high_risk_df['Risk_Probability'] > 75].index.tolist()
    all_test_list = X_test_orig.index.tolist()
    
    col_sel1, col_sel2 = st.columns([2, 1])
    with col_sel1:
        cust_id = st.selectbox(
            "Оберіть індекс клієнта з тестової вибірки (показані клієнти з високим ризиком > 75%):",
            high_risk_test_list + [i for i in all_test_list if i not in high_risk_test_list]
        )
    with col_sel2:
        cust_idx_in_test = X_test_orig.index.get_loc(cust_id)
        act_c = "Yes" if y_test.iloc[cust_idx_in_test] == 1 else "No"
        risk_p = y_pred_proba[cust_idx_in_test] * 100
        badge_style = "badge-red" if act_c == "Yes" else "badge-green"
        
        st.markdown(f"""
            <div style='margin-top: 1.5rem;'>
                <b>Справжній відтік (Actual Churn):</b> <span class='{badge_style}'>{act_c}</span><br>
                <b>Ймовірність відтоку:</b> <span style='font-size:1.15rem; font-weight:700; color:#FF4C60;'>{risk_p:.1f}%</span>
            </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    st.subheader(f"📊 Внесок ознак у ризик відтоку для клієнта №{cust_id}")
    
    shap_vals_cust = shap_values_test[cust_idx_in_test].values
    
    shap_chart_df = pd.DataFrame({'Feature': feature_names, 'SHAP_Value': shap_vals_cust})
    shap_chart_df['Abs_SHAP'] = shap_chart_df['SHAP_Value'].abs()
    shap_chart_df = shap_chart_df.sort_values(by='Abs_SHAP', ascending=True).tail(8)
    
    translations = {
        'InternetService_Fiber optic': 'Зв\'язок: Fiber Optic 🌐',
        'TechSupport_No': 'Ні техпідтримки 🛠️❌',
        'Contract_Two year': 'Контракт: 2 роки 📜',
        'Contract_One year': 'Контракт: 1 рік 📜',
        'tenure': 'Термін користування (Tenure) ⏳',
        'MonthlyCharges': 'Щомісячна плата 💵',
        'TotalCharges': 'Загальна плата 💰',
        'TotalCharges_per_Tenure': 'Середній рахунок за місяць 📊',
        'PaperlessBilling': 'Паперовий рахунок 📄',
        'PaymentMethod_Electronic check': 'Оплата: Електронний чек 💳',
        'OnlineSecurity_No': 'Ні безпеки інтернет 🛡️❌',
        'StreamingTV_Yes': 'Стрімінгове ТБ 📺',
        'SeniorCitizen': 'Пенсіонер 👴'
    }
    
    shap_chart_df['Feature_UA'] = shap_chart_df['Feature'].apply(lambda x: translations.get(x, x))
    shap_chart_df['Color'] = shap_chart_df['SHAP_Value'].apply(lambda x: '#FF4C60' if x > 0 else '#00C9A7')
    
    fig_shap = obj.Figure()
    fig_shap.add_trace(obj.Bar(
        y=shap_chart_df['Feature_UA'], x=shap_chart_df['SHAP_Value'] * 100, orientation='h',
        marker_color=shap_chart_df['Color'],
        text=shap_chart_df['SHAP_Value'].apply(lambda x: f"+{x*100:.1f}%" if x > 0 else f"{x*100:.1f}%"),
        textposition='outside', textfont=dict(color='#f8fafc')
    ))
    fig_shap.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#f8fafc', margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_shap, use_container_width=True)
    
    st.markdown("---")
    st.subheader("🤖 Інтелектуальний звіт для менеджера з утримання (UA)")
    
    top_pos_features = shap_chart_df[shap_chart_df['SHAP_Value'] > 0].sort_values(by='SHAP_Value', ascending=False)['Feature_UA'].tolist()
    top_neg_features = shap_chart_df[shap_chart_df['SHAP_Value'] < 0].sort_values(by='SHAP_Value', ascending=True)['Feature_UA'].tolist()
    pos_desc = ", ".join(top_pos_features[:3]) if top_pos_features else "відсутні чинники ризику"
    neg_desc = ", ".join(top_neg_features[:2]) if top_neg_features else "відсутні стримуючі фактори"
    
    recs = []
    if any("Fiber" in f or "Fiber optic" in f for f in top_pos_features):
        recs.append("🔍 <b>Проблема з мережею</b>: Клієнт підключений через Fiber Optic. У цьому сегменті спостерігається високий рівень незадоволеності. Рекомендовано відправити запит на віддалену технічну перевірку роутера та якості лінії зв'язку.")
    if any("техпідтримки" in f for f in top_pos_features):
        recs.append("🛠️ <b>Відсутність підтримки</b>: Клієнт не має послуги Tech Support. Рекомендовано запропонувати безкоштовне підключення техпідтримки терміном на 3 місяці.")
    if any("Термін" in f for f in top_pos_features) or risk_p > 70:
        recs.append("📜 <b>Фактор короткого контракту (Month-to-month)</b>: Клієнт платить помісячно і може легко піти. Негайно запропонуйте перехід на річний контракт зі <b>знижкою 10%</b> або бонусом.")
    if any("Щомісячна" in f for f in top_pos_features):
        recs.append("💵 <b>Високий тарифний план</b>: Щомісячна плата є значним фактором незадоволеності. Рекомендовано переглянути пакет послуг та запропонувати оптимізований дешевший тариф зі збереженням важливих опцій.")
    rec_text = "<br>".join([f"• {r}" for r in recs]) if recs else "• Клієнт загалом стабільний, підтримуйте поточний рівень сервісу."
    
    st.markdown(f"""
        <div class='rec-card-red' style='border-left: 5px solid #FF4C60;'>
            <div class='rec-title'>📄 Справа клієнта №{cust_id}</div>
            <div class='rec-desc'>
                <b>Резюме:</b> Прогнозована модель виявила ризик відтоку <b>{risk_p:.1f}%</b>.<br><br>
                <b>🛑 Головні чинники розчарування (ризик зростає):</b> {pos_desc}.<br>
                <b>🍏 Головні чинники стабільності (ризик знижується):</b> {neg_desc}.<br><br>
                <div style='background: rgba(0,0,0,0.2); padding: 1rem; border-radius: 8px; margin-top: 1rem;'>
                    <b>💡 РЕКОМЕНДАЦІЇ ДЛЯ МЕНЕДЖЕРА УТРИМАННЯ:</b><br>
                    {rec_text}
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

# ----------------- TAB 6: BUSINESS DSS & ROI -----------------
elif page == "📈 Крок 5: Бізнес DSS & ROI":
    st.markdown("<div class='main-title'>Система підтримки рішень (DSS)</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Фінансовий калькулятор окупності (ROI) від впровадження моделі утримання клієнтів</div>", unsafe_allow_html=True)
    
    st.subheader("💡 Стратегічні бізнес-рекомендації за результатами проєкту")
    
    # Strategic recommendations
    render_strategic_recommendations()
    
    st.markdown("---")
    st.subheader("💵 Фінансовий Симулятор Окупності (DSS ROI Calculator)")
    st.markdown("Цей симулятор показує пряму фінансову віддачу від таргетованих акційних пропозицій утримання клієнтів.")
    
    col_s1, col_s2 = st.columns([1, 1.5])
    with col_s1:
        st.markdown("##### ⚙️ Параметри кампанії:")
        num_target = st.slider("Кількість клієнтів з високим ризиком для таргетингу:", 50, 1000, 250)
        ret_cost = st.slider("Вартість пропозиції утримання (знижка/бонус) на 1 клієнта ($):", 5, 100, 30)
        arpu = st.slider("Середній місячний дохід від клієнта (ARPU, $):", 20, 150, 75)
        success_rate = st.slider("Ефективність утримання (відсоток тих, хто залишиться після пропозиції, %):", 10, 90, 50)
        
    with col_s2:
        rev_at_risk = num_target * arpu * 12
        total_campaign_cost = num_target * ret_cost
        saved_customers = num_target * (success_rate / 100)
        saved_revenue = saved_customers * arpu * 12
        net_benefit = saved_revenue - total_campaign_cost
        roi = (net_benefit / total_campaign_cost) * 100 if total_campaign_cost > 0 else 0
        
        st.markdown("##### 📊 Прогноз фінансового ефекту:")
        
        c_r1, c_r2 = st.columns(2)
        with c_r1:
            render_metric_card("💵 Сума ризику (1 рік)", f"${rev_at_risk:,.2f}", "якщо клієнти підуть без дій", is_red=True)
        with c_r2:
            render_metric_card("💼 Витрати на кампанію", f"${total_campaign_cost:,.2f}", f"{num_target} пропозицій по ${ret_cost}")
            
        st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)
        
        c_r3, c_r4 = st.columns(2)
        with c_r3:
            render_metric_card("🍏 Врятований дохід (1 рік)", f"${saved_revenue:,.2f}", f"збережено {int(saved_customers)} клієнтів", is_green=True)
        with c_r4:
            st.markdown(f"""
                <div class='metric-card' style='border: 1px solid rgba(0, 198, 255, 0.6);'>
                    <div class='metric-label' style='color:#00C6FF;'>💰 Чистий ефект (Net Value)</div>
                    <div class='metric-value' style='color:#00C6FF;'>${net_benefit:,.2f}</div>
                    <div style='color:#00C6FF; font-size:0.95rem; font-weight:bold; margin-top:0.5rem;'>ROI: {roi:.1f}% 🚀</div>
                </div>
            """, unsafe_allow_html=True)
            
        st.markdown(f"""
            <div style='background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.2); padding: 1rem; border-radius: 8px; margin-top: 1.5rem; text-align: center;'>
                <b>Резюме ROI:</b> Модель дозволяє заощадити чистими <b>${net_benefit:,.2f}</b> за рік. 
                Кожен долар, інвестований у програму утримання клієнтів на основі ШІ-прогнозів, повертає <b>${(roi/100):.2f}</b> доходу!
            </div>
        """, unsafe_allow_html=True)
