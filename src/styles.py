import streamlit as st

def inject_custom_css():
    st.markdown("""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Outfit:wght@400;600;800&display=swap');
            
            html, body, [class*="css"] {
                font-family: 'Inter', sans-serif;
            }
            
            .main-title {
                font-family: 'Outfit', sans-serif;
                font-weight: 800;
                background: linear-gradient(135deg, #00C6FF 0%, #0072FF 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                font-size: 3rem;
                margin-bottom: 0.2rem;
                text-align: left;
            }
            
            .subtitle {
                font-family: 'Inter', sans-serif;
                font-weight: 300;
                color: #94a3b8;
                font-size: 1.1rem;
                margin-bottom: 2rem;
            }
            
            .metric-card {
                background: rgba(30, 41, 59, 0.45);
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 16px;
                padding: 1.5rem;
                box-shadow: 0 4px 30px rgba(0, 0, 0, 0.2);
                backdrop-filter: blur(5px);
                -webkit-backdrop-filter: blur(5px);
                transition: all 0.3s ease;
            }
            
            .metric-card:hover {
                border: 1px solid rgba(0, 198, 255, 0.4);
                transform: translateY(-2px);
            }
            
            .metric-label {
                color: #94a3b8;
                font-size: 0.9rem;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                margin-bottom: 0.5rem;
            }
            
            .metric-value {
                font-family: 'Outfit', sans-serif;
                font-size: 2.2rem;
                font-weight: 700;
                color: #f8fafc;
            }
            
            .badge {
                background: rgba(0, 198, 255, 0.15);
                color: #00C6FF;
                border: 1px solid rgba(0, 198, 255, 0.3);
                padding: 0.25rem 0.75rem;
                border-radius: 9999px;
                font-size: 0.8rem;
                font-weight: 600;
                display: inline-block;
                margin-bottom: 1rem;
            }
            
            .badge-red {
                background: rgba(239, 68, 68, 0.15);
                color: #ef4444;
                border: 1px solid rgba(239, 68, 68, 0.3);
                padding: 0.25rem 0.75rem;
                border-radius: 9999px;
                font-size: 0.8rem;
                font-weight: 600;
                display: inline-block;
            }
            
            .badge-green {
                background: rgba(16, 185, 129, 0.15);
                color: #10b981;
                border: 1px solid rgba(16, 185, 129, 0.3);
                padding: 0.25rem 0.75rem;
                border-radius: 9999px;
                font-size: 0.8rem;
                font-weight: 600;
                display: inline-block;
            }
            
            .rec-card {
                background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.8) 100%);
                border-left: 5px solid #0072FF;
                border-radius: 12px;
                padding: 1.5rem;
                margin-bottom: 1rem;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            }
            
            .rec-card-red {
                background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.8) 100%);
                border-left: 5px solid #ef4444;
                border-radius: 12px;
                padding: 1.5rem;
                margin-bottom: 1rem;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            }
            
            .rec-title {
                font-family: 'Outfit', sans-serif;
                font-weight: 600;
                font-size: 1.2rem;
                color: #f8fafc;
                margin-bottom: 0.5rem;
            }
            
            .rec-desc {
                color: #cbd5e1;
                font-size: 0.95rem;
                line-height: 1.5;
            }
        </style>
    """, unsafe_allow_html=True)

def render_metric_card(label, value, subtext, is_red=False, is_green=False):
    value_color = "#f8fafc"
    if is_red:
        value_color = "#FF4C60"
    elif is_green:
        value_color = "#00C9A7"
        
    st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>{label}</div>
            <div class='metric-value' style='color:{value_color};'>{value}</div>
            <div style='color:#94a3b8; font-size:0.8rem; margin-top:0.5rem;'>{subtext}</div>
        </div>
    """, unsafe_allow_html=True)

def render_executive_summary():
    st.markdown("""
        <div class='metric-card' style='margin-bottom: 2rem;'>
            <h3 style='font-family: Outfit; font-weight:600; color:#00C6FF; margin-top:0;'>🌟 Executive Summary (Короткий огляд для керівництва)</h3>
            <p style='color:#cbd5e1; line-height:1.6; font-size:1.05rem;'>
                Ефективний ШІ — це не лише підбір складної архітектури моделі, а повний, прозорий та інтерпретований цикл обробки даних. 
                Ця аналітична платформа демонструє повний <b>ML-Pipeline</b>, який допомагає телеком-провайдеру виявляти незадоволених клієнтів задовго до того, як вони відмовляться від послуг. 
                Використовуючи методи глибинного аналізу, ресинтезу класів (SMOTE), градієнтного бустингу (XGBoost) та теорії ігор SHAP (Explainable AI), ми перетворили "чорну скриньку" машинного навчання на прозорий інструмент утримання клієнтів з чітким розрахунком фінансового ROI.
            </p>
        </div>
    """, unsafe_allow_html=True)

def render_strategic_recommendations():
    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown("""
            <div class='rec-card' style='height:300px;'>
                <div class='rec-title'>📜 Контракти Month-to-Month</div>
                <div class='rec-desc'>
                    <b>Проблема:</b> Понад 42% клієнтів на місячних контрактах відмовляються від послуг.<br><br>
                    <b>Стратегічне рішення:</b> 
                    Впровадити e-mail/SMS розсилку з пропозицією <b>10% знижки</b> при переході на річний контракт. 
                    Це підвищить LTV клієнтів та знизить відтік у 4 рази.
                </div>
            </div>
        """, unsafe_allow_html=True)
        
    with r2:
        st.markdown("""
            <div class='rec-card' style='border-left: 5px solid #FF4C60; height:300px;'>
                <div class='rec-title'>🌐 Сегмент Fiber Optic</div>
                <div class='rec-desc'>
                    <b>Проблема:</b> Клієнти з типом зв'язку Fiber Optic мають критично високий відтік.<br><br>
                    <b>Стратегічне рішення:</b> 
                    Провести позачерговий технічний аудит покриття та якості лінії. 
                    Усунути технічні збої та покращити роботу клієнтського сервісу для користувачів Fiber Optic.
                </div>
            </div>
        """, unsafe_allow_html=True)
        
    with r3:
        st.markdown("""
            <div class='rec-card' style='border-left: 5px solid #00C9A7; height:300px;'>
                <div class='rec-title'>🛠️ Підтримка Tech Support</div>
                <div class='rec-desc'>
                    <b>Проблема:</b> Клієнти без техпідтримки йдуть у 2.7 разів частіше.<br><br>
                    <b>Стратегічне рішення:</b> 
                    Безкоштовно підключати пакет Tech Support + Online Security для всіх нових клієнтів терміном на 3 місяці для адаптації та зростання довіри.
                </div>
            </div>
        """, unsafe_allow_html=True)
