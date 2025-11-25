import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Настройка страницы
st.set_page_config(
    page_title="Оценка ментального здоровья студентов",
    page_icon="🎓",
    layout="wide"
)

# Заголовок
st.title("🎓 Оценка ментального здоровья студентов")
st.markdown("Заполните анкету для анализа вашего психологического состояния")

# Загрузка данных
@st.cache_data
def load_data():
    data = {
        'Пол': ['Женский', 'Мужской', 'Женский', 'Мужской', 'Женский', 'Мужской', 'Женский', 'Мужской'],
        'Возраст': [18, 21, 19, 22, 23, 20, 24, 19],
        'Направление': ['Инженерия', 'ИТ', 'Компьютерные науки', 'Юриспруденция', 'Психология', 'Инженерия', 'Математика', 'Компьютерные науки'],
        'Курс': ['1 курс', '2 курс', '1 курс', '3 курс', '2 курс', '1 курс', '4 курс', '2 курс'],
        'Успеваемость': ['Хорошо', 'Хорошо', 'Отлично', 'Хорошо', 'Отлично', 'Хорошо', 'Отлично', 'Хорошо'],
        'Семейное положение': ['Не женат/не замужем', 'Не женат/не замужем', 'Не женат/не замужем', 'Женат/замужем', 'Не женат/не замужем', 'Не женат/не замужем', 'Женат/замужем', 'Не женат/не замужем'],
        'Депрессия': ['Да', 'Нет', 'Да', 'Да', 'Нет', 'Нет', 'Да', 'Нет'],
        'Тревожность': ['Нет', 'Да', 'Да', 'Нет', 'Нет', 'Да', 'Да', 'Да'],
        'Панические атаки': ['Да', 'Нет', 'Да', 'Нет', 'Нет', 'Да', 'Нет', 'Нет']
    }
    return pd.DataFrame(data)

df = load_data()

# Обучение модели
@st.cache_resource
def train_models():
    models = {}
    label_encoders = {}
    
    # Кодирование категориальных признаков
    categorical_columns = ['Пол', 'Направление', 'Курс', 'Успеваемость', 'Семейное положение']
    
    for col in categorical_columns:
        le = LabelEncoder()
        df[col + '_encoded'] = le.fit_transform(df[col])
        label_encoders[col] = le
    
    # Признаки для обучения
    features = ['Пол_encoded', 'Возраст', 'Направление_encoded', 'Курс_encoded', 'Успеваемость_encoded', 'Семейное положение_encoded']
    X = df[features]
    
    # Целевые переменные
    target_columns = ['Депрессия', 'Тревожность', 'Панические атаки']
    
    for target in target_columns:
        y = df[target].map({'Да': 1, 'Нет': 0})
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X, y)
        models[target] = model
    
    return models, label_encoders

# Загрузка моделей
models, label_encoders = train_models()

# Анкета
st.header("📝 Анкета студента")

with st.form("health_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        пол = st.selectbox("Пол", ["Женский", "Мужской"])
        возраст = st.slider("Возраст", 17, 30, 20)
        направление = st.selectbox("Направление обучения", [
            "Инженерия", "ИТ", "Компьютерные науки", "Юриспруденция", 
            "Психология", "Математика", "Медицина", "Экономика", "Менеджмент",
            "Филология", "Биология", "Химия", "Физика"
        ])
    
    with col2:
        курс = st.selectbox("Курс", ["1 курс", "2 курс", "3 курс", "4 курс", "5 курс"])
        успеваемость = st.selectbox("Успеваемость", [
            "Неудовлетворительно",
            "Удовлетворительно", 
            "Хорошо",
            "Отлично"
        ])
        семейное_положение = st.selectbox("Семейное положение", [
            "Не женат/не замужем", 
            "Женат/замужем", 
            "В отношениях"
        ])
    
    submitted = st.form_submit_button("Получить анализ", type="primary")

# Обработка результатов
if submitted:
    # Подготовка данных для прогноза
    user_data = {
        'Пол': пол,
        'Возраст': возраст,
        'Направление': направление,
        'Курс': курс,
        'Успеваемость': успеваемость,
        'Семейное положение': семейное_положение
    }
    
    # Кодирование данных
    encoded_data = []
    for col, value in user_data.items():
        if col in label_encoders:
            if value not in label_encoders[col].classes_:
                label_encoders[col].classes_ = np.append(label_encoders[col].classes_, value)
            encoded_value = label_encoders[col].transform([value])[0]
            encoded_data.append(encoded_value)
        else:
            encoded_data.append(value)
    
    # Прогнозирование
    st.header("📊 Результаты анализа")
    
    predictions = {}
    for problem, model in models.items():
        prob = model.predict_proba([encoded_data])[0][1]
        predictions[problem] = prob
    
    # Отображение результатов
    st.subheader("Оценка рисков психологических состояний:")
    
    problem_names = {
        'Депрессия': 'Депрессия',
        'Тревожность': 'Тревожность',
        'Панические атаки': 'Панические атаки'
    }
    
    # Создаем колонки для лучшего отображения
    col1, col2, col3 = st.columns(3)
    
    with col1:
        prob_depression = predictions['Депрессия']
        risk_level_depression = "Высокий" if prob_depression > 0.6 else "Повышенный" if prob_depression > 0.3 else "Низкий"
        color_depression = "🔴" if prob_depression > 0.6 else "🟡" if prob_depression > 0.3 else "🟢"
        
        st.metric(
            label="Депрессия", 
            value=f"{prob_depression:.1%}",
            delta=risk_level_depression,
            delta_color="inverse"
        )
        st.progress(prob_depression)
        st.caption(f"Уровень риска: {risk_level_depression} {color_depression}")
    
    with col2:
        prob_anxiety = predictions['Тревожность']
        risk_level_anxiety = "Высокий" if prob_anxiety > 0.6 else "Повышенный" if prob_anxiety > 0.3 else "Низкий"
        color_anxiety = "🔴" if prob_anxiety > 0.6 else "🟡" if prob_anxiety > 0.3 else "🟢"
        
        st.metric(
            label="Тревожность", 
            value=f"{prob_anxiety:.1%}",
            delta=risk_level_anxiety,
            delta_color="inverse"
        )
        st.progress(prob_anxiety)
        st.caption(f"Уровень риска: {risk_level_anxiety} {color_anxiety}")
    
    with col3:
        prob_panic = predictions['Панические атаки']
        risk_level_panic = "Высокий" if prob_panic > 0.6 else "Повышенный" if prob_panic > 0.3 else "Низкий"
        color_panic = "🔴" if prob_panic > 0.6 else "🟡" if prob_panic > 0.3 else "🟢"
        
        st.metric(
            label="Панические атаки", 
            value=f"{prob_panic:.1%}",
            delta=risk_level_panic,
            delta_color="inverse"
        )
        st.progress(prob_panic)
        st.caption(f"Уровень риска: {risk_level_panic} {color_panic}")
    
    st.markdown("---")
    
    # Рекомендации
    st.header("💡 Рекомендации")
    
    high_risk_problems = [problem for problem, risk in predictions.items() if risk > 0.6]
    medium_risk_problems = [problem for problem, risk in predictions.items() if 0.3 < risk <= 0.6]
    
    if high_risk_problems:
        st.error("### 🚨 Рекомендуется обратиться к специалистам")
        
        specialists = {
            'Депрессия': '• Психиатр или психотерапевт',
            'Тревожность': '• Психотерапевт, специализирующийся на тревожных расстройствах',
            'Панические атаки': '• Когнитивно-поведенческий терапевт'
        }
        
        for problem in high_risk_problems:
            if problem in specialists:
                st.write(specialists[problem])
        
        st.write("• Психолог учебного заведения")
        st.write("• Консультант по ментальному здоровью")
        
    elif medium_risk_problems:
        st.warning("### ⚠️ Профилактические меры")
        st.write("Рекомендуется проконсультироваться с психологом для профилактики")
        st.write("Обратите внимание на следующие аспекты:")
        
    else:
        st.success("### ✅ Ваше психологическое состояние в норме")
        st.write("Продолжайте заботиться о своем ментальном здоровье")
    
    # Общие рекомендации
    st.info("""
    ### 📋 Общие рекомендации для студентов
    
    **🎓 Учебный процесс:**
    - Сбалансируйте учебную нагрузку
    - Планируйте свое время с учетом отдыха
    - Не стремитесь к идеалу во всем
    
    **💤 Сон и отдых:**
    - Соблюдайте режим сна (7-9 часов)
    - Делайте регулярные перерывы во время подготовки
    - Найдите время для хобби и увлечений
    
    **🏃 Физическое здоровье:**
    - Регулярная физическая активность (30 минут в день)
    - Сбалансированное питание
    - Прогулки на свежем воздухе
    
    **👥 Социальная активность:**
    - Поддерживайте связи с друзьями и семьей
    - Участвуйте в студенческой жизни
    - Не стесняйтесь обращаться за помощью
    
    **🧘 Психологическое благополучие:**
    - Практикуйте техники релаксации
    - Развивайте навыки управления стрессом
    - Помните о важности ментального здоровья
    """)

# Полезная информация в sidebar
with st.sidebar:
    st.header("ℹ️ О приложении")
    
    st.markdown("""
    Это приложение помогает оценить ваше психологическое состояние на основе анализа данных студентов.
    
    **Как это работает:**
    - Модель анализирует ваши ответы
    - Сравнивает с данными других студентов
    - Дает оценку рисков и рекомендации
    
    **Важно помнить:**
    - Результаты являются прогнозом, а не диагнозом
    - При серьезных проблемах обращайтесь к специалистам
    - Регулярно заботьтесь о своем ментальном здоровье
    """)
    
    st.markdown("---")
    st.markdown("**📞 Телефоны поддержки:**")
    st.markdown("• Психологическая помощь: 8-800-2000-122")
    st.markdown("• Кризисная линия: 8-800-200-89-11")
    st.markdown("• МГППУ: 8-495-625-06-20")