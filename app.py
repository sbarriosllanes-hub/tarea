
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import os

# --- Configuración de la Página Streamlit ---
st.set_page_config(
    page_title='Eco-Ride Churn Prediction',
    page_icon='🚗',
    layout='centered' # o 'wide'
)

# --- Rutas de los Modelos (deben ser accesibles desde donde se ejecuta la app) ---
model_path = '/content/drive/MyDrive/ia/best_knn_model.pkl'
pipeline_path = '/content/drive/MyDrive/ia/pipeline_preproc.pkl'

# --- Cargar Modelo y Pipeline --- 
@st.cache_resource # Carga los recursos solo una vez para eficiencia
def load_resources(m_path, p_path):
    if not os.path.exists(m_path):
        st.error(f"❌ Error: Archivo del modelo no encontrado en: {m_path}")
        st.stop()
    if not os.path.exists(p_path):
        st.error(f"❌ Error: Archivo del pipeline no encontrado en: {p_path}")
        st.stop()
    try:
        model = joblib.load(m_path)
        pipeline = joblib.load(p_path)
        return model, pipeline
    except Exception as e:
        st.error(f"❌ Error al cargar el modelo o el pipeline: {e}")
        st.stop()

best_knn_model, pipeline_preproc = load_resources(model_path, pipeline_path)

# --- Título y Descripción de la Aplicación ---
st.title('🚗 Predicción de Riesgo de Abandono de Eco-Ride')
st.markdown("Bienvenido a la aplicación de predicción de Churn para clientes de Eco-Ride. Ingresa los detalles del cliente en la barra lateral izquierda para evaluar su riesgo de abandono.")
st.info('💡 **Instrucciones:** Usa los controles en la barra lateral para ajustar los parámetros del cliente. Luego, haz clic en "Predecir Churn" para obtener el resultado.')

# --- Controles de Entrada en la Barra Lateral ---
st.sidebar.header('⚙️ Parámetros del Cliente')

def user_input_features():
    monthly_usage = st.sidebar.slider('🚴🏻‍♂️ Viajes Mensuales', 0, 100, 15, help='Número promedio de viajes realizados por el cliente al mes.')
    avg_ride_cost = st.sidebar.slider('💰 Costo Promedio por Viaje ($)', 1.0, 100.0, 18.5, help='Costo promedio de cada viaje en dólares.')
    days_since_last_ride = st.sidebar.number_input('🗓️ Días Desde Último Viaje', 0, 365, 25, help='Número de días desde la última vez que el cliente utilizó el servicio.')
    support_tickets = st.sidebar.slider('📞 Tickets de Soporte', 0, 20, 2, help='Número de veces que el cliente ha contactado al soporte técnico.')
    
    subscription_type = st.sidebar.selectbox(
        '📝 Tipo de Suscripción',
        ('Basic', 'Premium', 'Pro', 'Trial'), # Ejemplo de categorías, ajusta según tu dataset
        help='El tipo de plan de suscripción que tiene el cliente.'
    )
    feedback_sentiment = st.sidebar.selectbox(
        '💬 Sentimiento de Feedback',
        ('Positive', 'Neutral', 'Negative', 'Very Positive', 'Very Negative'), # Ejemplo de categorías
        help='El sentimiento general expresado por el cliente en sus comentarios.'
    )

    # Crear un DataFrame con las características de entrada
    data = {
        'Monthly_Usage': monthly_usage,
        'Average_Ride_Cost': avg_ride_cost,
        'Days_Since_Last_Ride': days_since_last_ride,
        'Support_Tickets': support_tickets,
        'Subscription_Type': subscription_type,
        'Feedback_Sentiment': feedback_sentiment
    }
    features = pd.DataFrame(data, index=[0])
    return features

df_input = user_input_features()

st.subheader('📋 Características del Cliente Ingresadas')
st.write(df_input)

# --- Botón de Predicción y Lógica ---
predict_button = st.sidebar.button('🚀 Predecir Churn')
reset_button = st.sidebar.button('🔄 Reiniciar Valores')

if reset_button:
    st.experimental_rerun() # Reinicia la aplicación para volver a los valores por defecto

if predict_button:
    with st.spinner('Calculando predicción...'):
        try:
            # Aplicar el pipeline de preprocesamiento a los datos de entrada
            # El pipeline debe estar diseñado para manejar las características de entrada en bruto
            processed_input = pipeline_preproc.transform(df_input)
            
            # Realizar la predicción
            prediction = best_knn_model.predict(processed_input)
            prediction_proba = best_knn_model.predict_proba(processed_input)

            st.subheader('📊 Resultado de la Predicción')
            
            churn_status = 'Sí (Alto Riesgo de Abandono)' if prediction[0] == 1 else 'No (Bajo Riesgo de Abandono)'
            emoji = '🔴' if prediction[0] == 1 else '🟢'
            
            st.markdown(f"### {emoji} El cliente tiene un riesgo de abandono: **{churn_status}**")

            st.markdown('---')
            st.subheader('Probabilidades de Predicción')
            col1, col2 = st.columns(2)
            with col1:
                st.metric(label="Probabilidad de Abandono (Churn)", value=f"{prediction_proba[0][1]*100:.2f}%")
            with col2:
                st.metric(label="Probabilidad de No Abandono (No Churn)", value=f"{prediction_proba[0][0]*100:.2f}%")

            if prediction[0] == 1:
                st.warning("Considera implementar estrategias de retención para este cliente.")
            else:
                st.success("Este cliente parece estar satisfecho con el servicio.")

        except Exception as e:
            st.error(f"❌ ¡Ocurrió un error durante la predicción! Asegúrate de que las características de entrada coincidan con las esperadas por el pipeline y el modelo. Error: {e}")
            st.write("Detalles del error:", e)

# --- Footer ---
st.markdown("--- Jardar C. 2024 --- ")
