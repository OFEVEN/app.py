import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import openpyxl
from io import BytesIO

# Configuración de la página de Streamlit
st.set_page_config(
    page_title="SAT - Optimización ROC Bivariada",
    page_icon="🌊",
    layout="wide"
)

# --- TÍTULO Y DESCRIPCIÓN ---
st.title("🌊 Visor de Calibración Hidrometeorológica para SAT")
st.markdown("""
Esta aplicación implementa un enfoque de **optimización bivariada en cascada basado en curvas ROC** para calibrar 
los umbrales críticos de un Sistema de Alerta Temprana (SAT), restringiendo el análisis al periodo estacional de lluvias (**Diciembre a Abril**).
""")

# --- BARRA LATERAL: CARGA DE DATOS Y PARÁMETROS ---
st.sidebar.header("1. Carga de Datos y Configuración")
uploaded_file = st.sidebar.file_saver = st.sidebar.file_uploader("Subir archivo Excel (.xlsx)", type=["xlsx"])

# Rangos de percentiles por defecto (modificables desde la interfaz)
st.sidebar.subheader("Parámetros de Búsqueda")
p_inicio, p_fin = st.sidebar.slider("Rango de Percentiles a evaluar", 50, 99, (50, 99), step=5)
percentiles_evaluar = list(range(p_inicio, p_fin + 1, 5))
if 99 not in percentiles_evaluar and p_fin == 99:
    percentiles_evaluar.extend([96, 97, 98, 99])
    percentiles_evaluar = sorted(list(set(percentiles_evaluar)))

if uploaded_file is not None:
    # Carga de datos
    df_raw = pd.read_excel(uploaded_file)
    df_raw.columns = [str(col).strip() for col in df_raw.columns]
    
    # Mapeo automático de columnas
    try:
        col_fecha = [c for c in df_raw.columns if c.lower() in ['fecha', 'date', 'tiempo']][0]
        col_caudal = [c for c in df_raw.columns if any(k in c.lower() for k in ['caudal', 'caudales', 'q', 'flow'])][0]
        col_pp = [c for c in df_raw.columns if any(k in c.lower() for k in ['pp', 'precipitacion', 'lluvia', 'rain', 'pr'])][0]
        col_inundacion = [c for c in df_raw.columns if any(k in c.lower() for k in ['inundación', 'inundacion', 'evento', 'flood'])][0]
        
        df = df_raw.rename(columns={col_fecha: 'Fecha', col_caudal: 'Caudal', col_pp: 'PP', col_inundacion: 'Inundacion'}).copy()
        df['Fecha'] = pd.to_datetime(df['Fecha'])
        df = df.sort_values('Fecha').reset_index(drop=True)
        df = df.dropna(subset=['Caudal', 'PP', 'Inundacion'])
        df['Inundacion'] = df['Inundacion'].astype(int)
        
        datos_listos = True
    except IndexError:
        st.error("❌ No se pudieron mapear automáticamente las columnas. Asegúrate de que tu Excel contenga los encabezados: Fecha, Caudal, PP e Inundacion.")
        datos_listos = False

    if datos_listos:
        # --- PROCESAMIENTO CIENTÍFICO (CASCADA ROC) ---
        
        # Calcular lluvia acumulada continua antes del recorte estacional
        for d in range(1, 6):
            df[f'PP_{d}d'] = df['PP'].rolling(window=d).sum()
        
        # Filtro estacional (Dic a Apr)
        df_estacional = df[df['Fecha'].dt.month.isin([12, 1, 2, 3, 4])].copy().reset_index(drop=True)
        eventos_reales_est = df_estacional['Inundacion'].values
        
        # FASE 1: ROC Lluvia
        resultados_lluvia = []
        for d in range(1, 6):
            lluvia_acumulada = df_estacional[f'PP_{d}d'].values
            lluvia_valida = lluvia_acumulada[~np.isnan(lluvia_acumulada)]
            
            for p in percentiles_evaluar:
                umbral_lluvia_mm = np.percentile(lluvia_valida, p)
                pred_lluvia = np.where(lluvia_acumulada >= umbral_lluvia_mm, 1, 0)
                
                tp = np.sum((pred_lluvia == 1) & (eventos_reales_est == 1))
                fp = np.sum((pred_lluvia == 1) & (eventos_reales_est == 0))
                fn = np.sum((pred_lluvia == 0) & (eventos_reales_est == 1))
                tn = np.sum((pred_lluvia == 0) & (eventos_reales_est == 0))
                
                tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
                prec = tp / (tp + fp) if (tp + fp) > 0 else 0
                f1 = 2 * (prec * tpr) / (prec + tpr) if (prec + tpr) > 0 else 0
                
                resultados_lluvia.append({
                    'Dias_d': d, 'Percentil_PP': f"P{p}", 'Umbral_PP_mm': umbral_lluvia_mm,
                    'Sensibilidad_TPR': tpr, 'Falsos_Positivos_FPR': fpr, 'Precision_PPV': prec, 'F1_Score': f1
                })
        df_roc_lluvia = pd.DataFrame(resultados_lluvia)
        opt_lluvia = df_roc_lluvia.sort_values(by='F1_Score', ascending=False).iloc[0]
        
        d_opt = int(opt_lluvia['Dias_d'])
        umbral_lluvia_opt = opt_lluvia['Umbral_PP_mm']
        
        # FASE 2: ROC Caudal
        resultados_caudal = []
        caudales_est = df_estacional['Caudal'].values
        for p_q in percentiles_evaluar:
            umbral_q_cand = np.percentile(caudales_est, p_q)
            pred_q = np.where(caudales_est >= umbral_q_cand, 1, 0)
            
            tp = np.sum((pred_q == 1) & (eventos_reales_est == 1))
            fp = np.sum((pred_q == 1) & (eventos_reales_est == 0))
            fn = np.sum((pred_q == 0) & (eventos_reales_est == 1))
            tn = np.sum((pred_q == 0) & (eventos_reales_est == 0))
            
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0
            f1 = 2 * (prec * tpr) / (prec + tpr) if (prec + tpr) > 0 else 0
            
            resultados_caudal.append({
                'Percentil_Caudal': f"P{p_q}", 'Umbral_Caudal_m3s': umbral_q_cand,
                'Sensibilidad_TPR': tpr, 'Falsos_Positivos_FPR': fpr, 'Precision_PPV': prec, 'F1_Score': f1
            })
        df_roc_caudal = pd.DataFrame(resultados_caudal)
        opt_caudal = df_roc_caudal.sort_values(by='F1_Score', ascending=False).iloc[0]
        umbral_q_optimo = opt_caudal['Umbral_Caudal_m3s']
        
        # FASE 3: MÉTRIAS BIVARIADAS ACUPLADAS
        lluvia_opt_est = df_estacional[f'PP_{d_opt}d'].values
        pred_bivariada = np.where((lluvia_opt_est >= umbral_lluvia_opt) & (caudales_est >= umbral_q_optimo), 1, 0)
        
        tp_bi = np.sum((pred_bivariada == 1) & (eventos_reales_est == 1))
        fp_bi = np.sum((pred_bivariada == 1) & (eventos_reales_est == 0))
        fn_bi = np.sum((pred_bivariada == 0) & (eventos_reales_est == 1))
        tn_bi = np.sum((pred_bivariada == 0) & (eventos_reales_est == 0))
        
        tpr_bi = tp_bi / (tp_bi + fn_bi) if (tp_bi + fn_bi) > 0 else 0
        fpr_bi = fp_bi / (fp_bi + tn_bi) if (fp_bi + tn_bi) > 0 else 0
        prec_bi = tp_bi / (tp_bi + fp_bi) if (tp_bi + fp_bi) > 0 else 0
        f1_bi = 2 * (prec_bi * tpr_bi) / (prec_bi + tpr_bi) if (prec_bi + tpr_bi) > 0 else 0
        acc_bi = (tp_bi + tn_bi) / len(eventos_reales_est)
        
        # --- PANEL DE MÉTRICAS (KPIs) ---
        st.subheader("🎯 Resumen de Umbrales Óptimos Calibrados (Bivariado)")
        kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
        kpi1.metric("Ventana Lluvia", f"{d_opt} días", f"{umbral_lluvia_opt:.1f} mm ({opt_lluvia['Percentil_PP']})")
        kpi2.metric("Umbral Caudal", f"{umbral_q_optimo:.1f} m³/s", opt_caudal['Percentil_Caudal'], delta_color="inverse")
        kpi3.metric("Sensibilidad (TPR)", f"{tpr_bi*100:.1f}%")
        kpi4.metric("Precisión (PPV)", f"{prec_bi*100:.1f}%")
        kpi5.metric("F1-Score Global", f"{f1_bi:.4f}")
        
        # --- TABLERO GRÁFICO ---
        st.subheader("📊 Tablero Hidrometeorológico de Validación")
        
        pestana1, pestana2 = st.tabs(["Análisis Espacio ROC", "Series Temporales e Hidrogramas"])
        
        with pestana1:
            col1, col2 = st.columns(2)
            with col1:
                # Gráfico A
                fig_a, ax_a = plt.subplots(figsize=(6, 5))
                df_roc_q_plot = df_roc_caudal.sort_values('Falsos_Positivos_FPR')
                df_roc_p_plot = df_roc_lluvia[df_roc_lluvia['Dias_d'] == d_opt].sort_values('Falsos_Positivos_FPR')
                
                ax_a.plot(df_roc_q_plot['Falsos_Positivos_FPR'], df_roc_q_plot['Sensibilidad_TPR'], '-o', color='steelblue', label='ROC Caudal (Indep.)')
                ax_a.plot(df_roc_p_plot['Falsos_Positivos_FPR'], df_roc_p_plot['Sensibilidad_TPR'], '-o', color='indianred', label=f'ROC Lluvia {d_opt}d (Indep.)')
                ax_a.plot(opt_caudal['Falsos_Positivos_FPR'], opt_caudal['Sensibilidad_TPR'], 'X', color='darkblue', markersize=10, label=f"Óptimo Q ({opt_caudal['Percentil_Caudal']})")
                ax_a.plot(opt_lluvia['Falsos_Positivos_FPR'], opt_lluvia['Sensibilidad_TPR'], 'X', color='darkred', markersize=10, label=f"Óptimo PP ({opt_lluvia['Percentil_PP']})")
                ax_a.plot(fpr_bi, tpr_bi, '*', color='indigo', markersize=14, label='Cruce Bivariado')
                ax_a.plot([0, 1], [0, 1], 'k--', alpha=0.3)
                ax_a.set_xlabel('Tasa de Falsos Positivos (FPR)')
                ax_a.set_ylabel('Tasa de Verdaderos Positivos (TPR)')
                ax_a.grid(True, linestyle=':', alpha=0.6)
                ax_a.legend(loc='lower right', fontsize=8)
                st.pyplot(fig_a)
                
            with col2:
                # Gráfico B
                fig_b, ax_b = plt.subplots(figsize=(6, 5))
                colores_d = {1: 'brown', 2: 'orange', 3: 'gold', 4: 'green', 5: 'dodgerblue'}
                for d in range(1, 6):
                    df_v = df_roc_lluvia[df_roc_lluvia['Dias_d'] == d].sort_values('Falsos_Positivos_FPR')
                    ax_b.plot(df_v['Falsos_Positivos_FPR'], df_v['Sensibilidad_TPR'], '-o', color=colores_d[d], label=f'Lluvia {d}d', alpha=0.6)
                ax_b.plot([0, 1], [0, 1], 'k--', alpha=0.3)
                ax_b.set_xlabel('Tasa de Falsos Positivos (FPR)')
                ax_b.grid(True, linestyle=':', alpha=0.6)
                ax_b.legend(loc='lower right', fontsize=8)
                st.pyplot(fig_b)

        with pestana2:
            # Gráfico C: Serie Lluvia
            fig_c, ax_c = plt.subplots(figsize=(12, 3.5))
            ax_c.plot(df_estacional['Fecha'], df_estacional[f'PP_{d_opt}d'], color='lightcoral', alpha=0.5, label=f'PP Acumulada {d_opt}d')
            df_alertas_pp = df_estacional[df_estacional[f'PP_{d_opt}d'] >= umbral_lluvia_opt]
            ax_c.scatter(df_alertas_pp['Fecha'], df_alertas_pp[f'PP_{d_opt}d'], color='darkred', s=12, label='Umbral Superado')
            ax_c.axhline(y=umbral_lluvia_opt, color='red', linestyle='--', label=f'Umbral Lluvia: {umbral_lluvia_opt:.1f} mm')
            ax_c.grid(True, linestyle=':', alpha=0.6)
            ax_c.legend(loc='upper left')
            st.pyplot(fig_c)
            
            # Gráfico D: Serie Caudal
            fig_d, ax_d = plt.subplots(figsize=(12, 3.5))
            ax_d.plot(df_estacional['Fecha'], df_estacional['Caudal'], color='skyblue', alpha=0.6, label='Caudal Diario')
            ax_d.scatter(df_estacional['Fecha'][df_estacional['Inundacion'] == 1], df_estacional['Caudal'][df_estacional['Inundacion'] == 1], color='red', s=30, label='Inundación Observada', zorder=3)
            ax_d.axhline(y=umbral_q_optimo, color='blue', linestyle='--', label=f'Umbral Caudal: {umbral_q_optimo:.1f} m³/s')
            ax_d.grid(True, linestyle=':', alpha=0.6)
            ax_d.legend(loc='upper left')
            st.pyplot(fig_d)

        # --- EXPORTAR REPORTES DESDE LA APP ---
        st.subheader("💾 Descargar Resultados")
        
        df_bi_resumen = pd.DataFrame([{
            'Filtro': 'Diciembre-Abril', 'Ventana_PP_d': d_opt, 'Umbral_PP_mm': umbral_lluvia_opt,
            'Umbral_Q_m3s': umbral_q_optimo, 'Sensibilidad_TPR': tpr_bi, 'Precision_PPV': prec_bi, 'F1_Score': f1_bi
        }])
        
        output = BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df_bi_resumen.to_excel(writer, index=False, sheet_name='Resumen_Bivariado')
            df_roc_lluvia.to_excel(writer, index=False, sheet_name='ROC_Lluvia_Completo')
            df_roc_caudal.to_excel(writer, index=False, sheet_name='ROC_Caudal_Completo')
        
        st.download_button(
            label="📥 Descargar Reporte Completo en Excel",
            data=output.getvalue(),
            file_name="Reporte_SAT_Streamlit.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
else:
    st.info("💡 Por favor, sube un archivo Excel con los datos hidrometeorológicos desde la barra lateral para renderizar el Dashboard.")