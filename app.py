import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
st.set_page_config(page_title="Estrés Financiero ENSAFI 2023", page_icon="📊", layout="wide")

# =============================================================================
# CARGA DE DATOS
# =============================================================================
@st.cache_data
def cargar_datos():
    df = pd.read_csv("datos_procesados.csv")
    df['Genero'] = pd.Categorical(df['Genero'], categories=['Hombre','Mujer'])
    df['Academia'] = pd.Categorical(df['Academia'], categories=['No Universitario','Universitario'])
    df['Vulnerabilidad'] = pd.Categorical(
        df['Vulnerabilidad'], categories=['No Vulnerable','Vulnerable No Pobre','Pobreza Alta'], ordered=True
    )
    df['Rango_Estres'] = pd.Categorical(
        df['Rango_Estres'],
        categories=['Sin estrés financiero','Estrés bajo','Estrés moderado','Estrés alto','Estrés muy alto / crítico'],
        ordered=True
    )
    return df

df_total = cargar_datos()

# =============================================================================
# FILTROS GLOBALES (SIDEBAR)
# =============================================================================
st.sidebar.header("🎛️ Filtros dinámicos")

filtro_genero = st.sidebar.multiselect("Género:", options=df_total['Genero'].cat.categories, default=list(df_total['Genero'].cat.categories))
filtro_vuln   = st.sidebar.multiselect("Vulnerabilidad:", options=df_total['Vulnerabilidad'].cat.categories, default=list(df_total['Vulnerabilidad'].cat.categories))
filtro_acad   = st.sidebar.multiselect("Nivel educativo:", options=df_total['Academia'].cat.categories, default=list(df_total['Academia'].cat.categories))
filtro_estres = st.sidebar.multiselect("Rango de estrés:", options=df_total['Rango_Estres'].cat.categories, default=list(df_total['Rango_Estres'].cat.categories))

df_filtro = df_total[
    df_total['Genero'].isin(filtro_genero) &
    df_total['Vulnerabilidad'].isin(filtro_vuln) &
    df_total['Academia'].isin(filtro_acad) &
    df_total['Rango_Estres'].isin(filtro_estres)
].copy().reset_index(drop=True)

# =============================================================================
# PESTAÑAS
# =============================================================================
tab_summary, tab_intro, tab_t2, tab_t1, tab_t3, tab_t4, tab_t5, tab_conclusiones = st.tabs([
    "💡 Executive Summary",
    "🏠 Inicio",
    "📊 Vista filtrada",
    "📋 Composición",
    "📈 Regresión OLS",
    "💰 Problemas Financieros",
    "🔍 Zooms Interseccionales",
    "🎯 Conclusiones y Acción"
])

# =============================================================================
# PESTAÑA 0: EXECUTIVE SUMMARY
# =============================================================================
with tab_summary:
    st.title("💡 Executive Summary")
    st.subheader("Hallazgos clave para tomadores de decisiones")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Encuestados", f"{len(df_total):,}", "ENSAFI 2023")
    col2.metric("Estrés Promedio", f"{df_total['score'].mean():.2f}", "de 0 a 4")
    col3.metric("Mujeres reportan", "MENOS estrés", "β = -0.150***", delta_color="inverse")
    col4.metric("Pobreza alta eleva", "MÁS estrés", "β = +0.160***")

    st.divider()

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("### 🚨 El Problema")
        st.info("""
        **El 42% de los mexicanos vive en pobreza alta** y el estrés financiero 
        afecta la productividad académica y laboral. Las instituciones financieras 
        y educativas carecen de segmentación precisa para diseñar intervenciones.
        """)

    with c2:
        st.markdown("### 🔍 El Hallazgo")
        st.success("""
        **Paradoja de género:** Las mujeres reportan MENOS estrés financiero 
        (-0.15 pts) a pesar de mayores niveles de vulnerabilidad material. 
        Los **hombres universitarios en pobreza alta** son el grupo de máximo 
        riesgo (estrés = 2.20/4.0, 85% sin ahorro).
        """)

    with c3:
        st.markdown("### 🎯 La Acción")
        st.warning("""
        1. **Priorizar** programas de educación financiera para hombres 18-29 años
        2. **Diseñar** productos de ahorro flexible para universitarios vulnerables  
        3. **Investigar** los mecanismos de resiliencia femenina para replicarlos
        """)

    st.divider()

    st.markdown("### 📊 Impacto de los factores principales (interactivo)")

    coef_data = pd.DataFrame({
        'Factor': ['Mujer', 'Universitario', 'Vulnerable No Pobre', 'Pobreza Alta'],
        'Beta': [-0.150, 0.095, -0.060, 0.160],
        'Efecto': ['Reduce', 'Aumenta', 'Reduce', 'Aumenta'],
        'Color': ['#3498db', '#e74c3c', '#3498db', '#e74c3c']
    })

    fig_summary = go.Figure()
    for _, row in coef_data.iterrows():
        fig_summary.add_trace(go.Bar(
            name=row['Factor'],
            x=[row['Factor']],
            y=[row['Beta']],
            marker_color=row['Color'],
            text=f"{row['Beta']:+.3f}",
            textposition='outside',
            hovertemplate=f"<b>{row['Factor']}</b><br>" +
                         f"Coeficiente: {row['Beta']:+.3f}<br>" +
                         f"Efecto: {row['Efecto']} estrés<extra></extra>"
        ))

    fig_summary.update_layout(
        title="Coeficientes estandarizados del modelo OLS",
        yaxis_title="Impacto en nivel de estrés (Beta)",
        xaxis_title="",
        showlegend=False,
        height=400,
        template="plotly_white",
        yaxis=dict(range=[-0.2, 0.2], zeroline=True, zerolinewidth=2, zerolinecolor='black')
    )

    st.plotly_chart(fig_summary, use_container_width=True)

    st.caption("""
    **Nota metodológica:** Modelo OLS con R² = 0.028. Todos los coeficientes 
    significativos al p < 0.001. Datos: ENSAFI 2023, n = 20,448.
    """)

# =============================================================================
# 1. INICIO — CORREGIDO: reset_index(drop=True) en df_filtro
# =============================================================================
with tab_intro:
    st.title("Efectos opuestos de la pobreza material y el género femenino")
    st.subheader("sobre el estrés financiero en universitarios mexicanos")
    st.markdown("**Proyecto final — Fundamentos de Análisis de Datos**  |  Datos: ENSAFI 2023 (INEGI/CONDUSEF)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total encuestados", f"{len(df_total):,}")
    c2.metric("Universitarios", f"{(df_total['Academia']=='Universitario').sum():,}")
    c3.metric("Mujeres", f"{(df_total['Genero']=='Mujer').sum():,}")
    c4.metric("Estrés promedio (global)", f"{df_total['score'].mean():.2f}")

    st.divider()
    st.subheader("Distribución de la muestra filtrada")

    col_a, col_b = st.columns(2)
    with col_a:
        gen = df_filtro['Genero'].value_counts().reset_index()
        gen.columns = ['Género','Cantidad']
        fig_pie = px.pie(gen, values='Cantidad', names='Género', hole=0.4,
                         color='Género', color_discrete_map={'Hombre':'#3498db','Mujer':'#e74c3c'})
        fig_pie.update_traces(textinfo='percent+label')
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        vul = df_filtro['Vulnerabilidad'].value_counts().sort_index().reset_index()
        vul.columns = ['Vulnerabilidad','Cantidad']
        fig_bar = px.bar(vul, x='Vulnerabilidad', y='Cantidad', color='Vulnerabilidad',
                         color_discrete_map={'No Vulnerable':'#2ecc71','Vulnerable No Pobre':'#f39c12','Pobreza Alta':'#e74c3c'},
                         text='Cantidad')
        fig_bar.update_traces(textposition='outside')
        fig_bar.update_layout(showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Nivel de estrés financiero por grupo (filtrado)")
    grupos_list = []
    for nombre, mask in [
        ('Total General', pd.Series([True]*len(df_filtro))),
        ('No Universitario', df_filtro['Academia']=='No Universitario'),
        ('Universitario', df_filtro['Academia']=='Universitario'),
        ('Hombre', df_filtro['Genero']=='Hombre'),
        ('Mujer', df_filtro['Genero']=='Mujer'),
        ('No Vulnerable', df_filtro['Vulnerabilidad']=='No Vulnerable'),
        ('Vulnerable No Pobre', df_filtro['Vulnerabilidad']=='Vulnerable No Pobre'),
        ('Pobreza Alta', df_filtro['Vulnerabilidad']=='Pobreza Alta'),
    ]:
        sub = df_filtro[mask]['Rango_Estres'].value_counts().reset_index()
        sub.columns = ['Rango_Estres','Frecuencia']
        sub['Grupo'] = nombre
        grupos_list.append(sub)
    if grupos_list:
        df_grp = pd.concat(grupos_list, ignore_index=True)
        fig_grp = px.bar(df_grp, x='Rango_Estres', y='Frecuencia', color='Grupo',
                         barmode='group', color_discrete_sequence=px.colors.qualitative.Set1,
                         text='Frecuencia')
        fig_grp.update_traces(textposition='outside')
        st.plotly_chart(fig_grp, use_container_width=True)

# =============================================================================
# 2. VISTA FILTRADA
# =============================================================================
with tab_t2:
    st.header("📊 Vista filtrada de la muestra")
    st.write(f"Registros tras aplicar filtros: **{len(df_filtro):,}**")
    st.dataframe(df_filtro, use_container_width=True)

    c1, c2 = st.columns(2)
    c1.metric("Estrés promedio (filtrado)", f"{df_filtro['score'].mean():.3f}")
    c2.metric("Universitarios (filtrado)", f"{(df_filtro['Academia']=='Universitario').sum():,}")

# =============================================================================
# 3. COMPOSICIÓN
# =============================================================================
with tab_t1:
    st.header("📋 Composición Sociodemográfica")

    total_n = len(df_filtro)
    t1_rows = [{'Grupo':'Total (filtrado)','n':total_n,'%':100.0}]
    for cat in df_filtro['Academia'].cat.categories:
        n = (df_filtro['Academia']==cat).sum()
        if n>0: t1_rows.append({'Grupo':cat,'n':n,'%':round(n/total_n*100,2)})
    for cat in df_filtro['Genero'].cat.categories:
        n = (df_filtro['Genero']==cat).sum()
        if n>0: t1_rows.append({'Grupo':cat,'n':n,'%':round(n/total_n*100,2)})
    for cat in df_filtro['Vulnerabilidad'].cat.categories:
        n = (df_filtro['Vulnerabilidad']==cat).sum()
        if n>0: t1_rows.append({'Grupo':cat,'n':n,'%':round(n/total_n*100,2)})

    st.subheader("Tabla 1: Distribución de la muestra filtrada")
    st.dataframe(pd.DataFrame(t1_rows), use_container_width=True, hide_index=True)

    st.subheader("Tabla 2: Rangos de estrés por grupo")
    grupos_list = []
    def add_group(subset, nombre):
        temp = subset[['Rango_Estres']].copy()
        temp['Grupo'] = nombre
        return temp

    for nombre, mask in [
        ('Total General', pd.Series([True]*len(df_filtro))),
        ('No Universitario', df_filtro['Academia']=='No Universitario'),
        ('Universitario', df_filtro['Academia']=='Universitario'),
        ('Hombre', df_filtro['Genero']=='Hombre'),
        ('Mujer', df_filtro['Genero']=='Mujer'),
        ('No Vulnerable', df_filtro['Vulnerabilidad']=='No Vulnerable'),
        ('Vulnerable No Pobre', df_filtro['Vulnerabilidad']=='Vulnerable No Pobre'),
        ('Pobreza Alta', df_filtro['Vulnerabilidad']=='Pobreza Alta'),
    ]:
        grupos_list.append(add_group(df_filtro[mask], nombre))

    df_grupos = pd.concat(grupos_list, ignore_index=True)
    tabla2 = pd.crosstab(df_grupos['Grupo'], df_grupos['Rango_Estres'])
    orden = ['Total General','No Universitario','Universitario','Hombre','Mujer',
             'No Vulnerable','Vulnerable No Pobre','Pobreza Alta']
    tabla2 = tabla2.reindex([o for o in orden if o in tabla2.index])

    st.dataframe(tabla2, use_container_width=True)

    st.subheader("🌡 Mapa de calor interactivo")
    fig_hm = px.imshow(tabla2.values,
                       x=list(tabla2.columns),
                       y=list(tabla2.index),
                       text_auto=True,
                       color_continuous_scale='YlOrRd',
                       aspect="auto",
                       title="Frecuencias cruzadas: Grupo × Rango de estrés")
    st.plotly_chart(fig_hm, use_container_width=True)

# =============================================================================
# 4. REGRESIÓN OLS — CON INTERVALOS DE CONFIANZA
# =============================================================================
with tab_t3:
    st.header("📈 Regresión OLS — Impacto y Significancia")

    if len(df_filtro) > 10:
        df_reg = df_filtro.copy()
        df_reg['Academia_Univ']    = (df_reg['Academia']=='Universitario').astype(int)
        df_reg['Genero_Mujer']     = (df_reg['Genero']=='Mujer').astype(int)
        df_reg['Vuln_PobrezaAlta'] = (df_reg['Vulnerabilidad']=='Pobreza Alta').astype(int)
        df_reg['Vuln_Vulnerable']  = (df_reg['Vulnerabilidad']=='Vulnerable No Pobre').astype(int)

        X = df_reg[['Academia_Univ','Genero_Mujer','Vuln_PobrezaAlta','Vuln_Vulnerable']]
        X = sm.add_constant(X)
        y = df_reg['score']
        modelo = sm.OLS(y, X).fit()

        ic = modelo.conf_int()
        resultados = pd.DataFrame({
            'Término': ['(Intercepto)','Academia=Universitario','Género=Mujer',
                        'Vulnerabilidad=Pobreza Alta','Vulnerabilidad=Vulnerable No Pobre'],
            'Beta (estimate)': modelo.params.values,
            'Error estándar': modelo.bse.values,
            't': modelo.tvalues.values,
            'p-value': modelo.pvalues.values,
            'IC_inf': [np.nan] + list(ic.iloc[1:, 0]),
            'IC_sup': [np.nan] + list(ic.iloc[1:, 1])
        })
        resultados['Signif.'] = resultados['p-value'].apply(
            lambda p: '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))
        )

        st.subheader("Tabla 3: Coeficientes de regresión")
        st.dataframe(resultados, use_container_width=True, hide_index=True)
        st.metric("R² del modelo", f"{modelo.rsquared:.4f}")

        # --- GRÁFICO CON INTERVALOS DE CONFIANZA (PLOTLY) ---
        st.subheader("Gráfico de impacto con intervalos de confianza (95%)")

        sig_plot = resultados[(resultados['Término']!='(Intercepto)')].copy()
        sig_plot['Factor'] = sig_plot['Término'].str.replace('Academia=|Género=|Vulnerabilidad=','', regex=True)
        sig_plot['Color'] = sig_plot['Beta (estimate)'].apply(lambda x: '#3498db' if x < 0 else '#e74c3c')

        fig_coef = go.Figure()

        for _, row in sig_plot.iterrows():
            fig_coef.add_trace(go.Scatter(
                x=[row['IC_inf'], row['IC_sup']],
                y=[row['Factor'], row['Factor']],
                mode='lines',
                line=dict(color='gray', width=2),
                showlegend=False,
                hoverinfo='skip'
            ))
            fig_coef.add_trace(go.Scatter(
                x=[row['Beta (estimate)']],
                y=[row['Factor']],
                mode='markers',
                marker=dict(size=12, color=row['Color']),
                name=row['Factor'],
                hovertemplate=f"<b>{row['Factor']}</b><br>" +
                             f"Beta: {row['Beta (estimate)']:.3f}<br>" +
                             f"IC 95%: [{row['IC_inf']:.3f}, {row['IC_sup']:.3f}]<br>" +
                             f"p-value: {row['p-value']:.2e}<extra></extra>"
            ))

        fig_coef.update_layout(
            title="Coeficientes Beta con intervalos de confianza del 95%",
            xaxis_title="Coeficiente Beta",
            yaxis_title="",
            height=400,
            template="plotly_white",
            xaxis=dict(zeroline=True, zerolinewidth=2, zerolinecolor='black'),
            showlegend=False
        )

        st.plotly_chart(fig_coef, use_container_width=True)

        st.markdown("""
        <div style='display: flex; gap: 20px; align-items: center; justify-content: center; margin-top: -10px;'>
            <div><span style='color: #3498db; font-size: 20px;'>●</span> Reduce estrés</div>
            <div><span style='color: #e74c3c; font-size: 20px;'>●</span> Aumenta estrés</div>
        </div>
        """, unsafe_allow_html=True)

        st.caption("""
        **Interpretación:** Los puntos representan el coeficiente Beta (impacto en puntos de estrés, escala 0-4). 
        Las líneas grises son los intervalos de confianza del 95%. Si el intervalo cruza el cero, el efecto no es estadísticamente significativo.
        """)
    else:
        st.warning("Muestra filtrada demasiado pequeña para regresión OLS.")

# =============================================================================
# 5. PROBLEMAS FINANCIEROS
# =============================================================================
with tab_t4:
    st.header("💰 Problemas Financieros Reales")

    mask_sig = (
        (df_filtro['Genero']=='Mujer') |
        (df_filtro['Academia']=='Universitario') |
        (df_filtro['Vulnerabilidad']=='Pobreza Alta')
    )
    df_prob = df_filtro[mask_sig].copy()

    if not df_prob.empty:
        tabla4 = df_prob.groupby(['Vulnerabilidad','Academia','Genero'], observed=True).agg(
            Casos=('score','count'),
            Estres_Promedio=('score','mean'),
            Pct_Sin_Ahorro=('Sin_Ahorro', lambda x: x.mean()*100 if x.notna().any() else np.nan),
            Pct_Imprevistos=('Incapacidad_Imprevistos', lambda x: x.mean()*100 if x.notna().any() else np.nan)
        ).reset_index()
        tabla4 = tabla4[tabla4['Casos']>0].sort_values('Estres_Promedio', ascending=False)

        st.subheader("Tabla 4: Falta de ahorro e incapacidad ante imprevistos")
        st.dataframe(tabla4, use_container_width=True, hide_index=True)

        st.subheader("📊 Comparación visual interactiva")
        df_melt = tabla4.melt(
            id_vars=['Vulnerabilidad','Genero'],
            value_vars=['Pct_Sin_Ahorro','Pct_Imprevistos'],
            var_name='Problema', value_name='Porcentaje'
        )
        df_melt['Problema'] = df_melt['Problema'].map({'Pct_Sin_Ahorro':'Sin Ahorro','Pct_Imprevistos':'Imprevistos'})
        df_melt['Porcentaje_Texto'] = df_melt['Porcentaje'].round(1).astype(str) + '%'

        fig_prob = px.bar(df_melt, x='Vulnerabilidad', y='Porcentaje', color='Problema',
                          barmode='group', facet_col='Genero',
                          color_discrete_map={'Sin Ahorro':'#e74c3c','Imprevistos':'#f39c12'},
                          text='Porcentaje_Texto',
                          title="Problemas financieros por vulnerabilidad y género")
        fig_prob.update_traces(textposition='outside')
        fig_prob.update_layout(xaxis_title="Vulnerabilidad", yaxis_title="Porcentaje (%)")
        st.plotly_chart(fig_prob, use_container_width=True)
    else:
        st.info("No hay registros significativos con los filtros actuales.")

# =============================================================================
# 6. ZOOMS INTERSECCIONALES
# =============================================================================
with tab_t5:
    st.header("🔍 Análisis Interseccional (Zooms)")

    def safe_anova(df_subset, group_cols):
        if len(df_subset)==0: return None, None
        grupos = [g['score'].dropna().values for _,g in df_subset.groupby(group_cols, observed=True)]
        grupos = [g for g in grupos if len(g)>0]
        if len(grupos)<2: return None, None
        return stats.f_oneway(*grupos)

    # --- 5.1 Zoom Mujer ---
    st.subheader("5.1 Mujer: Estrés promedio por vulnerabilidad y academia")
    mujer_df = df_filtro[df_filtro['Genero']=='Mujer']
    if not mujer_df.empty:
        mz = mujer_df.groupby(['Academia','Vulnerabilidad'], observed=True).agg(
            n=('score','count'), Estres_Promedio=('score','mean'), Estres_Std=('score','std')
        ).reset_index()
        st.dataframe(mz, use_container_width=True, hide_index=True)

        f,p = safe_anova(mujer_df, ['Academia','Vulnerabilidad'])
        if f is not None:
            st.write(f"**ANOVA:** F = {f:.3f}, p = {p:.2e}")
            mujer_df['grupo_tukey'] = mujer_df['Academia'].astype(str)+' + '+mujer_df['Vulnerabilidad'].astype(str)
            tukey = pairwise_tukeyhsd(mujer_df['score'], mujer_df['grupo_tukey'])
            with st.expander("🔽 Ver prueba Tukey HSD — Mujer"):
                st.text(str(tukey))

        mz['Texto'] = mz['Estres_Promedio'].round(2).astype(str)

        fig_z1 = px.bar(mz, x='Vulnerabilidad', y='Estres_Promedio', color='Academia',
                        error_y='Estres_Std', barmode='group',
                        text='Texto',
                        title="Mujer: Estrés promedio por vulnerabilidad y academia",
                        labels={'Estres_Promedio':'Estrés promedio','Vulnerabilidad':'Vulnerabilidad'})
        fig_z1.update_traces(textposition='outside')
        st.plotly_chart(fig_z1, use_container_width=True)
    else:
        st.info("No hay mujeres en el filtro actual.")

    # --- 5.2 Zoom Universitario ---
    st.subheader("5.2 Universitario: Estrés promedio por vulnerabilidad y género")
    univ_df = df_filtro[df_filtro['Academia']=='Universitario']
    if not univ_df.empty:
        uz = univ_df.groupby(['Genero','Vulnerabilidad'], observed=True).agg(
            n=('score','count'), Estres_Promedio=('score','mean'), Estres_Std=('score','std')
        ).reset_index()
        st.dataframe(uz, use_container_width=True, hide_index=True)

        f,p = safe_anova(univ_df, ['Genero','Vulnerabilidad'])
        if f is not None:
            st.write(f"**ANOVA:** F = {f:.3f}, p = {p:.2e}")
            univ_df['grupo_tukey'] = univ_df['Genero'].astype(str)+' + '+univ_df['Vulnerabilidad'].astype(str)
            tukey = pairwise_tukeyhsd(univ_df['score'], univ_df['grupo_tukey'])
            with st.expander("🔽 Ver prueba Tukey HSD — Universitario"):
                st.text(str(tukey))

        uz['Texto'] = uz['Estres_Promedio'].round(2).astype(str)

        fig_z2 = px.bar(uz, x='Vulnerabilidad', y='Estres_Promedio', color='Genero',
                        error_y='Estres_Std', barmode='group',
                        text='Texto',
                        title="Universitarios: Estrés promedio por vulnerabilidad y género",
                        labels={'Estres_Promedio':'Estrés promedio'})
        fig_z2.update_traces(textposition='outside')
        st.plotly_chart(fig_z2, use_container_width=True)
    else:
        st.info("No hay universitarios en el filtro actual.")

    # --- 5.3 Zoom Pobreza Alta ---
    st.subheader("5.3 Pobreza Alta: Estrés promedio por género y academia")
    pob_df = df_filtro[df_filtro['Vulnerabilidad']=='Pobreza Alta']
    if not pob_df.empty:
        pz = pob_df.groupby(['Genero','Academia'], observed=True).agg(
            n=('score','count'), Estres_Promedio=('score','mean'), Estres_Std=('score','std')
        ).reset_index()
        st.dataframe(pz, use_container_width=True, hide_index=True)

        f,p = safe_anova(pob_df, ['Genero','Academia'])
        if f is not None:
            st.write(f"**ANOVA:** F = {f:.3f}, p = {p:.2e}")
            pob_df['grupo_tukey'] = pob_df['Genero'].astype(str)+' + '+pob_df['Academia'].astype(str)
            tukey = pairwise_tukeyhsd(pob_df['score'], pob_df['grupo_tukey'])
            with st.expander("🔽 Ver prueba Tukey HSD — Pobreza Alta"):
                st.text(str(tukey))

        pz['Texto'] = pz['Estres_Promedio'].round(2).astype(str)

        fig_z3 = px.bar(pz, x='Academia', y='Estres_Promedio', color='Genero',
                        error_y='Estres_Std', barmode='group',
                        text='Texto',
                        title="Pobreza Alta: Estrés promedio por género y academia",
                        labels={'Estres_Promedio':'Estrés promedio','Academia':'Condición académica'})
        fig_z3.update_traces(textposition='outside')
        st.plotly_chart(fig_z3, use_container_width=True)
    else:
        st.info("No hay registros en Pobreza Alta con el filtro actual.")

# =============================================================================
# 7. CONCLUSIONES Y ACCIÓN
# =============================================================================
with tab_conclusiones:
    st.title("🎯 Conclusiones y Recomendaciones de Acción")
    st.subheader("Traduciendo datos en decisiones")

    st.markdown("""
    A continuación, las recomendaciones estratégicas derivadas **estrictamente** 
    de los hallazgos del dashboard y el modelo de regresión.
    """)

    st.header("📌 Hallazgos Clave")

    hallazgos = [
        {
            "titulo": "1. La pobreza material es el factor de riesgo más fuerte",
            "dato": "β = +0.160***",
            "evidencia": "Las personas en pobreza alta tienen un nivel de estrés 0.16 puntos mayor (escala 0-4), independientemente de género o educación.",
            "accion": "🎯 **Acción:** Las políticas de inclusión financiera deben priorizar el componente material (vivienda, bienes) antes que la educación financiera pura."
        },
        {
            "titulo": "2. Paradoja de género: las mujeres son más resilientes financieramente",
            "dato": "β = -0.150***",
            "evidencia": "Aunque las mujeres tienen mayor vulnerabilidad material, reportan significativamente menos estrés financiero. Posible explicación: mayor experiencia en gestión doméstica de recursos.",
            "accion": "🎯 **Acción:** Investigar y documentar las prácticas de gestión financiera femenina para diseñar programas de mentoría entre pares."
        },
        {
            "titulo": "3. Ser universitario NO protege del estrés financiero",
            "dato": "β = +0.095***",
            "evidencia": "Los universitarios tienen MÁS estrés que los no universitarios, probablemente por deudas educativas y expectativas de ingreso no cumplidas.",
            "accion": "🎯 **Acción:** Las universidades deben ofrecer asesoría financiera integral (no solo becas) que incluya manejo de deuda y presupuesto."
        },
        {
            "titulo": "4. El grupo de máximo riesgo está identificado",
            "dato": "Estrés = 2.20/4.0",
            "evidencia": "Hombres + Universitarios + Pobreza Alta: estrés promedio 2.20, 85% sin ahorro, 17% incapaces de enfrentar imprevistos.",
            "accion": "🎯 **Acción:** Diseñar un programa piloto de 'resiliencia financiera masculina' dirigido a este segmento, con productos de ahorro de micro-montos y alertas de gasto."
        }
    ]

    for h in hallazgos:
        with st.expander(f"**{h['titulo']}** | *{h['dato']}*"):
            st.markdown(f"**Evidencia:** {h['evidencia']}")
            st.success(h['accion'])

    st.divider()

    st.header("📊 Matriz de Prioridad de Intervención")

    matriz_data = pd.DataFrame({
        'Segmento': [
            'Hombre + Univ. + Pobreza Alta',
            'Hombre + No Univ. + Pobreza Alta', 
            'Mujer + Univ. + Pobreza Alta',
            'Hombre + Univ. + Vulnerable'
        ],
        'Estrés_Promedio': [2.20, 2.15, 2.06, 2.04],
        'Tamaño_Grupo': [178, 3931, 180, 84],
        'Prioridad': ['🔴 CRÍTICA', '🟠 ALTA', '🟡 MEDIA', '🟡 MEDIA']
    })

    fig_matriz = px.scatter(
        matriz_data,
        x='Tamaño_Grupo',
        y='Estrés_Promedio',
        size='Tamaño_Grupo',
        color='Prioridad',
        text='Segmento',
        color_discrete_map={
            '🔴 CRÍTICA': '#e74c3c',
            '🟠 ALTA': '#e67e22',
            '🟡 MEDIA': '#f1c40f'
        },
        height=450
    )
    fig_matriz.update_traces(textposition='top center')
    fig_matriz.update_layout(
        xaxis_title="Tamaño del grupo (n)",
        yaxis_title="Nivel de estrés promedio",
        template="plotly_white"
    )

    st.plotly_chart(fig_matriz, use_container_width=True)

    st.info("""
    **💡 Para el tomador de decisiones:** Aunque el grupo crítico es pequeño (n=178), 
    representa un caso de estudio ideal para un programa piloto. El grupo de alta prioridad 
    (n=3,931) ofrece el mayor impacto poblacional.
    """)

    st.divider()

    st.header("🚀 Próximos Pasos Sugeridos")

    pasos = """
    | Paso | Acción | Responsable sugerido | Plazo |
    |------|--------|---------------------|-------|
    | 1 | Validar hallazgos con focus groups de hombres universitarios | Equipo de investigación | 2 semanas |
    | 2 | Diseñar producto de ahorro micro-montos para universitarios | Área de productos financieros | 1 mes |
    | 3 | Pilotar programa de mentoría financiera entre pares (mujeres → hombres) | Área de inclusión financiera | 2 meses |
    | 4 | Establecer convenio con universidades para asesoría financiera | Relaciones institucionales | 3 meses |
    """
    st.markdown(pasos)

    st.caption("""
    **Metodología:** Análisis de regresión lineal múltiple (OLS) sobre ENSAFI 2023, 
    n=20,448. Significancia: *** p<0.001. Modelo controlado por género, educación y vulnerabilidad material.
    """)
