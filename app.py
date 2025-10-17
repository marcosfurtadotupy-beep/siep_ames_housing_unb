import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import statsmodels.api as sm
from statsmodels.formula.api import ols
from scipy.stats import shapiro, levene, kruskal
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os # Adicionado para verificação de arquivo

# ==============================================================================
# Configuração da Página e Funções Auxiliares
# ==============================================================================

# AVISO: A barra lateral do Streamlit é fixa à esquerda por padrão.
# Não há uma opção nativa para movê-la para a direita.
st.set_page_config(
    page_title="Análise Imobiliária - Ames Housing",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- INJEÇÃO DE CSS PARA O NOVO TEMA CLARO E COM ALTO CONTRASTE ---
custom_css = """
<style>
    /* Fundo principal e da barra lateral */
    .stApp {
        background-color: #F0F2F6;
    }
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
    }

    /* --- CORREÇÕES DE CONTRASTE --- */
    /* Cor de texto padrão para um cinza bem escuro (quase preto) */
    body, p, .st-emotion-cache-1y4p8pa, .st-emotion-cache-16txtl3 {
        color: #111827;
    }

    /* Garante que o texto dentro das caixas coloridas também seja escuro */
    .st-emotion-cache-1wivap2 p, .st-emotion-cache-l99vhe p, .st-emotion-cache-p5msec p {
        color: #111827 !important;
    }

    /* Cores dos títulos: Títulos principais (h1) em preto, subtítulos (h2, h3) em azul */
    [data-testid="stAppViewContainer"] h1, [data-testid="stSidebar"] h1 {
        color: #111827 !important;
    }
    h2, h3 {
        color: #1E3A8A; /* Azul Escuro */
    }
    
    /* Cards de métricas */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border-left: 5px solid #F59E0B; /* Âmbar/Dourado */
        border-radius: 8px;
        padding: 1rem;
    }
    /* Valor e rótulo da métrica mais escuros */
    [data-testid="stMetricValue"] {
        color: #1E3A8A;
    }
    [data-testid="stMetricLabel"] {
        color: #374151;
    }
    /* --- FIM DAS CORREÇÕES DE CONTRASTE --- */
    
    /* Informações do autor na barra lateral */
    [data-testid="stSidebar"] .st-emotion-cache-1wivap2 {
        background-color: #E0E7FF; /* Azul Lavanda claro */
        border-left: 4px solid #4338CA; /* Azul Indigo */
    }

    /* Fundos das Caixas de informação, aviso e sucesso */
    .st-emotion-cache-1wivap2 { /* st.info */
         background-color: #DBEAFE;
    }
    .st-emotion-cache-l99vhe { /* st.warning */
         background-color: #FEF3C7;
    }
     .st-emotion-cache-p5msec { /* st.success */
         background-color: #D1FAE5;
    }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)


# Cache para otimizar o carregamento de dados
@st.cache_data
def carregar_e_limpar_dados(caminho_arquivo):
    """
    Carrega os dados do arquivo CSV, corrige os nomes das colunas e trata valores ausentes.
    """
    try:
        df = pd.read_csv(caminho_arquivo)
        # Corrige nomes de colunas com espaços (ex: 'Overall Qual' -> 'Overall_Qual')
        df.columns = df.columns.str.replace(' ', '_').str.replace('/', '_')

        # Tratamento simples de valores ausentes
        for col in df.select_dtypes(include=np.number).columns:
            df[col].fillna(df[col].median(), inplace=True)
        for col in df.select_dtypes(include='object').columns:
            df[col].fillna(df[col].mode()[0], inplace=True)
        return df
    except Exception as e:
        st.error(f"Erro ao carregar o arquivo: {e}")
        return None

def formatar_p_valor(p_valor):
    """Formata o p-valor para exibição, destacando a significância."""
    if p_valor < 0.001:
        return "< 0.001 (Estatisticamente Significativo)"
    elif p_valor < 0.05:
        return f"{p_valor:.3f} (Estatisticamente Significativo)"
    else:
        return f"{p_valor:.3f} (Não Significativo)"

# ==============================================================================
# Barra Lateral (Sidebar)
# ==============================================================================

with st.sidebar:
    st.title("Painel de Controle 📊")
    st.info(
        """
        **Autor:** Marcos Furtado Cordeiro Tubynambá\n
        **ID:** 231013449\n
        **Tarefa:** Bônus de Inovação - Tarefa 2
        """
    )

    st.header("1. Carregar Dados")
    
    # --- LÓGICA DE CARREGAMENTO AUTOMÁTICO ---
    # Tenta carregar o arquivo local primeiro. Se não encontrar, mostra o uploader.
    df_global = None
    caminho_local = "AmesHousing.csv"

    if os.path.exists(caminho_local):
        df_global = carregar_e_limpar_dados(caminho_local)
        st.success("Arquivo 'AmesHousing.csv' carregado da pasta do projeto!")
    else:
        st.info("Arquivo local 'AmesHousing.csv' não encontrado. Use o botão abaixo para carregar.")
        arquivo_carregado = st.file_uploader(
            "Faça o upload do arquivo AmesHousing.csv", type=["csv"]
        )
        if arquivo_carregado:
            df_global = carregar_e_limpar_dados(arquivo_carregado)

    st.header("2. Navegação")
    secao = st.radio(
        "Selecione uma seção para visualizar:",
        [
            "🏠 Visão Geral e Dados",
            "📊 Análise ANOVA Dinâmica",
            "📈 Análise de Regressão Linear",
        ],
        captions=[
            "Explore o dataset interativamente.",
            "Compare preços entre grupos.",
            "Construa modelos preditivos.",
        ],
    )

# ==============================================================================
# Estrutura Principal do Dashboard
# ==============================================================================

st.title("Dashboard Interativo de Análise Imobiliária 🏘️")
st.markdown("Análise do dataset **Ames Housing** para extração de insights sobre precificação de imóveis.")

if df_global is None:
    st.warning("⬅️ Por favor, faça o upload do arquivo `AmesHousing.csv` na barra lateral para começar.")
else:
    # --- Seção 1: Visão Geral e Dados ---
    if secao == "🏠 Visão Geral e Dados":
        st.header("Visão Geral do Conjunto de Dados")
        st.markdown("Explore o dataset, visualize estatísticas descritivas e a distribuição dos preços de venda.")

        # Métricas principais
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Nº de Imóveis", f"{df_global.shape[0]:,}")
        col2.metric("Nº de Variáveis", f"{df_global.shape[1]}")
        col3.metric("Preço Médio", f"US$ {df_global['SalePrice'].mean():,.0f}")
        col4.metric("Preço Mediano", f"US$ {df_global['SalePrice'].median():,.0f}")

        # Visualização da distribuição do preço
        st.subheader("Distribuição do Preço de Venda (SalePrice)")
        fig = px.histogram(
            df_global,
            x="SalePrice",
            nbins=100,
            title="Distribuição dos Preços de Venda dos Imóveis",
            labels={"SalePrice": "Preço de Venda (US$)"},
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)
        st.info("A distribuição dos preços é assimétrica à direita, o que sugere que transformações (como log) podem ser úteis para a modelagem.")

        # Tabela de dados interativa
        st.subheader("Explore os Dados Brutos")
        st.dataframe(df_global, use_container_width=True, height=400)

    # --- Seção 2: Análise ANOVA ---
    elif secao == "📊 Análise ANOVA Dinâmica":
        st.header("Análise de Variância (ANOVA) Interativa")
        st.markdown(
            "Selecione uma **variável categórica** para comparar as médias do `SalePrice` entre seus diferentes grupos."
        )

        # Seleção de variável categórica (com poucas categorias para uma boa visualização)
        variaveis_categoricas = [
            col for col in df_global.select_dtypes(include='object').columns
            if df_global[col].nunique() < 20 and df_global[col].nunique() > 1
        ]
        # Adicionando variáveis numéricas ordinais
        variaveis_categoricas.extend(['Overall_Qual', 'Overall_Cond', 'Full_Bath', 'Bedroom_AbvGr'])
        variavel_anova = st.selectbox(
            "Selecione a variável categórica para a análise:",
            sorted(variaveis_categoricas),
            index=variaveis_categoricas.index('Overall_Qual')
        )

        st.subheader(f"Análise: `SalePrice` vs. `{variavel_anova}`")

        col1, col2 = st.columns([2, 1])

        with col1:
            # Gráfico Boxplot
            fig_anova = px.box(
                df_global,
                x=variavel_anova,
                y="SalePrice",
                title=f"Boxplot do Preço de Venda por {variavel_anova}",
                labels={"SalePrice": "Preço de Venda (US$)", variavel_anova: variavel_anova},
                template="plotly_white",
                color=variavel_anova
            )
            st.plotly_chart(fig_anova, use_container_width=True)

        with col2:
            # Tabela de resumo
            st.write("Estatísticas por Grupo:")
            resumo_grupos = df_global.groupby(variavel_anova)['SalePrice'].agg(['count', 'mean', 'median', 'std']).sort_values(by="mean", ascending=False)
            st.dataframe(resumo_grupos.style.format({
                'mean': 'US$ {:,.0f}',
                'median': 'US$ {:,.0f}',
                'std': 'US$ {:,.0f}'
            }))

        st.subheader("Resultados e Diagnósticos do Teste Estatístico")
        grupos = [df_global['SalePrice'][df_global[variavel_anova] == g] for g in df_global[variavel_anova].unique()]
        
        # Verificação dos pressupostos
        try:
            # Teste de Normalidade (Shapiro-Wilk) - usando resíduos do modelo
            modelo_ols_anova = ols(f'SalePrice ~ C({variavel_anova})', data=df_global).fit()
            stat_shapiro, p_shapiro = shapiro(modelo_ols_anova.resid)

            # Teste de Homocedasticidade (Levene)
            stat_levene, p_levene = levene(*grupos)
        except ValueError as e:
            p_shapiro, p_levene = 0, 0 # Evita erro com amostras pequenas
            st.error(f"Não foi possível realizar o teste de pressupostos: {e}")

        # Teste ANOVA ou Kruskal-Wallis
        if p_shapiro < 0.05 or p_levene < 0.05:
            st.warning("Os pressupostos de normalidade ou homocedasticidade não foram atendidos. Utilizando o teste não-paramétrico de Kruskal-Wallis.")
            stat_teste, p_teste = kruskal(*grupos)
            nome_teste = "Kruskal-Wallis"
        else:
            st.success("Pressupostos atendidos. Utilizando o teste ANOVA.")
            modelo_anova = sm.stats.anova_lm(modelo_ols_anova, typ=2)
            p_teste = modelo_anova['PR(>F)'][0]
            nome_teste = "ANOVA"
        
        col_res1, col_res2 = st.columns(2)
        with col_res1:
            st.metric(f"P-valor do Teste {nome_teste}", f"{p_teste:.4f}")
            st.markdown(f"**Interpretação:**")
            if p_teste < 0.05:
                st.success(f"O resultado é **estatisticamente significativo**. Existem diferenças nos preços médios de venda entre os diferentes grupos de `{variavel_anova}`.")
            else:
                st.error(f"O resultado **não é estatisticamente significativo**. Não há evidências de diferenças nos preços médios entre os grupos de `{variavel_anova}`.")
        with col_res2:
            st.markdown(f"**Diagnóstico de Pressupostos:**")
            st.info(f"Normalidade dos Resíduos (Shapiro-Wilk): {formatar_p_valor(p_shapiro)}")
            st.info(f"Homocedasticidade (Levene): {formatar_p_valor(p_levene)}")


    # --- Seção 3: Regressão Linear ---
    elif secao == "📈 Análise de Regressão Linear":
        st.header("Modelagem Preditiva com Regressão Linear")
        st.markdown(
            "Selecione as **variáveis preditoras** para construir um modelo que estime o `SalePrice`."
        )

        # Seleção de variáveis
        variaveis_numericas = df_global.select_dtypes(include=np.number).columns.tolist()
        variaveis_numericas.remove('SalePrice')
        # AJUSTE: Aumentado o limite de 20 para 30 para garantir que 'Neighborhood' seja incluída
        variaveis_categoricas_reg = [col for col in df_global.select_dtypes(include='object').columns if df_global[col].nunique() < 30]

        with st.expander("Clique aqui para selecionar as variáveis do modelo"):
            preditoras_num = st.multiselect(
                "Selecione as variáveis numéricas:",
                sorted(variaveis_numericas),
                default=['Gr_Liv_Area', 'Overall_Qual', 'Year_Built', 'Total_Bsmt_SF']
            )

            # AJUSTE: Lógica robusta para garantir que os valores padrão existam nas opções
            opcoes_categoricas = sorted(variaveis_categoricas_reg)
            valores_padrao = ['Central_Air', 'Neighborhood']
            # Filtra a lista de padrões para garantir que todos os itens existam nas opções
            valores_padrao_validos = [v for v in valores_padrao if v in opcoes_categoricas]

            preditoras_cat = st.multiselect(
                "Selecione as variáveis categóricas:",
                opcoes_categoricas,
                default=valores_padrao_validos
            )

        if not preditoras_num and not preditoras_cat:
            st.warning("Por favor, selecione pelo menos uma variável preditora.")
        else:
            # Preparação dos dados para o modelo
            preditoras = preditoras_num + preditoras_cat
            X = df_global[preditoras]
            y = df_global['SalePrice']

            # Transformação logarítmica (opcional)
            transformar_log = st.checkbox("Aplicar transformação logarítmica em 'SalePrice' e 'Gr_Liv_Area' (Recomendado)", value=True)
            if transformar_log:
                y = np.log(y)
                if 'Gr_Liv_Area' in X.columns:
                    X['Gr_Liv_Area'] = np.log(X['Gr_Liv_Area'])

            # Criação de dummies
            if preditoras_cat:
                X = pd.get_dummies(X, columns=preditoras_cat, drop_first=True, dtype=int)

            X = sm.add_constant(X, has_constant='add')

            # Construção do modelo
            modelo_reg = sm.OLS(y, X).fit()

            st.subheader("Resultados do Modelo de Regressão")
            
            # Métricas de desempenho
            col_met1, col_met2, col_met3 = st.columns(3)
            col_met1.metric("R² Ajustado", f"{modelo_reg.rsquared_adj:.3f}")
            
            # Métricas na escala original
            y_pred = modelo_reg.predict(X)
            if transformar_log:
                y_pred = np.exp(y_pred)
                y_real = np.exp(y)
            else:
                y_real = y
            
            rmse = np.sqrt(mean_squared_error(y_real, y_pred))
            mae = mean_absolute_error(y_real, y_pred)
            col_met2.metric("RMSE (Erro Médio)", f"US$ {rmse:,.0f}")
            col_met3.metric("MAE (Erro Absoluto)", f"US$ {mae:,.0f}")

            # Interpretação do R²
            st.info(f"O modelo explica **{modelo_reg.rsquared_adj*100:.1f}%** da variabilidade no preço de venda.")

            # Sumário do Modelo
            with st.expander("Clique para ver o sumário técnico completo do modelo"):
                st.text(str(modelo_reg.summary()))

            st.subheader("Diagnóstico de Pressupostos do Modelo")
            
            # Cálculo dos pressupostos
            residuos = modelo_reg.resid
            stat_shapiro_reg, p_shapiro_reg = shapiro(residuos)
            
            # VIF
            X_vif = X.drop('const', axis=1)
            vif_df = pd.DataFrame()
            vif_df["feature"] = X_vif.columns
            vif_df["VIF"] = [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])]
            max_vif = vif_df['VIF'].max()

            col_diag1, col_diag2 = st.columns(2)
            with col_diag1:
                st.metric("Normalidade dos Resíduos (Shapiro-Wilk)", f"{p_shapiro_reg:.3f}", "P-valor")
                if p_shapiro_reg < 0.05:
                    st.warning("Os resíduos não parecem seguir uma distribuição normal.")
                else:
                    st.success("Os resíduos parecem seguir uma distribuição normal.")

            with col_diag2:
                st.metric("Multicolinearidade (VIF Máximo)", f"{max_vif:.2f}")
                if max_vif >= 5:
                    st.warning("Há um sinal de multicolinearidade moderada a alta entre as variáveis preditoras.")
                else:
                    st.success("Não há sinais de multicolinearidade problemática.")

st.sidebar.markdown("---")
st.sidebar.markdown(
    "Desenvolvido para a disciplina de Sistemas de Informação - UnB."
)