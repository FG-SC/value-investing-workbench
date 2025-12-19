# Value Investing Workbench

Dashboard interativo para analise de portfolios baseados em Value Investing com indicadores fundamentalistas.

## Indicadores Disponiveis

### Valor
- **GPA** - Gross Profitability to Assets (Novy-Marx, 2013)
- **BM** - Book-to-Market (Fama-French, 1992)
- **EY** - Earnings Yield (Greenblatt, 2006)
- **gROC** - Greenblatt Return on Capital (Greenblatt, 2006)

### Qualidade Financeira
- **F-Score** - Piotroski Financial Score (Piotroski, 2000)
- **Safety Score** - Baseado no O-Score de Ohlson (1980)
- **Accounting Quality** - Baseado no M-Score de Beneish (1999)

### Qualidade dos Lucros
- **Accrual Quality** - Baseado em Sloan (1996)
- **Cash Earnings Ratio** - FCO / Lucro Liquido

## Deploy no Streamlit Cloud

### 1. Criar repositorio no GitHub

```bash
# Inicializar git (se ainda nao foi feito)
git init

# Adicionar arquivos
git add .

# Commit inicial
git commit -m "Initial commit - Value Investing Workbench"

# Adicionar remote (substitua FG-SC pelo seu usuario)
git remote add origin https://github.com/FG-SC/value-investing-workbench.git

# Push
git branch -M main
git push -u origin main
```

### 2. Deploy no Streamlit Cloud

1. Acesse [share.streamlit.io](https://share.streamlit.io)
2. Faca login com sua conta GitHub
3. Clique em "New app"
4. Selecione:
   - **Repository**: `FG-SC/value-investing-workbench`
   - **Branch**: `main`
   - **Main file path**: `streamlit_app.py`
5. Clique em "Deploy!"

### 3. Estrutura de Arquivos Necessarios

```
project_tcc/
├── streamlit_app.py          # App principal (standalone)
├── requirements.txt          # Dependencias Python
├── .streamlit/
│   └── config.toml          # Configuracoes do Streamlit
├── pipeline/
│   └── output/
│       └── app_data.parquet  # Dados (~23MB)
└── README.md
```

## Execucao Local

### Versao Standalone (recomendada para producao)
```bash
streamlit run streamlit_app.py
```

### Versao com Backend (desenvolvimento)
```bash
# Terminal 1 - Backend
python backend/main.py

# Terminal 2 - Frontend
streamlit run app_carteiras.py --server.port 8510
```

## Limites do Tier Free (Streamlit Cloud)

- **RAM**: 1GB
- **Armazenamento**: Repositorio GitHub
- **Arquivos**: Maximo 100MB por arquivo
- **Sleep**: App dorme apos inatividade

## Tecnologias

- **Streamlit** - Frontend
- **Pandas/NumPy** - Processamento de dados
- **Plotly** - Visualizacoes
- **yfinance** - Dados de benchmarks (Ibovespa, S&P500, BTC)
- **SciPy** - Calculo de rankings

## Referencias Academicas

- Beneish, M.D. (1999). The Detection of Earnings Manipulation
- Fama, E.F. & French, K.R. (1992). The Cross-Section of Expected Stock Returns
- Greenblatt, J. (2006). The Little Book That Beats the Market
- Novy-Marx, R. (2013). The Other Side of Value
- Ohlson, J.A. (1980). Financial Ratios and the Probabilistic Prediction of Bankruptcy
- Piotroski, J.D. (2000). Value Investing: The Use of Historical Financial Statement Information
- Sloan, R.G. (1996). Do Stock Prices Fully Reflect Information in Accruals and Cash Flows
