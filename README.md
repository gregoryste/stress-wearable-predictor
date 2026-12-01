# Do pulso ao alerta

**Monitoramento de estresse com IoT e IA · Unisinos**

O que um minuto de sinais do pulso pode revelar? Este protótipo reproduz gravações reais da pulseira Empatica E4 como se o participante estivesse usando o dispositivo naquele momento. O sistema acompanha as leituras, classifica cada janela válida em **repouso, estresse ou diversão**, projeta a tendência do minuto seguinte e apresenta intervenções no painel. O participante pode registrar se a sugestão ajudou.

A proposta aproxima duas escalas de tempo: uma leitura por segundo para acompanhar o sinal e uma decisão por minuto para interpretar o conjunto. A comparação com o repouso individual e a confirmação de estresse em janelas consecutivas procuram reduzir alertas por oscilações isoladas. O uso é acadêmico, para demonstração de bem-estar.

## Executar a demonstração no Windows

Use Git, Docker Desktop em execução com contêineres Linux e Python 3.11 com o lançador `py`. Execute os comandos em **PowerShell**, na raiz do repositório. O modelo treinado acompanha o projeto em `modelos/`.

### 1. Preparar o projeto

```powershell
git clone https://github.com/gregoryste/stress-wearable-predictor.git
cd stress-wearable-predictor
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Se já tem um clone, abra sua pasta e use o arquivo `.env` existente. Para acompanhar a simulação, defina **`DASHBOARD_FONTE=mqtt`** no `.env`. O valor inicial `exemplo` serve para uma verificação rápida com duas temperaturas fictícias carregadas pelo banco.

### 2. Iniciar os seis serviços

```powershell
docker compose up -d --build --wait
docker compose ps
Invoke-RestMethod http://127.0.0.1:8000/saude
```

A resposta de saúde apresenta o status, a versão do modelo e o número de participantes calibrados. Abra o [painel](http://localhost:8501) ou a [documentação interativa da API](http://localhost:8000/docs). Em um banco novo, o painel em modo MQTT aguarda a primeira leitura.

### 3. Reproduzir a gravação do participante S2

Obtenha o conjunto [WESAD — Wearable Stress and Affect Detection](https://doi.org/10.24432/C57K5T), extraia o arquivo do participante e coloque-o em `data/WESAD/S2/S2.pkl`. As gravações são distribuídas separadamente do repositório.

Crie o ambiente do simulador e instale as dependências na primeira execução:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Inicie a reprodução no mesmo terminal:

```powershell
$participante = 'S2'
$pkl = Get-Item -LiteralPath ".\data\WESAD\$participante\$participante.pkl" -ErrorAction Stop
$env:WESAD_PKL_PATH = $pkl.FullName
$env:WEARABLE_USER = $participante
$env:SIM_SPEED = '1'
.\.venv\Scripts\python.exe -m simulador.simulador_mqtt
```

Confirme a mensagem **“Carregando WESAD”**. O simulador roda no Windows e lê as variáveis do processo. Defina-as nesse PowerShell, mesmo que já estejam documentadas no `.env`. O broker local atende em `localhost:1883`. Para reproduzir outro participante, altere `$participante` e use o arquivo correspondente. Para acelerar a demonstração, use, por exemplo, `SIM_SPEED=4`: cada lote continua representando um segundo de sinal.

### 4. Observar o resultado

Selecione **S2** no painel. A temperatura e o horário da última leitura se atualizam a cada consulta do painel (5 s). A predição avança após uma janela válida de **60 lotes**. Observe o estado atual, a previsão para o próximo minuto e o histórico de estresse. Se houver intervenção, use **“Isso ajudou?”** e recarregue a página para conferir o retorno salvo. O painel exibe os horários de Brasília.

Se o terminal informar **“Publicando exemplo”**, confira o caminho do arquivo: esse modo envia lotes pequenos que testam o MQTT, mas não completam as janelas do modelo. Para investigar uma janela descartada ou uma falha de conexão com a API, execute `docker compose logs --tail 30 janelas` em outro terminal.

**Encerrar:** pressione `Ctrl+C` no terminal do simulador e execute `docker compose stop`. O volume `historico` mantém leituras, predições e feedbacks para a próxima execução.

## Como os dados percorrem o sistema

| Etapa | Implementação | O que acontece com a leitura do S2 |
|---|---|---|
| Captura simulada | Python, Paho MQTT e WESAD | Lê um segundo de pulso óptico (64 amostras), atividade eletrodérmica (4), temperatura (4) e aceleração (32 triplas). |
| Entrega e histórico | Mosquitto, consumidor MQTT e TimescaleDB | Publica em `wearable/S2/sinais`. O consumidor assina `wearable/+/sinais` e grava o JSON em `demo.mensagens_mqtt`. |
| Processamento | Serviço `janelas` e módulo `shared/features.py` | Agrupa os lotes por participante e extrai dez características com o mesmo código do treino, incluindo frequência cardíaca, variabilidade e movimento. |
| Inferência | FastAPI e Random Forest | Recebe a janela em `POST /prever`, classifica o estado e projeta a tendência a partir das janelas recentes. O serviço de janelas salva as características e a resposta em `demo.predicoes`. |
| Visualização e ação | Streamlit | Mostra as séries temporais, destaca a intervenção e associa cada resposta à janela em `demo.feedback_intervencoes`. |

Os três componentes da disciplina aparecem no mesmo fluxo: **IoT** na publicação e assinatura das leituras, **engenharia de dados** no armazenamento e processamento incremental das séries temporais e **IA** na classificação. O relógio do simulador marca o instante da reprodução; o conteúdo dos sensores vem da gravação.

## Resultados e limites

Na avaliação do grupo com WESAD, o Random Forest com calibração pessoal atingiu **86,6% de acurácia e F1 macro de 0,819** na classificação de três estados. A avaliação separou os participantes entre treino e teste; para o participante avaliado, os primeiros cinco minutos de repouso serviram de referência pessoal. Essas métricas descrevem a classificação do minuto atual. A previsão do minuto seguinte usa a tendência das probabilidades recentes.

O desempenho depende do contexto. No teste externo com sessões de exercício, o modelo classificou 91% dos minutos de exercício como estresse. Esse resultado ilustra a dificuldade de distinguir esforço físico e estresse apenas pelos sinais do pulso. O relatório do grupo detalha a validação, os falsos alertas, a comparação entre modelos e os experimentos em bases externas.

[Relatório técnico da IA](resultados/relatorio_ia.md) · [Métricas](resultados/metricas.json) · [Matriz de confusão](resultados/matriz_confusao.png) · [Linha do tempo de S2](resultados/linha_do_tempo_S2.png)

## Verificação técnica

Para testar a API separadamente, envie o exemplo versionado:

```powershell
$janela = Get-Content -Raw -Encoding UTF8 .\contratos\exemplos\janela_features.json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/prever -ContentType 'application/json' -Body $janela
```

Para executar a suíte usada no GitHub Actions, com a venv preparada:

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -v
```

[Contratos da API](contratos/api.py) · [Testes automatizados](tests/) · [Workflow de CI](.github/workflows/ci.yml) · [Proposta](contexto/proposta.md) · [Divisão de tarefas da equipe](contexto/divisao-tarefas.md)
