# 🩺 DermoScan — Classificação Avançada de Lesões Dermatológicas com Deep Learning

> ⚠️ **Nota:** Este repositório reflete uma versão de testes e desenvolvimento contínuo, não correspondendo ao projeto final homologado.

O **DermoScan** é um ecossistema de Inteligência Artificial focado no suporte à decisão clínica e triagem populacional de lesões cutâneas. Desenvolvido como projeto prático no âmbito da **Residência em IA do SiDi**, este repositório concentra a etapa de Machine Learning (ML) do ecossistema para fins de experimentação e validação.

Utilizando arquiteturas de redes neurais convolucionais (CNNs) de última geração e técnicas avançadas de Visão Computacional, o modelo analisa imagens dermatoscópicas para categorizar anomalias na pele em 7 diagnósticos possíveis, mitigando de forma agressiva o risco de falsos negativos na detecção do Melanoma.

---

## 🎯 Abordagem Médica & Proposta de Valor
Em aplicações de saúde pública e triagem móvel (*in-the-wild*), o custo de um **Falso Negativo** (não detectar um câncer maligno) é infinitamente superior ao de um Falso Positivo. 

Para alinhar este projeto com as diretrizes da ética médica, o pipeline foi calibrado através de **Ajuste de Limiar de Decisão (*Threshold Tuning*)**, reduzindo a tolerância para a suspeita de Melanoma para **15%**. 
* **Resultado:** O modelo alcançou **88% de Sensibilidade (Recall)** na detecção de Melanoma, atuando como um filtro altamente seguro e conservador que direciona preventivamente casos limítrofes para avaliação de um dermatologista.

---

## 🏗️ Arquitetura do Pipeline Técnico

O projeto foi construído em **PyTorch** e está estruturado de forma modular no notebook:

1. **Pré-processamento e Data Augmentation:** Normalização padrão ImageNet combinada com técnicas de rotação, inversão de eixos e adições de ruído/contraste para combater o desbalanceamento severo do dataset.
2. **Engenharia de Features via Deep Learning:** Implementação e ajuste fino (*Fine-Tuning*) de duas arquiteturas robustas para classificação multiclasse:
   * **ResNet18** (Modelo de Baseline).
   * **EfficientNet-B3** (Modelo Avançado através da biblioteca `timm`).
3. **Treinamento Balanceado:** Otimização com o algoritmo Adam e função de perda ponderada por frequência de classe (`CrossEntropyLoss` com *Class Weights*), garantindo que as classes raras (como o Dermatofibroma) fossem aprendidas pela rede.
4. **Auditoria Visual Convolucional (Grad-CAM):** Extração de mapas de ativação da última camada convolucional (`conv_head` da EfficientNet) para rastrear visualmente onde a rede neural focou a sua atenção, permitindo detectar interferências de ruídos (como pelos ou variações de flash).

---

## 📊 Resultados e Performance Comparativa

Após o treino e a calibração de segurança do limiar, a **EfficientNet-B3** consolidou-se como o modelo ideal de produção para o ecossistema DermoScan:

* **Acurácia Geral:** 73% (com o limiar conservador de 15%).
* **Macro F1-Score:** 0.66.
* **Recall do Melanoma:** **88%** (captura a grande maioria das lesões malignas do conjunto de teste).
* **Mapeamento de Classes Suportado:**
  * `akiec` — Queratose Actínica
  * `bcc` — Carcinoma Basocelular
  * `bkl` — Cerne Benigno
  * `df` — Dermatofibroma
  * `mel` — Melanoma 🚨
  * `nv` — Nevo Melanocítico
  * `vasc` — Lesão Vascular

---

## 🚀 Como Executar o Projeto

### 📋 Pré-requisitos
Certifique-se de ter as seguintes dependências instaladas no seu ambiente de execução:

```bash
pip install torch torchvision timm grad-cam pandas numpy matplotlib seaborn kagglehub scikit-learn pillow tqdm
Download da Versão Estável (Notebook + Pesos)
Para garantir que o sistema funcione exatamente como demonstrado, baixe os arquivos diretamente da nossa Seção de Releases:

Notebook do Projeto (.ipynb): Código fonte estruturado com os blocos de validação de 15% e scripts de teste interativos.

Pesos Treinados (.pth): O "cérebro" consolidado da EfficientNet-B3 (indispensável para rodar o modelo sem necessidade de re-treino).

💡 Nota de Execução: Após baixar ambos os arquivos, basta subir o notebook para o seu Google Colab e colocar o arquivo best_efficientnet.pth na pasta raiz do ambiente para começar a testar o DermoScan imediatamente!
