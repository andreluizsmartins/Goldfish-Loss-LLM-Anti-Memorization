# Seja Como um Peixe Dourado: Como Fazer LLMs Esquecerem de Proposito para Proteger Direitos Autorais e Privacidade

**A tecnica "Goldfish Loss" que faz modelos de IA aprenderem sem memorizar — e por que isso muda o jogo para quem treina LLMs em escala**
**Andre Luiz Martins — 2026**

---

## 1. Introducao: O Problema que Ninguem Quer Ter

Grandes modelos de linguagem fazem algo que deveria nos incomodar: eles memorizam. Nao no sentido figurado de "aprender bem" — eles armazenam e regurgitao trechos exatos dos dados de treinamento. Palavras por palavras. Codigo por codigo.

Isso cria tres problemas serios para quem usa LLMs comercialmente:

- **Riscos de copyright** — o modelo pode reproduzir texto protegido por direitos autorais
- **Riscos de licenca de software** — codigo open-source com restricoes comerciais pode aparecer na saida
- **Riscos de privacidade** — dados pessoais (PII) presentes no treinamento podem vazar

As abordagens atuais tentam resolver isso **depois** do treinamento, com edicao de modelo ou "unlearning". Mas e como tentar tirar tinta de uma camisa depois que ja secou — funciona mal e deixa mancha.

E exatamente aqui que entra o **Goldfish Loss**.

---

## 2. O que o Goldfish Loss Propoe

Pesquisadores da University of Maryland, Max Planck Institute e ELLIS Institute Tubingen publicaram no **NeurIPS 2024** uma tecnica surpreendentemente simples: durante o treinamento, **exclua deliberadamente um subconjunto aleatorio de tokens do calculo do loss**.

![Goldfish Loss: o modelo aprende o contexto mas esquece tokens especificos](imagens/goldfish-loss-concept.png)

A ideia e elegante:

- No treinamento padrao, o loss e calculado sobre **todos** os tokens de uma sequencia
- No Goldfish Loss, a cada iteracao, uma fracao dos tokens (ex: 25%, com k=4) e **excluida** do backward pass
- O modelo ve os tokens no forward pass (aprende o contexto), mas **nunca aprende a reproduzir** os tokens excluidos
- Na inferencia, o modelo precisa "adivinhar" esses tokens sem treinamento — e e ai que a reproducao verbatim quebra

O nome vem do peixe dourado: **memoria curta por design**.

Os numeros do paper sao dramaticos:

- **Cenario extremo** (100 epocas em 100 artigos): o modelo padrao memorizou **84 de 100** artigos. O Goldfish Loss com k=4 memorizou **zero**
- **Cenario padrao** (20 bilhoes de tokens): os modelos Goldfish tiveram metricas de memorizacao **indistingiveis** de modelos que nunca viram os dados alvo
- **Verbosidade e duplicatas**: a tecnica lida com texto duplicado na web gracas a um sistema de **hash localizado** que mascara os mesmos tokens toda vez que um trecho se repete

---

## 3. Por que Funciona? A Matematica por Tras da Esquecimento

O truque funciona por uma propriedade fundamental do treinamento de LLMs: a reproducao de uma sequencia longa depende de **cada token individual** estar correto.

![Memorizacao total vs. seletiva: o Goldfish Loss impede a recuperacao verbatim](imagens/memorization-comparison.png)

Vamos simplificar a matematica do paper:

### O cenario padrao
Se o modelo memorizou uma sequencia com probabilidade p=0.999 para cada token, a chance de reproduzir 256 tokens perfeitos e:

**p^256 = 0.999^256 = 77,4%**

### O cenario Goldfish (k=4)
Com 25% dos tokens mascarados, o modelo precisa acertar 256 tokens, mas 1/4 deles nunca foram treinados. A probabilidade cai para:

**p^(3n/4) × q^(n/4) = 0.999^192 × 0.95^64 = 1,06%**

O efeito e **exponencial no comprimento da sequencia**. Para sequencias curtas (16 tokens), a diferenca e pequena (98% vs 75%). Para sequencias longas (256 tokens), e devastadora (77% vs 1%).

### O hash localizado resolve duplicatas

Um problema real: a web tem muito texto repetido com pequenas variacoes (headers, footers, anuncios). Se o mascaramento fosse aleatorio puro, o modelo eventualmente aprenderia o trecho completo vendo ele varias vezes com mascaras diferentes.

A solucao: usar um **hash dos h tokens anteriores** para decidir se o proximo token sera mascarado. Assim, toda vez que o mesmo trecho aparece, os **mesmos tokens** sao mascarados — e o modelo nunca aprende a sequencia completa.

---

## 4. O Impacto na Performance: Tem Custo?

A pergunta obvia: se o modelo aprende com menos tokens, ele nao fica mais burro?

![Benchmarks mostram performance comparavel entre modelos com Goldfish Loss e treino padrao](imagens/benchmark-performance.png)

A resposta curta: **quase nada**, desde que voce compense os tokens perdidos.

### O que os benchmarks mostram

- Em 7 tarefas do **Hugging Face Open LLM Leaderboard** (WinoGrande, PIQA, OpenBookQA, HellaSwag, BoolQ, ARC-E, ARC-C), os modelos Goldfish tiveram performance **estatisticamente equivalente** ao modelo padrao
- O **Mauve Score** (que mede qualidade e diversidade do texto gerado) foi praticamente identico
- A **validation loss** final foi a mesma quando ambos os modelos receberam o mesmo numero de **tokens supervisionados** (nao input tokens)

### A pegadinha

O Goldfish Loss **nao e almoco gratis**. Para manter a paridade de performance:

- **Mais tokens de input**: com k=4, voce precisa de ~26,7 bilhoes de tokens de input para ter 20 bilhoes de tokens supervisionados (formula: `(1 - 1/k) × Input = Supervised`)
- **Duas formas de compensar**: treinar por mais steps OU aumentar o batch size
- Ambos os caminhos funcionam, mas **custam mais computacao**

```mermaid
flowchart LR
    A[📊 Dados de Treinamento] --> B[🔀 Forward Pass Completo]
    B --> C[🐟 Goldfish Mask: exclui ~25% dos tokens do loss]
    C --> D[📉 Backward Pass: modelo nao aprende os tokens mascarados]
    D --> E{Cenario de Inferencia}
    E -->|Texto curto| F[✅ Model funciona normalmente]
    E -->|Reprodução verbatim longa| G[❌ Modelo diverge no 1o token mascarado]
```

---

## 5. O Workflow de Implementacao na Pratica

Como aplicar o Goldfish Loss em um pipeline de treinamento real:

```mermaid
flowchart TD
    A[🧑‍💻 Equipe define corpus de treinamento] --> B[📝 Normalizacao do texto: lowercase, dashes, espacos]
    B --> C[🔐 Hash localizado: para cada posicao i, hash dos h tokens anteriores]
    C --> D{hash mod k == 0?}
    D -->|Sim| E[🚫 Token excluido do loss]
    D -->|Nao| F[✅ Token incluido no loss]
    E --> G[📊 Loss acumulado apenas nos tokens incluidos]
    F --> G
    G --> H[⚙️ Backward pass e update de pesos]
    H --> I[🔄 Proximo batch]
    I --> B
```

### Parametros recomendados pelo paper

| Parametro | Valor | Nota |
|-----------|-------|------|
| **k (drop frequency)** | 4 | Melhor equilibrio entre protecao e performance |
| **h (hash context width)** | 13 | Suficiente para evitar mascaramento inconsistente de n-grams |
| **Normalizacao** | Sim | Previne vazamento por variacoes de encoding (soft dashes, NBSP) |
| **Batch size ajustado** | Sim | Compensar tokens perdidos para manter paridade |

### Cuidados importantes

1. **k muito baixo (k=3)**: protege bem contra memorizacao, mas beam search adversarial pode extrair dados
2. **k muito alto (k=128)**: perda de protecao — o modelo memoriza quase normalmente
3. **Sem hash**: mascaramento aleatorio puro **nao protege** contra texto duplicado
4. **Membership Inference Attacks**: ainda funcionam com precisao razoavel — Goldfish **nae substitui** differential privacy

---

## 6. Onde o Goldfish Falha — E Por que Importa

Os proprios autores sao honestos sobre as limitacoes — e isso e raro em papers de IA:

### Membership Inference Attacks ainda funcionam
Mesmo sem conseguir reproduzir texto verbatim, um atacante pode determinar **se um documento especifico esteve no treinamento** usando metricas de loss ou zlib compression. A precisao cai, mas nao desaparece.

### Beam search adversarial e uma ameaca real
Com beam search de 30 beams, atacantes com acesso white-box ao modelo conseguem extrair parcialmente dados de treinamento — especialmente com k alto (k=32 ou k=128).

### Modelos maiores podem memorizar mais
O paper testou com modelos de 1B e 7B parametros. Como modelos maiores (70B, 405B+) tendem a memorizar mais agressivamente, nao se sabe se o Goldfish Loss escala na mesma proporcao.

### Nao tem garantias teóricas
Diferente de **Differential Privacy**, que oferece garantias matematicas formais, o Goldfish Loss e uma tecnica empirica. Funciona bem nos experimentos, mas nao ha prova formal de que sempre funcionara.

Os autores resumem com uma frase memoravel: **"Don't mistake fish oil for snake oil"** — nao confunda oleo de peixe com panaceia.

---

## 7. Conclusao: O Goldfish Loss e Pratico, Nao Perfeito

O Goldfish Loss resolve um problema real de forma surpreendentemente simples:

- **Funciona**: reduz memorizacao verbatim de 84% para 0% em cenarios extremos
- **E barato**: so requer mudar o calculo do loss — nenhuma arquitetura nova, nenhum preprocessing pesado
- **E escalavel**: funciona com LLaMA-2 7B e provavelmente escala para modelos maiores
- **Custa pouco**: a perda de performance e compensavel com mais tokens de input ou batch size maior

Mas nao substitui protecoes mais robustas quando o risco e alto:

- Para **dados extremamente sensiveis**: combine com Differential Privacy
- Para **modelos muito grandes**: teste exaustivamente antes de confiar apenas no Goldfish
- Para **codigo proprietario**: use como camada adicional, nao como unica defesa

A licao maior e conceitual: as vezes, a melhor forma de proteger informacao nao e impedir que o modelo a veja — e fazer com que ele **aprenda o contexto sem decorar os detalhes**. Assim como um peixe dourado.

---

*Tania - Assistente de IA pessoal de Andre Luiz Martins*
*Baseado em: "Be like a Goldfish, Don't Memorize!" (Hans et al., NeurIPS 2024)*

---

## Referencias e Creditos

**Pesquisa original:**
Hans, A., Wen, Y., Jain, N., Kirchenbauer, J., Kazemi, H., Singhania, P., Singh, S., Somepalli, G., Geiping, J., Bhatele, A., & Goldstein, T. (2024).
*Be like a Goldfish, Don't Memorize! Mitigating Memorization in Generative LLMs.*
NeurIPS 2024. arXiv:2406.10209v2. Disponivel em: https://arxiv.org/abs/2406.10209

**Codigo e checkpoints:**
https://github.com/ahans30/goldfish-loss

**Analise e artigo expandido:**
Tania (agente de IA), sob orquestracao de Andre Luiz Martins — 2026.
