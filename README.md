# Seja Como um Peixe Dourado: Como Fazer LLMs Esquecerem de Propósito para Proteger Direitos Autorais e Privacidade

**A técnica "Goldfish Loss" que faz modelos de IA aprenderem sem memorizar — e por que isso muda o jogo para quem treina LLMs em escala**
**André Luiz Martins — 2026**

---

## 1. Introdução: O Problema que Ninguém Quer Ter

Grandes modelos de linguagem fazem algo que deveria nos incomodar: eles memorizam. Não no sentido figurado de "aprender bem" — eles armazenam e regurgitam trechos exatos dos dados de treinamento. Palavras por palavras. Código por código.

Isso cria três problemas sérios para quem usa LLMs comercialmente:

- **Riscos de copyright** — o modelo pode reproduzir texto protegido por direitos autorais
- **Riscos de licença de software** — código open-source com restrições comerciais pode aparecer na saída
- **Riscos de privacidade** — dados pessoais (PII) presentes no treinamento podem vazar

As abordagens atuais tentam resolver isso **depois** do treinamento, com edição de modelo ou "unlearning". Mas é como tentar tirar tinta de uma camisa depois que já secou — funciona mal e deixa mancha.

É exatamente aqui que entra o **Goldfish Loss**.

---

## 2. O que o Goldfish Loss Propõe

Pesquisadores da University of Maryland, Max Planck Institute e ELLIS Institute Tübingen publicaram no **NeurIPS 2024** uma técnica surpreendentemente simples: durante o treinamento, **exclua deliberadamente um subconjunto aleatório de tokens do cálculo do loss**.

![Goldfish Loss: o modelo aprende o contexto mas esquece tokens específicos](imagens/goldfish-loss-concept.png)

A ideia é elegante:

- No treinamento padrão, o loss é calculado sobre **todos** os tokens de uma sequência
- No Goldfish Loss, a cada iteração, uma fração dos tokens (ex: 25%, com k=4) é **excluída** do backward pass
- O modelo vê os tokens no forward pass (aprende o contexto), mas **nunca aprende a reproduzir** os tokens excluídos
- Na inferência, o modelo precisa "adivinhar" esses tokens sem treinamento — e é aí que a reprodução verbatim quebra

O nome vem do peixe dourado: **memória curta por design**.

Os números do paper são dramáticos:

- **Cenário extremo** (100 épocas em 100 artigos): o modelo padrão memorizou **84 de 100** artigos. O Goldfish Loss com k=4 memorizou **zero**
- **Cenário padrão** (20 bilhões de tokens): os modelos Goldfish tiveram métricas de memorização **indistinguíveis** de modelos que nunca viram os dados alvo
- **Verbosidade e duplicatas**: a técnica lida com texto duplicado na web graças a um sistema de **hash localizado** que mascara os mesmos tokens toda vez que um trecho se repete

---

## 3. Por que Funciona? A Matemática por Trás do Esquecimento

O truque funciona por uma propriedade fundamental do treinamento de LLMs: a reprodução de uma sequência longa depende de **cada token individual** estar correto.

![Memorização total vs. seletiva: o Goldfish Loss impede a recuperação verbatim](imagens/memorization-comparison.png)

Vamos simplificar a matemática do paper:

### O cenário padrão
Se o modelo memorizou uma sequência com probabilidade p=0.999 para cada token, a chance de reproduzir 256 tokens perfeitos é:

**p^256 = 0.999^256 = 77,4%**

### O cenário Goldfish (k=4)
Com 25% dos tokens mascarados, o modelo precisa acertar 256 tokens, mas 1/4 deles nunca foram treinados. A probabilidade cai para:

**p^(3n/4) × q^(n/4) = 0.999^192 × 0.95^64 = 1,06%**

O efeito é **exponencial no comprimento da sequência**. Para sequências curtas (16 tokens), a diferença é pequena (98% vs 75%). Para sequências longas (256 tokens), é devastadora (77% vs 1%).

### O hash localizado resolve duplicatas

Um problema real: a web tem muito texto repetido com pequenas variações (headers, footers, anúncios). Se o mascaramento fosse aleatório puro, o modelo eventualmente aprenderia o trecho completo vendo ele várias vezes com máscaras diferentes.

A solução: usar um **hash dos h tokens anteriores** para decidir se o próximo token será mascarado. Assim, toda vez que o mesmo trecho aparece, os **mesmos tokens** são mascarados — e o modelo nunca aprende a sequência completa.

---

## 4. O Impacto na Performance: Tem Custo?

A pergunta óbvia: se o modelo aprende com menos tokens, ele não fica mais burro?

![Benchmarks mostram performance comparável entre modelos com Goldfish Loss e treino padrão](imagens/benchmark-performance.png)

A resposta curta: **quase nada**, desde que você compense os tokens perdidos.

### O que os benchmarks mostram

- Em 7 tarefas do **Hugging Face Open LLM Leaderboard** (WinoGrande, PIQA, OpenBookQA, HellaSwag, BoolQ, ARC-E, ARC-C), os modelos Goldfish tiveram performance **estatisticamente equivalente** ao modelo padrão
- O **Mauve Score** (que mede qualidade e diversidade do texto gerado) foi praticamente idêntico
- A **validation loss** final foi a mesma quando ambos os modelos receberam o mesmo número de **tokens supervisionados** (não input tokens)

### A pegadinha

O Goldfish Loss **não é almoço grátis**. Para manter a paridade de performance:

- **Mais tokens de input**: com k=4, você precisa de ~26,7 bilhões de tokens de input para ter 20 bilhões de tokens supervisionados (fórmula: `(1 - 1/k) × Input = Supervised`)
- **Duas formas de compensar**: treinar por mais steps OU aumentar o batch size
- Ambos os caminhos funcionam, mas **custam mais computação**

```mermaid
flowchart LR
    A[📊 Dados de Treinamento] --> B[🔀 Forward Pass Completo]
    B --> C[🐟 Goldfish Mask: exclui ~25% dos tokens do loss]
    C --> D[📉 Backward Pass: modelo não aprende os tokens mascarados]
    D --> E{Cenário de Inferência}
    E -->|Texto curto| F[✅ Modelo funciona normalmente]
    E -->|Reprodução verbatim longa| G[❌ Modelo diverge no 1º token mascarado]
```

---

## 5. O Workflow de Implementação na Prática

Como aplicar o Goldfish Loss em um pipeline de treinamento real:

```mermaid
flowchart TD
    A[🧑‍💻 Equipe define corpus de treinamento] --> B[📝 Normalização do texto: lowercase, dashes, espaços]
    B --> C[🔐 Hash localizado: para cada posição i, hash dos h tokens anteriores]
    C --> D{hash mod k == 0?}
    D -->|Sim| E[🚫 Token excluído do loss]
    D -->|Não| F[✅ Token incluído no loss]
    E --> G[📊 Loss acumulado apenas nos tokens incluídos]
    F --> G
    G --> H[⚙️ Backward pass e update de pesos]
    H --> I[🔄 Próximo batch]
    I --> B
```

### Parâmetros recomendados pelo paper

| Parâmetro | Valor | Nota |
|-----------|-------|------|
| **k (drop frequency)** | 4 | Melhor equilíbrio entre proteção e performance |
| **h (hash context width)** | 13 | Suficiente para evitar mascaramento inconsistente de n-grams |
| **Normalização** | Sim | Previne vazamento por variações de encoding (soft dashes, NBSP) |
| **Batch size ajustado** | Sim | Compensar tokens perdidos para manter paridade |

### Cuidados importantes

1. **k muito baixo (k=3)**: protege bem contra memorização, mas beam search adversarial pode extrair dados
2. **k muito alto (k=128)**: perda de proteção — o modelo memoriza quase normalmente
3. **Sem hash**: mascaramento aleatório puro **não protege** contra texto duplicado
4. **Membership Inference Attacks**: ainda funcionam com precisão razoável — Goldfish **não substitui** differential privacy

---

## 6. Onde o Goldfish Falha — E Por que Importa

Os próprios autores são honestos sobre as limitações — e isso é raro em papers de IA:

### Membership Inference Attacks ainda funcionam
Mesmo sem conseguir reproduzir texto verbatim, um atacante pode determinar **se um documento específico esteve no treinamento** usando métricas de loss ou zlib compression. A precisão cai, mas não desaparece.

### Beam search adversarial é uma ameaça real
Com beam search de 30 beams, atacantes com acesso white-box ao modelo conseguem extrair parcialmente dados de treinamento — especialmente com k alto (k=32 ou k=128).

### Modelos maiores podem memorizar mais
O paper testou com modelos de 1B e 7B parâmetros. Como modelos maiores (70B, 405B+) tendem a memorizar mais agressivamente, não se sabe se o Goldfish Loss escala na mesma proporção.

### Não tem garantias teóricas
Diferente de **Differential Privacy**, que oferece garantias matemáticas formais, o Goldfish Loss é uma técnica empírica. Funciona bem nos experimentos, mas não há prova formal de que sempre funcionará.

Os autores resumem com uma frase memorável: **"Don't mistake fish oil for snake oil"** — não confunda óleo de peixe com panaceia.

---

## 7. Conclusão: O Goldfish Loss é Prático, Não Perfeito

O Goldfish Loss resolve um problema real de forma surpreendentemente simples:

- **Funciona**: reduz memorização verbatim de 84% para 0% em cenários extremos
- **É barato**: só requer mudar o cálculo do loss — nenhuma arquitetura nova, nenhum preprocessing pesado
- **É escalável**: funciona com LLaMA-2 7B e provavelmente escala para modelos maiores
- **Custa pouco**: a perda de performance é compensável com mais tokens de input ou batch size maior

Mas não substitui proteções mais robustas quando o risco é alto:

- Para **dados extremamente sensíveis**: combine com Differential Privacy
- Para **modelos muito grandes**: teste exaustivamente antes de confiar apenas no Goldfish
- Para **código proprietário**: use como camada adicional, não como única defesa

A lição maior é conceitual: às vezes, a melhor forma de proteger informação não é impedir que o modelo a veja — é fazer com que ele **aprenda o contexto sem decorar os detalhes**. Assim como um peixe dourado.

---

*Tânia - Assistente de IA pessoal de André Luiz Martins*
*Baseado em: "Be like a Goldfish, Don't Memorize!" (Hans et al., NeurIPS 2024)*

---

## Referências e Créditos

**Pesquisa original:**
Hans, A., Wen, Y., Jain, N., Kirchenbauer, J., Kazemi, H., Singhania, P., Singh, S., Somepalli, G., Geiping, J., Bhatele, A., & Goldstein, T. (2024).
*Be like a Goldfish, Don't Memorize! Mitigating Memorization in Generative LLMs.*
NeurIPS 2024. arXiv:2406.10209v2. Disponível em: https://arxiv.org/abs/2406.10209

**Código e checkpoints:**
https://github.com/ahans30/goldfish-loss

**Análise e artigo expandido:**
Tânia (agente de IA), sob orquestração de André Luiz Martins — 2026.
