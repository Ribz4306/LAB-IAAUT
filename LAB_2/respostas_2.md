# Lab 2 IAAut: o que dizer na pergunta 2 (regressão linear)

Código: `reg_linear.py` (R1) + `Lab2.ipynb`, Parte I (R2.a–R2.d). Figuras: `R2c_sse_keypoints.jpg`, `R2d_trajetorias.jpg`.
Dados: E5 do paciente 4 = 10 sequências, 8 de treino e 2 de teste (as últimas, pela ordem original).
Pares pose anterior → pose seguinte só dentro de cada sequência: X_treino 279×67 (com a coluna de 1s), X_teste 67×67.

## R2.a) Coeficientes
- β: **66 × 66**, β0: **66**. Cada uma das 66 coordenadas da pose seguinte é uma combinação linear das 66 coordenadas da pose anterior, mais um intercept próprio.
- São 4422 parâmetros para 18 414 valores observados (279 pares × 66).
- X^T X é quase singular: o número de condição é **6,5 × 10^10**. As coordenadas estão muito correlacionadas (marcadores da cara, da mão e do pé mexem-se juntos).
- Consequência: os coeficientes são grandes e instáveis (|β| médio fora da diagonal ≈ 10, diagonal média ≈ 0,36). Não dá para interpretar cada coeficiente sozinho, e há risco de sobreajustamento.

## R2.b) Treino
- **SSE = 1,4345 | R² = 0,9666** (SSE por pose = 0,0051).

## R2.c) Teste
- **SSE = 0,7344 | R² = 0,9291** (SSE por pose = 0,0110).
- O SSE do teste é menor só porque há menos poses (67 contra 279). Por pose, o erro é **cerca do dobro** do do treino, e o R² também desce.
- Referência "repetir a pose anterior" (ŷ(t) = y(t−1)): R² = 0,919 no treino e 0,915 no teste. No treino o modelo ganha bastante (0,967), mas no teste quase não ganha (0,929). Grande parte do R² vem só de as poses seguidas serem parecidas, e a vantagem do modelo no treino é em parte sobreajustamento.
- **Maior SSE: membros inferiores.** Por ordem: dedo do pé esq. (31), calcanhar esq. (29), tornozelo esq. (27), joelho dir. (26), joelho esq. (25). Depois vem a mão esquerda (indicador 19).
- **Menor SSE:** ancas (23, 24), ombros e cotovelo direito.
- Faz sentido: no E5 (levantar os joelhos) o que se mexe são as pernas, com mudanças rápidas de direção, e as ancas ficam quase paradas (o paciente está sentado). Os pés também são pequenos e mais difíceis para o MediaPipe (mais ruído na deteção).

## R2.d) Vídeos e trajetórias
- **Um passo à frente** (cada previsão parte da pose verdadeira anterior): o esqueleto previsto acompanha bem o verdadeiro. Mas vem **atrasado cerca de uma pose**, quase como copiar a pose anterior com uma pequena correção.
- Erra mais nas **mudanças de direção** (topo e descida do joelho): passa do ponto (overshoot) e há algum tremor nos pés e nas mãos.
- **Em cadeia** (extra; só a 1.ª pose é verdadeira): o erro acumula-se e a previsão converge para uma pose fixa, perto da pose média, sem reproduzir o movimento. Com uma só pose anterior, o modelo não sabe se a perna está a subir ou a descer. O sistema é estável (não diverge), mas só serve para prever um passo.
