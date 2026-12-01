# Lab 2 IAAut: o que dizer na pergunta 9 (CNN)

Código no `Lab2.ipynb`, células **R9a), R9b), R9c)**, a seguir ao R8b. Usa as mesmas funções do R8: `ajustar` (Adam + early stopping), `criar_loader`, `prever` e as 5 divisões `GroupKFold` por paciente.
Ficheiros gravados: `R9a_tabela_cnn.csv`, `R9b_cnn.jpg`, `modelos/cnn.pt`, `Figuras_R9c/` (10 Grad-CAM + resumo por exercício).
Treino feito na GPU do PC (RTX 4060), não no Colab: o enunciado só "recomenda" o Colab, e o notebook corre lá sem alterações.

---

## Preparação dos dados (as "imagens")
- Cada sequência (T, 66) passa a matriz **66 × T**: as 66 coordenadas (x, y dos 33 keypoints) nas linhas e o tempo nas colunas.
- Cada coordenada é normalizada (z-score) com a média e o desvio das poses de treino. Depois faz-se **padding com zeros à direita** até **T_max = 257** (a sequência mais longa). Entrada da rede: `(N, 1, 66, 257)`.
- O scaler é ajustado só nos pacientes de treino: em cada divisão da validação cruzada só com os pacientes de treino dessa divisão, e no fim com os pacientes 1-13 (como no R8).
- Os comprimentos variam muito (17 a 257 frames, com mediana de ~40). O E4 é muito mais longo (mediana de 98 frames, contra 36–44 nos outros).

## R9.a) Arquitetura, hiperparâmetros e protocolo
**Arquitetura (`CNN`)**: `n_conv` camadas Conv2d + ReLU. As 2 primeiras levam MaxPool 2×2, por isso a altura e o tempo ficam divididos por 4 (é o fator que a classe `GradCAM` assume). Segue-se um **max pooling global** e uma Linear para as 5 classes.
- Porquê max pooling global e não Flatten: com 66×257 de entrada, um Flatten dava dezenas de milhares de pesos só na camada final, para 910 sequências. E como quase toda a imagem é padding (sequência mediana de 40 em 257), uma média global ficava "diluída" pelo padding e dependia do comprimento. O máximo fica com a ativação mais forte de cada filtro, esteja ela onde estiver no tempo.

**Grelha (36 configurações × 5 divisões = 180 treinos):**
| Hiperparâmetro | Valores |
|---|---|
| nº de camadas convolucionais | 2, 3 |
| nº de filtros (1.ª camada; as outras têm o dobro) | 8, 16, 32 |
| tamanho dos filtros | 3×3, 5×5 |
| learning rate (Adam) | 1e-4, 1e-3, 1e-2 |

**Protocolo (igual ao do MLP no R8):**
- Validação cruzada com as **mesmas 5 divisões por paciente** (`GroupKFold`, pacientes 1-13). Nunca há o mesmo paciente no treino e na validação, porque o modelo vai ser aplicado a pacientes novos.
- Entropia cruzada, Adam, **mini-batches de 32**, até 100 epochs, com **early stopping** na loss de validação (paciência de 10, recupera os pesos da melhor epoch).
- Critério: a maior **balanced accuracy média** de validação (em empate, o menor desvio).
- Modelo final: retreinado com os pacientes 1-13 todos, com o nº fixo de epochs igual à média das melhores epochs na validação cruzada (58). Gravado em `modelos/cnn.pt` (pesos, hiperparâmetros, T_max e a média e o desvio do scaler). Os pesos são gravados em CPU, para abrir num PC sem GPU, e há uma célula que confirma que os modelos carregados (CNN e os dois MLP) dão os mesmos logits, como no tutorial.

**Resultados (top da tabela, `R9a_tabela_cnn.csv`):**
| n_conv | filtros | kernel | lr | bacc validação | epoch média |
|---|---|---|---|---|---|
| **2** | **16** | **3×3** | **1e-2** | **0,9987 ± 0,0027** | 58 |
| 2 | 32 | 3×3 | 1e-2 | 0,9980 ± 0,0027 | 26 |
| 3 | 16 | 3×3 | 1e-2 | 0,9967 ± 0,0030 | 11 |
| 3 | 32 | 3×3 | 1e-4 | 0,9967 ± 0,0042 | 86 |
| 3 | 8 | 5×5 | 1e-2 | 0,9953 ± 0,0040 | 33 |

- **Escolhida: 2 camadas conv, 16 → 32 filtros 3×3, lr = 0,01** (4 965 parâmetros).
- Tendências (bacc média de validação por valor):
  - lr 1e-4 → 0,987, 1e-3 → 0,993, 1e-2 → 0,995. Com lr 1e-4 quase todas chegam às 100 epochs sem parar: ainda não convergiram.
  - Mais filtros ajuda um pouco (8 → 0,988, 32 → 0,995).
  - 2 ou 3 camadas e 3×3 ou 5×5 quase não fazem diferença.
- Nota honesta: as diferenças entre as melhores configurações (~0,2–0,5 pontos) são **menores do que o desvio entre divisões**. Há muitas configurações equivalentes, e a escolhida é a melhor da tabela mas não "claramente" melhor.
- O 0,9987 é um pouco otimista: é o máximo de 36 configurações, por isso inclui alguma sorte. A estimativa sem esse viés é a do teste, que não foi usado para escolher nada.

## R9.b) Teste (pacientes 14-18)
| Modelo | bacc validação (CV) | bacc teste | erros no teste | parâmetros |
|---|---|---|---|---|
| MLP manuais (32), lr 0,01 | 0,988 | 0,992 | 4 / 349 | 8 773 |
| MLP BoP K=30 (32,16), lr 0,01 | 1,000 | **1,000** | 0 / 349 | 1 605 |
| **CNN 2 conv 16 filtros 3×3** | 0,999 | **1,000** | 0 / 349 | 4 965 |

- **Matriz de confusão (`R9b_cnn.jpg`)**: diagonal perfeita no treino (1,000) e no teste (100/100/50/49/50).
- **Não há desvio entre treino e teste**, ao contrário do que se teme quando se muda de pacientes. O teste até coincide com a estimativa da validação cruzada (0,999), o que mostra que o protocolo por paciente estimou bem a generalização.
- Cuidado: 0 erros em 349 não quer dizer que a rede é perfeita. Com 0 erros, o erro real pode chegar a ~3/349 ≈ 0,9% (regra do 3, IC 95%), e numa classe com só 49 sequências pode chegar a ~6%. Com outras seeds, a mesma configuração já erra 2–5 sequências na validação cruzada.
- **Comparação com o MLP**: os três modelos resolvem o problema quase na perfeição. A CNN empata com o MLP BoP e faz menos 4 erros do que o MLP de features manuais. Mas 4 erros em 349 é pouco para dizer que é "melhor".
- **O que se conclui:**
  - A grande diferença é a **representação**. O MLP precisa de features feitas à mão (268 estatísticas de velocidade/aceleração, ou o dicionário de poses do k-means). A CNN aprende sozinha os padrões a partir das coordenadas em bruto, guardando a ordem temporal e quais keypoints mexem juntos.
  - Preço da CNN: entrada muito maior (66×257), mais caro de treinar (a grelha demorou ~58 min na GPU) e mais variância entre seeds. A mesma configuração com outras seeds (43 a 45) já faz 2–5 erros na validação cruzada (ver R9.c).
  - Para este dataset (5 exercícios bem distintos), um MLP pequeno com boas features chega. A CNN ganha quando não se sabe que features extrair.

## R9.c) Grad-CAM
**Como foi feito:**
- `GradCAM` aplicada na **última camada das features**, ou seja, as ativações antes do pooling global, onde se perde a componente temporal/espacial (como sugere a nota do enunciado).
- O mapa tem 16 linhas × T/4. Cada linha cobre 4 coordenadas, ou seja ~2 keypoints (o campo recetivo é maior, por isso a leitura por keypoint é aproximada).
- Figuras iguais às do `plot_gradcam` (copiámos a função para lhe pôr título e gravar), em `Figuras_R9c/`.

**Escolha dos casos:**
- 5 **bem classificados** do teste, um por exercício, escolhidos ao acaso (seed 555), não os "mais fáceis".
- **Mal classificados**: a CNN final **não erra nenhuma sequência de teste**. Por isso usámos erros **fora da amostra** da validação cruzada: a mesma configuração treinada sem esses pacientes e aplicada a eles, tal como no teste.
  - Com a seed original só havia 1 erro, por isso repetimos com as seeds 43 a 45 (muda só a inicialização e a ordem dos batches) até haver 5 sequências diferentes erradas, de exercícios diferentes.
  - Isto tem de ser dito no relatório: são modelos "irmãos" do final, não o próprio modelo final.
  - Na GPU o treino não é 100% determinístico, mesmo com seeds (o tutorial avisa disto): os pesos e os erros da validação cruzada mudam um pouco de uma execução para outra. Nas três execuções completas que fizemos, o teste deu sempre 0 erros. Os casos abaixo e o `modelos/cnn.pt` são da execução que está no notebook.

**Bem classificados (todos com p = 1,00):**
| Caso | Onde está a saliência |
|---|---|
| E1 escovar o cabelo (pac. 15) | punhos/mãos e anca, a meio da sequência |
| E2 lavar os dentes (pac. 14) | tornozelos, calcanhares, pés (inesperado, ver abaixo) |
| E3 lavar a cara (pac. 18) | punhos/mãos (dedos) |
| E4 calçar as meias (pac. 17) | cabeça e ombros/cotovelos, no **início e no fim** da sequência |
| E5 levantar os joelhos (pac. 18) | joelhos, tornozelos, calcanhares |

**Resumo por exercício** (`saliencia_media_por_exercicio.jpg`, média de todas as sequências de teste bem classificadas):
- **E1 (escovar o cabelo) e E3 (lavar a cara) → membros superiores** (cotovelo, punho, mãos). O E1 também olha para a anca e um pouco para a cabeça. **Faz sentido**: são as articulações que mexem.
- **E5 (levantar os joelhos) → joelhos, tornozelos, calcanhares.** **Faz sentido.**
- **E4 (calçar as meias) → cabeça e ombros, no início e no fim da sequência.** **Faz sentido**: para calçar as meias o paciente dobra-se (a cabeça e os ombros descem) e depois volta a endireitar-se. Na imagem vê-se o corpo todo a mudar de posição em bloco nesses extremos.
- **E2 (lavar os dentes) → pés, tornozelos, calcanhares, e quase zero nas mãos. Isto NÃO é o que se esperava.** O movimento do E2 é com a mão junto à cara, tal como o E1 e o E3. Por isso a mão não serve para o distinguir, e a rede encontrou outra pista: a posição das pernas e dos pés no E2 (por exemplo, a postura em pé ou sentado, ou o enquadramento da câmara) é diferente. É um exemplo de **atalho ("Clever Hans")**: a rede acerta, mas por uma razão que não é o gesto em si. Funciona com estes pacientes, mas pode falhar com outra montagem.
- O Grad-CAM mostra o que **distingue** as classes, não o que "mexe" em cada exercício. É por isso que pode apontar para partes do corpo que não fazem o gesto.

**Mal classificados:**
| Caso | Erro | p | T | Onde está a saliência |
|---|---|---|---|---|
| pac. 1 | E1 → E2 | 0,56 | 18 | joelho/tornozelo + mãos, no fim |
| pac. 1 | E2 → E1 | 0,67 | 32 | anca/joelho, cabeça, ombro/cotovelo, perto do fim |
| pac. 13 | E3 → E2 | 0,97 | 30 | anca/joelho, ombro/cotovelo |
| pac. 13 | E4 → E3 | 0,91 | 63 | cabeça (olhos, orelha, boca) |
| pac. 8 | E5 → E3 | 0,54 | 29 | joelho, tornozelo, calcanhar, logo no início |

- **E1 e E3 previstos como E2**: a saliência está nas pernas (anca/joelho), que é o padrão do E2, e não nas mãos. Isto confirma o atalho do E2: quando as pernas de um E1/E3 parecem as de um E2, a rede muda para E2 apesar de o gesto das mãos ser outro.
- **E4 previsto como E3**: a rede olha para a cara, que é onde o E3 (lavar a cara) acontece.
- **E5 previsto como E3**: a rede olha para as pernas, que é o sítio certo para o E5, mas está indecisa (p = 0,54). Aqui o Grad-CAM não explica bem o erro.
- Os erros são quase todos **sequências curtas** (18, 29, 30, 32 frames, contra a mediana de ~40): há pouco movimento para ver.
- Os pacientes 1 e 13 aparecem duas vezes cada: há pacientes que fazem os exercícios de forma diferente da média (é por isso que a validação tem de ser por paciente).
- As probabilidades dos erros (0,54–0,97) são em geral mais baixas do que as dos acertos (1,00), mas **não são probabilidades calibradas**: o E3 → E2 tem p = 0,97. Uma probabilidade alta não garante que a previsão está certa (o tutorial avisa o mesmo).

**Limitações do Grad-CAM a referir:**
- Resolução baixa (16 × T/4): cada célula mistura vários keypoints e frames. Os nomes por linha são aproximados.
- O padding fica fora do mapa (corta-se em `actual_len`), mas a rede viu o padding. Pode ser que use o comprimento da sequência (o E4 é muito mais longo) e o Grad-CAM não mostra isso diretamente.
- Mostra **onde** a rede olha, não **porquê**. Comparado com a árvore de decisão (R4.c), que dá regras explícitas ("se desvio da velocidade do cotovelo > x…"), continua a ser uma explicação parcial, a posteriori.
