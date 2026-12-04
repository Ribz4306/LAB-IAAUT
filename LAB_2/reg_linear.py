import numpy as np

# R1.a) - estimar os coeficientes com as equações normais
def estimar_coeficientes(X, Y):
    XtX = X.T @ X
    XtY = X.T @ Y
    B = np.linalg.solve(XtX, XtY)       # B = (X^T X)^-1 X^T Y  (solve em vez de inv, mais estavel)
    beta0 = B[0, :]                     # 1a linha = intercept (coluna de 1s)
    beta = B[1:, :]
    return beta, beta0

def prever(X, beta, beta0):
    if X.shape[1] == beta.shape[0] + 1:     # se vier com a coluna de 1s tira-se
        X = X[:, 1:]
    return X @ beta + beta0


# R1.b) - sequencias do E5 do paciente 4, ultimas 20% para teste
def selecionar_sequencias(df, paciente=4, exercicio='E5'):
    filtro = (df['Patient_ID'] == paciente) & (df['Exercise_Id'] == exercicio)
    return df.loc[filtro, 'Skeleton_Sequence'].to_list()     # mantem a ordem original

def separar_treino_teste(seqs, frac_teste=0.2):
    n_teste = int(np.ceil(frac_teste * len(seqs)))
    return seqs[:-n_teste], seqs[-n_teste:]


# R1.c) e R1.d) - X com a pose anterior, Y com a seguinte
def construir_X_Y(seqs):
    X_list, Y_list = [], []
    for s in seqs:              # os pares sao feitos dentro de cada sequencia
        X_list.append(s[:-1])   # poses 0 .. T-2
        Y_list.append(s[1:])    # poses 1 .. T-1
    X = np.vstack(X_list)
    Y = np.vstack(Y_list)
    X = np.hstack([np.ones((X.shape[0], 1)), X])    # coluna de 1s para o beta0
    return X, Y


# R1.e) - SSE e R^2 (cada previsao e uma pose com 66 valores)
def sse(Y, Y_hat):
    return np.sum((Y - Y_hat)**2)

def r2(Y, Y_hat):
    sst = np.sum((Y - Y.mean(axis=0))**2)     # media de cada coordenada
    return 1 - sse(Y, Y_hat) / sst

def sse_por_keypoint(Y, Y_hat):
    erro = (Y - Y_hat)**2
    return erro.reshape(-1, 33, 2).sum(axis=(0, 2))   # soma u e v de cada marcador -> (33,)


# para a R2.d
def prever_sequencia(seq, beta, beta0):
    # cada pose e prevista a partir da pose verdadeira anterior
    prev = seq.copy()
    prev[1:] = prever(seq[:-1], beta, beta0)
    return prev

def prever_sequencia_recursiva(seq, beta, beta0):
    # extra: so a 1a pose e verdadeira, cada previsao entra na seguinte
    prev = seq.copy()
    for t in range(1, len(seq)):
        prev[t] = prever(prev[t-1:t], beta, beta0)[0]
    return prev
