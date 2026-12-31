import numpy as np


# Subtrai-se o máximo para a exponencial não rebentar
def softmax(theta):
    e = np.exp(theta - theta.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


# Devolve a lista de passos (s, a, r) de um episódio
def gerar_episodio(amb, theta, rng):
    s = amb.reset()
    passos, terminado = [], False
    while not terminado:
        a = int(rng.choice(amb.n_acoes, p=softmax(theta[s])))
        s_seg, r, terminado = amb.step(a)
        passos.append((s, a, r))
        s = s_seg
    return passos


# G_t de cada passo, calculado do fim para o início
def calcular_retornos(passos, gamma):
    G, retornos = 0, []
    for _, _, r in reversed(passos):
        G = r + gamma * G
        retornos.append(G)
    return retornos[::-1]


# Sem baseline, b fica sempre a 0
def reinforce(amb, usar_baseline, alpha=0.01, beta=0.1, gamma=0.95, n_episodios=3000, seed=0):
    rng = np.random.default_rng(seed)
    theta = np.zeros((amb.n_estados, amb.n_acoes))
    b = np.zeros(amb.n_estados)
    visitas = np.zeros(amb.n_estados)
    retornos = []
    for _ in range(n_episodios):
        passos = gerar_episodio(amb, theta, rng)
        G = calcular_retornos(passos, gamma)
        for t, (s, a, _) in enumerate(passos):
            grad = np.eye(amb.n_acoes)[a] - softmax(theta[s])
            theta[s] += alpha * gamma**t * (G[t] - b[s]) * grad
            if usar_baseline:
                b[s] += beta * (G[t] - b[s])
            visitas[s] += 1
        retornos.append(sum(r for _, _, r in passos))
    return theta, np.array(retornos), visitas
