import numpy as np


# Ação aleatória com probabilidade eps, senão a de maior Q (o argmax já desempata pelo menor índice)
def epsilon_greedy(Q, s, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(Q.shape[1]))
    return int(np.argmax(Q[s]))


# Q-Learning (off-policy)
def q_learning(amb, Q_otimo, alpha=0.1, eps=0.1, gamma=0.95, n_episodios=3000, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((amb.n_estados, amb.n_acoes))
    retornos, erros = [], []
    for _ in range(n_episodios):
        s = amb.reset()
        terminado, retorno = False, 0
        while not terminado:
            a = epsilon_greedy(Q, s, eps, rng)
            s_seg, r, terminado = amb.step(a)
            # Q[g] nunca é atualizado, fica a 0
            Q[s, a] += alpha * (r + gamma * Q[s_seg].max() - Q[s, a])
            s = s_seg
            retorno += r
        retornos.append(retorno)
        erros.append(np.max(np.abs(Q - Q_otimo)))
    return Q, np.array(retornos), np.array(erros)


# SARSA (on-policy), usa a ação seguinte que vai ser executada
def sarsa(amb, Q_otimo, alpha=0.1, eps=0.1, gamma=0.95, n_episodios=3000, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((amb.n_estados, amb.n_acoes))
    retornos, erros = [], []
    for _ in range(n_episodios):
        s = amb.reset()
        a = epsilon_greedy(Q, s, eps, rng)
        terminado, retorno = False, 0
        while not terminado:
            s_seg, r, terminado = amb.step(a)
            a_seg = epsilon_greedy(Q, s_seg, eps, rng)
            Q[s, a] += alpha * (r + gamma * Q[s_seg, a_seg] - Q[s, a])
            s, a = s_seg, a_seg
            retorno += r
        retornos.append(retorno)
        erros.append(np.max(np.abs(Q - Q_otimo)))
    return Q, np.array(retornos), np.array(erros)
